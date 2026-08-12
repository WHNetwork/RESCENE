"""Blind multi-chain collective topology search for the RESCENE v3 EBM."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
import wandb
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    jaccard_score,
    precision_recall_curve,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modeling.v3_langevin_ebm import RESCENELangevinEBM  # noqa: E402


DYNAMICS_FIELDS = ("threshold", "voter", "sis", "ising")
MAX_NUM_NODES = 50
BATCH_SIZE = 4
NUM_WORKERS = 0
INITIAL_LOGIT_JITTER = 0.05

INFERENCE_CHAINS = 4
INFERENCE_STEPS = 100
INFERENCE_SEED = 30042
DIAGNOSTIC_SEARCH_STEPS = (0, 1, 5, 10, 20, 30, 40, 50, 75, 100)

PER_SAMPLE_FIELDS = [
    "sample_index",
    "relative_path",
    "dynamics",
    "num_nodes",
    "roc_auc",
    "pr_auc",
    "average_precision",
    "f1_at_0_1",
    "jaccard_at_0_1",
    "predicted_density_at_0_1",
    "f1_at_0_5",
    "jaccard_at_0_5",
    "predicted_density_at_0_5",
    "f1_top_true_edges",
    "jaccard_top_true_edges",
    "predicted_density_top_true_edges",
    "true_density",
    "selected_chain",
    "accepted_updates",
    "acceptance_rate",
    "mean_cluster_size",
    "cluster_edge_coverage",
    "mean_abs_logit_change",
    "mean_gradient_abs",
    "mean_gradient_rms",
    "mean_proposal_abs_update",
    "mean_accepted_abs_update",
    "mean_selected_alpha",
    "mean_backtracking_steps",
    "line_search_success_rate",
    "initial_energy_per_node",
    "final_energy_per_node",
    "energy_drop_per_node",
    "initial_soft_density",
    "final_soft_density",
]

QUALITY_BY_SEARCH_STEP_FIELDS = [
    "search_step",
    "sample_index",
    "relative_path",
    "dynamics",
    "num_nodes",
    "roc_auc",
    "pr_auc",
    "average_precision",
    "f1_at_0_1",
    "jaccard_at_0_1",
    "f1_at_0_5",
    "jaccard_at_0_5",
    "f1_top_true_edges",
    "jaccard_top_true_edges",
    "predicted_density_at_0_1",
    "predicted_density_at_0_5",
    "true_density",
]


def _scalar_int(value: np.ndarray, field: str) -> int:
    scalar = np.asarray(value)
    if scalar.shape != ():
        raise ValueError(f"{field} must be a scalar")
    return int(scalar.item())


def _extract_support_rollouts(
    data: np.lib.npyio.NpzFile,
    dynamics_field: str,
    num_nodes: int,
) -> np.ndarray:
    states_key = f"{dynamics_field}_states"
    indices_key = f"{dynamics_field}_support_indices"
    if states_key not in data or indices_key not in data:
        raise KeyError(f"missing {states_key} or {indices_key}")

    states = np.asarray(data[states_key])
    support_indices = np.asarray(data[indices_key], dtype=np.int64)
    if dynamics_field == "voter":
        if states.ndim != 3 or support_indices.ndim != 1:
            raise ValueError("voter support arrays have invalid shapes")
        selected = states[support_indices]
    else:
        if states.ndim != 4 or support_indices.ndim != 1:
            raise ValueError(f"{dynamics_field} support arrays have invalid shapes")
        selected = states[:, support_indices, :, :]
        selected = selected.reshape(-1, selected.shape[-2], selected.shape[-1])

    if selected.ndim != 3 or selected.shape[0] != 12:
        raise ValueError(f"{dynamics_field} must provide exactly 12 support rollouts")
    if selected.shape[-1] != num_nodes:
        raise ValueError(f"{dynamics_field} support node count is inconsistent")
    if selected.shape[1] < 2:
        raise ValueError("support trajectories need at least two time steps")
    if not np.all((selected == 0) | (selected == 1)):
        raise ValueError(f"{dynamics_field} support states must be binary")

    return np.transpose(selected, (0, 2, 1))[..., None].astype(
        np.float32,
        copy=False,
    )


class V3BlindInferenceDataset(Dataset):
    """Manifest-backed inference samples matching the v3 training data adapter."""

    def __init__(self, split: str, v2_root: Path) -> None:
        self.v2_root = Path(v2_root).resolve()
        manifest_path = self.v2_root / "manifests" / "iid_all_families.json"
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if split not in manifest or not isinstance(manifest[split], list):
            raise KeyError(f"manifest does not contain list split {split!r}")

        graph_records: list[tuple[str, int]] = []
        for relative_path in manifest[split]:
            if not isinstance(relative_path, str):
                raise TypeError("manifest graph paths must be strings")
            graph_path = self.v2_root / relative_path
            with np.load(graph_path, allow_pickle=False) as data:
                num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
            if num_nodes <= 0:
                raise ValueError(f"graph has no nodes: {relative_path}")
            if num_nodes <= MAX_NUM_NODES:
                graph_records.append((relative_path, num_nodes))

        self.samples = [
            (relative_path, num_nodes, dynamics)
            for relative_path, num_nodes in graph_records
            for dynamics in DYNAMICS_FIELDS
        ]
        if not self.samples:
            raise ValueError(
                f"split {split!r} contains no samples with N <= {MAX_NUM_NODES}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def sample_num_nodes(self, sample_index: int) -> int:
        return int(self.samples[sample_index][1])

    def __getitem__(self, sample_index: int) -> dict[str, Any]:
        relative_path, expected_num_nodes, dynamics = self.samples[sample_index]
        graph_path = self.v2_root / relative_path
        with np.load(graph_path, allow_pickle=False) as data:
            num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
            adjacency = np.asarray(data["adjacency"])
            trajectories = _extract_support_rollouts(data, dynamics, num_nodes)

        if num_nodes != expected_num_nodes:
            raise ValueError("num_nodes changed after dataset indexing")
        if adjacency.dtype != np.uint8:
            raise ValueError("adjacency must have dtype uint8")
        if adjacency.shape != (num_nodes, num_nodes):
            raise ValueError("adjacency shape is inconsistent with num_nodes")
        if not np.array_equal(adjacency, adjacency.T):
            raise ValueError("adjacency must be symmetric")
        if np.any(np.diag(adjacency) != 0):
            raise ValueError("adjacency diagonal must be zero")
        if not np.all((adjacency == 0) | (adjacency == 1)):
            raise ValueError("adjacency must be binary")

        return {
            "sample_index": int(sample_index),
            "relative_path": relative_path,
            "dynamics": dynamics,
            "num_nodes": num_nodes,
            "x": torch.from_numpy(trajectories),
            "adjacency": torch.from_numpy(adjacency.astype(np.float32)),
        }


class SameNodeCountBatchSampler(Sampler[list[int]]):
    """Yield unpadded batches whose samples share one node count."""

    def __init__(self, dataset: V3BlindInferenceDataset, batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.buckets: dict[int, list[int]] = {}
        for sample_index in range(len(dataset)):
            num_nodes = dataset.sample_num_nodes(sample_index)
            self.buckets.setdefault(num_nodes, []).append(sample_index)

    def __iter__(self) -> Iterator[list[int]]:
        for num_nodes in sorted(self.buckets):
            indices = self.buckets[num_nodes]
            for start in range(0, len(indices), self.batch_size):
                yield indices[start : start + self.batch_size]

    def __len__(self) -> int:
        return sum(
            math.ceil(len(indices) / self.batch_size)
            for indices in self.buckets.values()
        )


def _collate_same_node_count(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("cannot collate an empty batch")
    node_counts = {int(sample["num_nodes"]) for sample in samples}
    if len(node_counts) != 1:
        raise ValueError("a batch must contain exactly one node count")
    return {
        "sample_index": torch.tensor(
            [sample["sample_index"] for sample in samples],
            dtype=torch.long,
        ),
        "relative_path": [sample["relative_path"] for sample in samples],
        "dynamics": [sample["dynamics"] for sample in samples],
        "num_nodes": int(samples[0]["num_nodes"]),
        "x": torch.stack([sample["x"] for sample in samples], dim=0),
        "adjacency": torch.stack(
            [sample["adjacency"] for sample in samples],
            dim=0,
        ),
    }


def symmetrize_zero_diagonal(values: torch.Tensor) -> torch.Tensor:
    """Return symmetric matrices with exactly zero diagonals."""
    symmetric = 0.5 * (values + values.transpose(-1, -2))
    diagonal = torch.eye(
        values.shape[-1],
        dtype=torch.bool,
        device=values.device,
    )
    return symmetric.masked_fill(diagonal, 0.0)


def adjacency_to_logits(
    adjacency: torch.Tensor,
    logit_magnitude: float,
) -> torch.Tensor:
    logits = (2.0 * adjacency.to(torch.float32) - 1.0) * logit_magnitude
    return symmetrize_zero_diagonal(logits)


def make_random_negative_logits(
    graph_count: int,
    num_nodes: int,
    logit_magnitude: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Create independent random graphs without observing ground truth."""
    edge_probabilities = 0.05 + 0.90 * torch.rand(
        graph_count,
        generator=generator,
        device="cpu",
    )
    upper_indices = torch.triu_indices(num_nodes, num_nodes, offset=1)
    uniforms = torch.rand(
        graph_count,
        upper_indices.shape[1],
        generator=generator,
        device="cpu",
    )
    upper_edges = (
        uniforms < edge_probabilities.unsqueeze(1)
    ).to(torch.float32)
    adjacency = torch.zeros(
        graph_count,
        num_nodes,
        num_nodes,
        dtype=torch.float32,
    )
    adjacency[:, upper_indices[0], upper_indices[1]] = upper_edges
    adjacency[:, upper_indices[1], upper_indices[0]] = upper_edges
    logits = adjacency_to_logits(adjacency, logit_magnitude)

    jitter_upper = torch.triu(
        torch.randn(
            logits.shape,
            generator=generator,
            dtype=logits.dtype,
            device="cpu",
        ),
        diagonal=1,
    )
    jitter = jitter_upper + jitter_upper.transpose(-1, -2)
    return symmetrize_zero_diagonal(logits + INITIAL_LOGIT_JITTER * jitter)


def _soft_density_per_graph(
    model: RESCENELangevinEBM,
    edge_logits: torch.Tensor,
    adjacency_temperature: float,
) -> torch.Tensor:
    soft_adjacency = model.edge_logits_to_soft_adjacency(
        edge_logits,
        adjacency_temperature,
    )
    upper_indices = torch.triu_indices(
        edge_logits.shape[-1],
        edge_logits.shape[-1],
        offset=1,
        device=edge_logits.device,
    )
    return soft_adjacency[:, upper_indices[0], upper_indices[1]].mean(dim=1)


def _require_finite(values: torch.Tensor, description: str) -> None:
    if not bool(torch.isfinite(values).all().item()):
        raise FloatingPointError(f"{description} contains NaN or Inf")


def infer_batch(
    model: RESCENELangevinEBM,
    x: torch.Tensor,
    num_nodes: int,
    generator: torch.Generator,
    chains: int,
    steps: int,
    adjacency_temperature: float,
    logit_magnitude: float,
) -> dict[str, torch.Tensor]:
    """Infer graphs using full-graph energy-lowering gradient proposals."""
    batch_size = int(x.shape[0])
    x_repeated = x[:, None].expand(
        batch_size,
        chains,
        *x.shape[1:],
    ).reshape(batch_size * chains, *x.shape[1:])
    z = make_random_negative_logits(
        batch_size * chains,
        num_nodes,
        logit_magnitude,
        generator,
    ).to(x.device)
    initial_logits = z.detach().clone()

    initial_energy = model(
        x_repeated,
        z,
        adjacency_temperature=adjacency_temperature,
    ).detach()
    initial_soft_density = _soft_density_per_graph(
        model,
        z,
        adjacency_temperature,
    ).detach()
    _require_finite(initial_energy, "initial inference energy")
    _require_finite(initial_soft_density, "initial inference soft density")

    graph_count = batch_size * chains
    batch_indices = torch.arange(batch_size, device=x.device)
    diagnostic_edge_scores_by_step: dict[int, torch.Tensor] = {}

    def capture_diagnostic_scores(
        search_step: int,
        current_logits: torch.Tensor,
        current_energies: torch.Tensor,
    ) -> None:
        energies_by_chain = current_energies.reshape(batch_size, chains)
        best_chain = energies_by_chain.argmin(dim=1)
        logits_by_chain = current_logits.reshape(
            batch_size,
            chains,
            num_nodes,
            num_nodes,
        )
        best_logits = logits_by_chain[batch_indices, best_chain]
        diagnostic_edge_scores_by_step[search_step] = (
            model.edge_logits_to_soft_adjacency(
                best_logits,
                adjacency_temperature,
            ).detach()
        )

    capture_diagnostic_scores(0, z, initial_energy)
    accepted_updates = torch.zeros(graph_count, device=x.device)
    upper_indices = torch.triu_indices(
        num_nodes,
        num_nodes,
        offset=1,
        device=x.device,
    )
    search_energy_per_node = []
    search_acceptance_rate = []
    search_cluster_edge_coverage = []
    search_mean_cluster_size = []
    search_mean_gradient_abs = []
    search_mean_gradient_rms = []
    search_mean_proposal_abs_update = []
    search_mean_accepted_abs_update = []
    search_mean_selected_alpha = []
    search_mean_backtracking_steps = []
    search_line_search_success_rate = []
    gradient_abs_sum = torch.zeros(graph_count, device=x.device)
    gradient_rms_sum = torch.zeros(graph_count, device=x.device)
    proposal_abs_update_sum = torch.zeros(graph_count, device=x.device)
    accepted_abs_update_sum = torch.zeros(graph_count, device=x.device)
    selected_alpha_sum = torch.zeros(graph_count, device=x.device)
    backtracking_steps_sum = torch.zeros(graph_count, device=x.device)
    line_search_success_sum = torch.zeros(graph_count, device=x.device)

    for step_index in range(steps):
        z = z.detach().requires_grad_(True)
        energy = model(
            x_repeated,
            z,
            adjacency_temperature=adjacency_temperature,
        )
        _require_finite(energy, "inference energy")
        gradient = torch.autograd.grad(
            energy.sum(),
            z,
            create_graph=False,
            retain_graph=False,
        )[0]
        gradient = 2.0 * symmetrize_zero_diagonal(gradient)
        _require_finite(gradient, "inference energy gradient")
        gradient_upper = gradient[
            :, upper_indices[0], upper_indices[1]
        ]
        gradient_abs = gradient_upper.abs().mean(dim=1)
        gradient_rms = gradient_upper.square().mean(dim=1).sqrt()
        old_z = z.detach()
        direction = torch.zeros_like(gradient)
        nonzero_rms = gradient_rms > 0
        direction[nonzero_rms] = (
            gradient[nonzero_rms]
            / gradient_rms[nonzero_rms, None, None]
        )
        direction = symmetrize_zero_diagonal(direction)

        selected_proposal = old_z.clone()
        selected_proposal_energy = energy.detach().clone()
        selected_alpha = torch.zeros(graph_count, device=x.device)
        backtracking_steps = torch.zeros(graph_count, device=x.device)
        line_search_success = torch.zeros(
            graph_count,
            dtype=torch.bool,
            device=x.device,
        )
        alpha = torch.ones(graph_count, device=x.device)
        active = nonzero_rms.clone()

        while bool(active.any()):
            candidate = symmetrize_zero_diagonal(
                old_z - alpha[:, None, None] * direction
            ).detach()
            candidate_is_finite = torch.isfinite(candidate).all(dim=(1, 2))
            candidate_is_unchanged = (candidate == old_z).all(dim=(1, 2))
            evaluable = active & candidate_is_finite & ~candidate_is_unchanged
            candidate_energy = energy.detach().clone()
            if bool(evaluable.any()):
                with torch.no_grad():
                    candidate_energy[evaluable] = model(
                        x_repeated[evaluable],
                        candidate[evaluable],
                        adjacency_temperature=adjacency_temperature,
                    )
            candidate_energy_is_finite = torch.isfinite(candidate_energy)
            successful = (
                evaluable
                & candidate_energy_is_finite
                & (candidate_energy < energy.detach())
            )
            selected_proposal = torch.where(
                successful[:, None, None],
                candidate,
                selected_proposal,
            )
            selected_proposal_energy = torch.where(
                successful,
                candidate_energy,
                selected_proposal_energy,
            )
            selected_alpha = torch.where(successful, alpha, selected_alpha)
            line_search_success |= successful

            unresolved = active & ~successful & ~candidate_is_unchanged
            next_alpha = alpha * math.exp(-1.0)
            backtracking_steps += unresolved.to(backtracking_steps.dtype)
            active = unresolved & (next_alpha != 0)
            alpha = torch.where(active, next_alpha, alpha)

        proposal = selected_proposal
        proposal_energy = selected_proposal_energy
        proposal_delta = proposal - old_z
        proposal_abs_update = proposal_delta[
            :, upper_indices[0], upper_indices[1]
        ].abs().mean(dim=1)
        accepted = proposal_energy < energy.detach()
        accepted_abs_update = (
            proposal_delta[:, upper_indices[0], upper_indices[1]].abs()
            * accepted[:, None].to(proposal_delta.dtype)
        ).mean(dim=1)
        gradient_abs_sum += gradient_abs.detach()
        gradient_rms_sum += gradient_rms.detach()
        proposal_abs_update_sum += proposal_abs_update.detach()
        accepted_abs_update_sum += accepted_abs_update.detach()
        selected_alpha_sum += selected_alpha.detach()
        backtracking_steps_sum += backtracking_steps.detach()
        line_search_success_sum += line_search_success.to(torch.float32)
        z = torch.where(accepted[:, None, None], proposal.detach(), z.detach())
        current_energy = torch.where(accepted, proposal_energy, energy.detach())
        accepted_updates += accepted.to(torch.float32)
        search_energy_per_node.append(current_energy.mean() / num_nodes)
        search_acceptance_rate.append(accepted.to(torch.float32).mean())
        search_cluster_edge_coverage.append(z.new_tensor(1.0))
        search_mean_cluster_size.append(z.new_tensor(float(num_nodes)))
        search_mean_gradient_abs.append(gradient_abs.detach().mean())
        search_mean_gradient_rms.append(gradient_rms.detach().mean())
        search_mean_proposal_abs_update.append(
            proposal_abs_update.detach().mean()
        )
        search_mean_accepted_abs_update.append(
            accepted_abs_update.detach().mean()
        )
        search_mean_selected_alpha.append(selected_alpha.detach().mean())
        search_mean_backtracking_steps.append(
            backtracking_steps.detach().mean()
        )
        search_line_search_success_rate.append(
            line_search_success.to(torch.float32).mean()
        )
        search_step = step_index + 1
        if search_step in DIAGNOSTIC_SEARCH_STEPS:
            capture_diagnostic_scores(search_step, z, current_energy)

    final_logits = z.detach()
    final_energy = model(
        x_repeated,
        final_logits,
        adjacency_temperature=adjacency_temperature,
    ).detach().reshape(batch_size, chains)
    _require_finite(final_energy, "final inference energy")

    best_chain_index = final_energy.argmin(dim=1)
    chain_logits = final_logits.reshape(
        batch_size,
        chains,
        num_nodes,
        num_nodes,
    )
    best_logits = chain_logits[batch_indices, best_chain_index]
    edge_scores = model.edge_logits_to_soft_adjacency(
        best_logits,
        adjacency_temperature,
    ).detach()
    initial_energy = initial_energy.reshape(batch_size, chains)
    initial_soft_density = initial_soft_density.reshape(batch_size, chains)
    final_soft_density = _soft_density_per_graph(
        model,
        final_logits,
        adjacency_temperature,
    ).reshape(batch_size, chains)
    selected_initial_energy = initial_energy[batch_indices, best_chain_index]
    selected_final_energy = final_energy[batch_indices, best_chain_index]
    mean_abs_logit_change = (
        (final_logits - initial_logits)
        .abs()[:, upper_indices[0], upper_indices[1]]
        .mean(dim=1)
        .reshape(batch_size, chains)
    )

    return {
        "edge_scores": edge_scores,
        "selected_chain": best_chain_index,
        "initial_energy": selected_initial_energy,
        "final_energy": selected_final_energy,
        "initial_soft_density": initial_soft_density[
            batch_indices,
            best_chain_index,
        ],
        "final_soft_density": final_soft_density[
            batch_indices,
            best_chain_index,
        ],
        "accepted_updates": accepted_updates.reshape(
            batch_size,
            chains,
        )[batch_indices, best_chain_index],
        "acceptance_rate": (
            accepted_updates.reshape(batch_size, chains)[
                batch_indices,
                best_chain_index,
            ]
            / steps
        ),
        "mean_cluster_size": (
            final_logits.new_full((batch_size,), float(num_nodes))
        ),
        "cluster_edge_coverage": final_logits.new_ones(batch_size),
        "mean_abs_logit_change": mean_abs_logit_change[
            batch_indices,
            best_chain_index,
        ],
        "mean_gradient_abs": (
            gradient_abs_sum.reshape(batch_size, chains).mean(dim=1) / steps
        ),
        "mean_gradient_rms": (
            gradient_rms_sum.reshape(batch_size, chains).mean(dim=1) / steps
        ),
        "mean_proposal_abs_update": (
            proposal_abs_update_sum.reshape(batch_size, chains).mean(dim=1)
            / steps
        ),
        "mean_accepted_abs_update": (
            accepted_abs_update_sum.reshape(batch_size, chains).mean(dim=1)
            / steps
        ),
        "mean_selected_alpha": (
            selected_alpha_sum.reshape(batch_size, chains).mean(dim=1) / steps
        ),
        "mean_backtracking_steps": (
            backtracking_steps_sum.reshape(batch_size, chains).mean(dim=1)
            / steps
        ),
        "line_search_success_rate": (
            line_search_success_sum.reshape(batch_size, chains).mean(dim=1)
            / steps
        ),
        "search_energy_per_node": torch.stack(search_energy_per_node),
        "search_acceptance_rate": torch.stack(search_acceptance_rate),
        "search_cluster_edge_coverage": torch.stack(
            search_cluster_edge_coverage
        ),
        "search_mean_cluster_size": torch.stack(search_mean_cluster_size),
        "search_mean_gradient_abs": torch.stack(search_mean_gradient_abs),
        "search_mean_gradient_rms": torch.stack(search_mean_gradient_rms),
        "search_mean_proposal_abs_update": torch.stack(
            search_mean_proposal_abs_update
        ),
        "search_mean_accepted_abs_update": torch.stack(
            search_mean_accepted_abs_update
        ),
        "search_mean_selected_alpha": torch.stack(search_mean_selected_alpha),
        "search_mean_backtracking_steps": torch.stack(
            search_mean_backtracking_steps
        ),
        "search_line_search_success_rate": torch.stack(
            search_line_search_success_rate
        ),
        "diagnostic_edge_scores_by_step": diagnostic_edge_scores_by_step,
    }


def evaluate_sample(
    edge_scores: torch.Tensor,
    true_adjacency: torch.Tensor,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    """Evaluate one completed blind prediction on independent undirected edges."""
    num_nodes = int(true_adjacency.shape[0])
    upper_indices = torch.triu_indices(num_nodes, num_nodes, offset=1)
    labels = true_adjacency[upper_indices[0], upper_indices[1]].numpy()
    scores = edge_scores[upper_indices[0], upper_indices[1]].numpy()
    positive_count = int(labels.sum())
    if positive_count == 0 or positive_count == labels.size:
        raise ValueError("ROC-AUC is undefined for an empty or complete test graph")
    precision, recall, _ = precision_recall_curve(labels, scores)
    pr_auc = auc(recall[::-1], precision[::-1])

    predictions_at_0_1 = (scores >= 0.1).astype(np.float32)
    predictions_at_0_5 = (scores >= 0.5).astype(np.float32)
    top_true_edges = np.zeros_like(scores, dtype=np.float32)
    top_edge_ids = np.argsort(-scores, kind="stable")[:positive_count]
    top_true_edges[top_edge_ids] = 1.0

    hard_adjacencies = {}
    for name, predictions in (
        ("at_0_1", predictions_at_0_1),
        ("at_0_5", predictions_at_0_5),
        ("top_true_edges", top_true_edges),
    ):
        adjacency = torch.zeros_like(true_adjacency)
        values = torch.from_numpy(predictions).to(adjacency.dtype)
        adjacency[upper_indices[0], upper_indices[1]] = values
        adjacency[upper_indices[1], upper_indices[0]] = values
        hard_adjacencies[name] = adjacency

    metrics = {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(pr_auc),
        "average_precision": float(average_precision_score(labels, scores)),
        "f1_at_0_1": float(
            f1_score(labels, predictions_at_0_1, zero_division=0)
        ),
        "jaccard_at_0_1": float(
            jaccard_score(labels, predictions_at_0_1, zero_division=0)
        ),
        "predicted_density_at_0_1": float(predictions_at_0_1.mean()),
        "f1_at_0_5": float(
            f1_score(labels, predictions_at_0_5, zero_division=0)
        ),
        "jaccard_at_0_5": float(
            jaccard_score(labels, predictions_at_0_5, zero_division=0)
        ),
        "predicted_density_at_0_5": float(predictions_at_0_5.mean()),
        "f1_top_true_edges": float(
            f1_score(labels, top_true_edges, zero_division=0)
        ),
        "jaccard_top_true_edges": float(
            jaccard_score(labels, top_true_edges, zero_division=0)
        ),
        "predicted_density_top_true_edges": float(top_true_edges.mean()),
        "true_density": float(labels.mean()),
    }
    return metrics, hard_adjacencies


def _metric_summary(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    return {
        "sample_count": len(rows),
        "roc_auc": float(np.mean([row["roc_auc"] for row in rows])),
        "pr_auc": float(np.mean([row["pr_auc"] for row in rows])),
        "average_precision": float(
            np.mean([row["average_precision"] for row in rows])
        ),
        "f1_at_0_1": float(np.mean([row["f1_at_0_1"] for row in rows])),
        "jaccard_at_0_1": float(
            np.mean([row["jaccard_at_0_1"] for row in rows])
        ),
        "f1_at_0_5": float(np.mean([row["f1_at_0_5"] for row in rows])),
        "jaccard_at_0_5": float(
            np.mean([row["jaccard_at_0_5"] for row in rows])
        ),
        "f1_top_true_edges": float(
            np.mean([row["f1_top_true_edges"] for row in rows])
        ),
        "jaccard_top_true_edges": float(
            np.mean([row["jaccard_top_true_edges"] for row in rows])
        ),
        "mean_gradient_abs": float(
            np.mean([row["mean_gradient_abs"] for row in rows])
        ),
        "mean_gradient_rms": float(
            np.mean([row["mean_gradient_rms"] for row in rows])
        ),
        "mean_proposal_abs_update": float(
            np.mean([row["mean_proposal_abs_update"] for row in rows])
        ),
        "mean_accepted_abs_update": float(
            np.mean([row["mean_accepted_abs_update"] for row in rows])
        ),
        "mean_acceptance_rate": float(
            np.mean([row["acceptance_rate"] for row in rows])
        ),
        "mean_selected_alpha": float(
            np.mean([row["mean_selected_alpha"] for row in rows])
        ),
        "mean_backtracking_steps": float(
            np.mean([row["mean_backtracking_steps"] for row in rows])
        ),
        "line_search_success_rate": float(
            np.mean([row["line_search_success_rate"] for row in rows])
        ),
    }


def _group_summaries(
    rows: list[dict[str, Any]],
    field: str,
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row[field]), []).append(row)
    return {key: _metric_summary(group_rows) for key, group_rows in grouped.items()}


def _quality_summary(
    rows: list[dict[str, Any]],
    macro_names: bool,
) -> dict[str, float | int]:
    prefix = "macro_" if macro_names else ""
    return {
        "sample_count": len(rows),
        f"{prefix}roc_auc": float(
            np.mean([row["roc_auc"] for row in rows])
        ),
        f"{prefix}pr_auc": float(
            np.mean([row["pr_auc"] for row in rows])
        ),
        f"{prefix}average_precision": float(
            np.mean([row["average_precision"] for row in rows])
        ),
        f"{prefix}f1_at_0_1": float(
            np.mean([row["f1_at_0_1"] for row in rows])
        ),
        f"{prefix}jaccard_at_0_1": float(
            np.mean([row["jaccard_at_0_1"] for row in rows])
        ),
        f"{prefix}f1_at_0_5": float(
            np.mean([row["f1_at_0_5"] for row in rows])
        ),
        f"{prefix}jaccard_at_0_5": float(
            np.mean([row["jaccard_at_0_5"] for row in rows])
        ),
        f"{prefix}f1_top_true_edges": float(
            np.mean([row["f1_top_true_edges"] for row in rows])
        ),
        f"{prefix}jaccard_top_true_edges": float(
            np.mean([row["jaccard_top_true_edges"] for row in rows])
        ),
        "mean_predicted_density_at_0_1": float(
            np.mean([row["predicted_density_at_0_1"] for row in rows])
        ),
        "mean_predicted_density_at_0_5": float(
            np.mean([row["predicted_density_at_0_5"] for row in rows])
        ),
    }


def _group_quality_rows(
    rows: list[dict[str, Any]],
    field: str,
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row[field]), []).append(row)
    return {
        key: _quality_summary(group_rows, macro_names=False)
        for key, group_rows in grouped.items()
    }


def _write_per_sample_csv(
    filepath: Path,
    rows: list[dict[str, Any]],
) -> None:
    with filepath.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PER_SAMPLE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_quality_by_search_step_csv(
    filepath: Path,
    rows: list[dict[str, Any]],
) -> None:
    with filepath.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=QUALITY_BY_SEARCH_STEP_FIELDS,
        )
        writer.writeheader()
        writer.writerows(rows)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Blind graph reconstruction with the RESCENE v3 EBM."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--v2-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation" / "data" / "v2",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "v3_blind_inference",
    )
    parser.add_argument("--split", type=str, default="test_iid")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    _set_seed(INFERENCE_SEED)
    device = torch.device(args.device)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(
        args.checkpoint.resolve(),
        map_location="cpu",
        weights_only=False,
    )
    model_config = checkpoint["model_config"]
    training_configuration = checkpoint["training_configuration"]
    adjacency_temperature = float(
        training_configuration["adjacency_temperature"]
    )
    logit_magnitude = float(training_configuration["true_logit_magnitude"])

    model = RESCENELangevinEBM(**model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    wandb.init(
        project="RESCENE",
        job_type="blind_inference",
        config={
            "checkpoint": str(args.checkpoint),
            "checkpoint_epoch": checkpoint["epoch"],
            "split": args.split,
            "inference_chains": INFERENCE_CHAINS,
            "inference_steps": INFERENCE_STEPS,
            "inference_seed": INFERENCE_SEED,
            "search_mode": "rms_normalized_backtracking",
            "gradient_normalization": (
                "upper_triangle_rms_per_graph_chain"
            ),
            "line_search_initial_alpha": 1.0,
            "line_search_shrink_rule": "exp(-1)",
            "cluster_size_rule": "full_graph",
            "adjacency_temperature": adjacency_temperature,
        },
    )
    wandb.run.name = f"blind_inference_epoch{checkpoint['epoch']}_{args.split}"

    dataset = V3BlindInferenceDataset(args.split, args.v2_root)
    loader = DataLoader(
        dataset,
        batch_sampler=SameNodeCountBatchSampler(dataset, BATCH_SIZE),
        num_workers=NUM_WORKERS,
        collate_fn=_collate_same_node_count,
        pin_memory=device.type == "cuda",
    )
    inference_generator = torch.Generator(device="cpu")
    inference_generator.manual_seed(INFERENCE_SEED)

    per_sample_rows: list[dict[str, Any]] = []
    quality_by_search_step_rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    search_energy_sum = torch.zeros(INFERENCE_STEPS, dtype=torch.float64)
    search_acceptance_sum = torch.zeros(INFERENCE_STEPS, dtype=torch.float64)
    search_coverage_sum = torch.zeros(INFERENCE_STEPS, dtype=torch.float64)
    search_cluster_size_sum = torch.zeros(INFERENCE_STEPS, dtype=torch.float64)
    search_gradient_abs_sum = torch.zeros(INFERENCE_STEPS, dtype=torch.float64)
    search_gradient_rms_sum = torch.zeros(INFERENCE_STEPS, dtype=torch.float64)
    search_proposal_abs_update_sum = torch.zeros(
        INFERENCE_STEPS, dtype=torch.float64
    )
    search_accepted_abs_update_sum = torch.zeros(
        INFERENCE_STEPS, dtype=torch.float64
    )
    search_selected_alpha_sum = torch.zeros(
        INFERENCE_STEPS, dtype=torch.float64
    )
    search_backtracking_steps_sum = torch.zeros(
        INFERENCE_STEPS, dtype=torch.float64
    )
    search_line_search_success_sum = torch.zeros(
        INFERENCE_STEPS, dtype=torch.float64
    )
    search_graph_count = 0
    progress = tqdm(
        loader,
        desc="Blind inference",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=False,
    )
    for batch in progress:
        x = batch["x"].to(device)
        num_nodes = int(batch["num_nodes"])

        # A. Blind inference: this function cannot receive ground truth.
        inferred = infer_batch(
            model=model,
            x=x,
            num_nodes=num_nodes,
            generator=inference_generator,
            chains=INFERENCE_CHAINS,
            steps=INFERENCE_STEPS,
            adjacency_temperature=adjacency_temperature,
            logit_magnitude=logit_magnitude,
        )

        # B. Evaluation: ground truth is accessed only after predictions exist.
        true_adjacency_batch = batch["adjacency"]
        edge_scores_batch = inferred["edge_scores"].cpu()
        selected_chain_batch = inferred["selected_chain"].cpu()
        initial_energy_batch = inferred["initial_energy"].cpu()
        final_energy_batch = inferred["final_energy"].cpu()
        initial_density_batch = inferred["initial_soft_density"].cpu()
        final_density_batch = inferred["final_soft_density"].cpu()
        accepted_updates_batch = inferred["accepted_updates"].cpu()
        acceptance_rate_batch = inferred["acceptance_rate"].cpu()
        mean_cluster_size_batch = inferred["mean_cluster_size"].cpu()
        cluster_edge_coverage_batch = inferred["cluster_edge_coverage"].cpu()
        mean_abs_logit_change_batch = inferred["mean_abs_logit_change"].cpu()
        mean_gradient_abs_batch = inferred["mean_gradient_abs"].cpu()
        mean_gradient_rms_batch = inferred["mean_gradient_rms"].cpu()
        mean_proposal_abs_update_batch = inferred[
            "mean_proposal_abs_update"
        ].cpu()
        mean_accepted_abs_update_batch = inferred[
            "mean_accepted_abs_update"
        ].cpu()
        mean_selected_alpha_batch = inferred["mean_selected_alpha"].cpu()
        mean_backtracking_steps_batch = inferred[
            "mean_backtracking_steps"
        ].cpu()
        line_search_success_rate_batch = inferred[
            "line_search_success_rate"
        ].cpu()
        batch_graph_count = int(x.shape[0]) * INFERENCE_CHAINS
        search_energy_sum += (
            inferred["search_energy_per_node"].detach().cpu().to(torch.float64)
            * batch_graph_count
        )
        search_acceptance_sum += (
            inferred["search_acceptance_rate"].detach().cpu().to(torch.float64)
            * batch_graph_count
        )
        search_coverage_sum += (
            inferred["search_cluster_edge_coverage"]
            .detach()
            .cpu()
            .to(torch.float64)
            * batch_graph_count
        )
        search_cluster_size_sum += (
            inferred["search_mean_cluster_size"]
            .detach()
            .cpu()
            .to(torch.float64)
            * batch_graph_count
        )
        search_gradient_abs_sum += (
            inferred["search_mean_gradient_abs"]
            .detach()
            .cpu()
            .to(torch.float64)
            * batch_graph_count
        )
        search_gradient_rms_sum += (
            inferred["search_mean_gradient_rms"]
            .detach()
            .cpu()
            .to(torch.float64)
            * batch_graph_count
        )
        search_proposal_abs_update_sum += (
            inferred["search_mean_proposal_abs_update"]
            .detach()
            .cpu()
            .to(torch.float64)
            * batch_graph_count
        )
        search_accepted_abs_update_sum += (
            inferred["search_mean_accepted_abs_update"]
            .detach()
            .cpu()
            .to(torch.float64)
            * batch_graph_count
        )
        search_selected_alpha_sum += (
            inferred["search_mean_selected_alpha"]
            .detach()
            .cpu()
            .to(torch.float64)
            * batch_graph_count
        )
        search_backtracking_steps_sum += (
            inferred["search_mean_backtracking_steps"]
            .detach()
            .cpu()
            .to(torch.float64)
            * batch_graph_count
        )
        search_line_search_success_sum += (
            inferred["search_line_search_success_rate"]
            .detach()
            .cpu()
            .to(torch.float64)
            * batch_graph_count
        )
        search_graph_count += batch_graph_count

        diagnostic_scores_by_step = {
            search_step: scores.cpu()
            for search_step, scores in inferred[
                "diagnostic_edge_scores_by_step"
            ].items()
        }
        for search_step in DIAGNOSTIC_SEARCH_STEPS:
            diagnostic_scores = diagnostic_scores_by_step[search_step]
            for batch_index in range(int(x.shape[0])):
                diagnostic_metrics, _ = evaluate_sample(
                    diagnostic_scores[batch_index],
                    true_adjacency_batch[batch_index],
                )
                quality_by_search_step_rows.append(
                    {
                        "search_step": search_step,
                        "sample_index": int(
                            batch["sample_index"][batch_index].item()
                        ),
                        "relative_path": batch["relative_path"][batch_index],
                        "dynamics": batch["dynamics"][batch_index],
                        "num_nodes": num_nodes,
                        **{
                            field: diagnostic_metrics[field]
                            for field in QUALITY_BY_SEARCH_STEP_FIELDS
                            if field in diagnostic_metrics
                        },
                    }
                )

        for batch_index in range(int(x.shape[0])):
            metrics, hard_adjacencies = evaluate_sample(
                edge_scores_batch[batch_index],
                true_adjacency_batch[batch_index],
            )
            initial_energy_per_node = float(
                initial_energy_batch[batch_index].item() / num_nodes
            )
            final_energy_per_node = float(
                final_energy_batch[batch_index].item() / num_nodes
            )
            row = {
                "sample_index": int(batch["sample_index"][batch_index].item()),
                "relative_path": batch["relative_path"][batch_index],
                "dynamics": batch["dynamics"][batch_index],
                "num_nodes": num_nodes,
                **metrics,
                "selected_chain": int(
                    selected_chain_batch[batch_index].item()
                ),
                "accepted_updates": int(
                    accepted_updates_batch[batch_index].item()
                ),
                "acceptance_rate": float(
                    acceptance_rate_batch[batch_index].item()
                ),
                "mean_cluster_size": float(
                    mean_cluster_size_batch[batch_index].item()
                ),
                "cluster_edge_coverage": float(
                    cluster_edge_coverage_batch[batch_index].item()
                ),
                "mean_abs_logit_change": float(
                    mean_abs_logit_change_batch[batch_index].item()
                ),
                "mean_gradient_abs": float(
                    mean_gradient_abs_batch[batch_index].item()
                ),
                "mean_gradient_rms": float(
                    mean_gradient_rms_batch[batch_index].item()
                ),
                "mean_proposal_abs_update": float(
                    mean_proposal_abs_update_batch[batch_index].item()
                ),
                "mean_accepted_abs_update": float(
                    mean_accepted_abs_update_batch[batch_index].item()
                ),
                "mean_selected_alpha": float(
                    mean_selected_alpha_batch[batch_index].item()
                ),
                "mean_backtracking_steps": float(
                    mean_backtracking_steps_batch[batch_index].item()
                ),
                "line_search_success_rate": float(
                    line_search_success_rate_batch[batch_index].item()
                ),
                "initial_energy_per_node": initial_energy_per_node,
                "final_energy_per_node": final_energy_per_node,
                "energy_drop_per_node": (
                    initial_energy_per_node - final_energy_per_node
                ),
                "initial_soft_density": float(
                    initial_density_batch[batch_index].item()
                ),
                "final_soft_density": float(
                    final_density_batch[batch_index].item()
                ),
            }
            per_sample_rows.append(row)
            predictions.append(
                {
                    "sample_index": row["sample_index"],
                    "relative_path": row["relative_path"],
                    "dynamics": row["dynamics"],
                    "num_nodes": num_nodes,
                    "edge_scores": edge_scores_batch[batch_index].clone(),
                    "predicted_adjacency_at_0_1": hard_adjacencies[
                        "at_0_1"
                    ].clone(),
                    "predicted_adjacency_at_0_5": hard_adjacencies[
                        "at_0_5"
                    ].clone(),
                    "predicted_adjacency_top_true_edges": hard_adjacencies[
                        "top_true_edges"
                    ].clone(),
                    "true_adjacency": true_adjacency_batch[
                        batch_index
                    ].clone(),
                    "selected_chain": row["selected_chain"],
                    "cluster_edge_coverage": row["cluster_edge_coverage"],
                    "mean_abs_logit_change": row["mean_abs_logit_change"],
                    "final_energy": float(final_energy_batch[batch_index].item()),
                }
            )

    by_dynamics = _group_summaries(per_sample_rows, "dynamics")
    by_num_nodes = _group_summaries(per_sample_rows, "num_nodes")
    quality_by_search_step = {}
    quality_by_search_step_by_num_nodes = {}
    quality_by_search_step_by_dynamics = {}
    for search_step in DIAGNOSTIC_SEARCH_STEPS:
        step_rows = [
            row
            for row in quality_by_search_step_rows
            if row["search_step"] == search_step
        ]
        step_key = str(search_step)
        quality_by_search_step[step_key] = _quality_summary(
            step_rows,
            macro_names=True,
        )
        quality_by_search_step_by_num_nodes[step_key] = _group_quality_rows(
            step_rows,
            "num_nodes",
        )
        quality_by_search_step_by_dynamics[step_key] = _group_quality_rows(
            step_rows,
            "dynamics",
        )
    search_history = [
        {
            "search_step": search_step + 1,
            "mean_energy_per_node": float(
                search_energy_sum[search_step].item() / search_graph_count
            ),
            "proposal_acceptance_rate": float(
                search_acceptance_sum[search_step].item() / search_graph_count
            ),
            "cluster_edge_coverage": float(
                search_coverage_sum[search_step].item() / search_graph_count
            ),
            "mean_cluster_size": float(
                search_cluster_size_sum[search_step].item() / search_graph_count
            ),
            "mean_gradient_abs": float(
                search_gradient_abs_sum[search_step].item()
                / search_graph_count
            ),
            "mean_gradient_rms": float(
                search_gradient_rms_sum[search_step].item()
                / search_graph_count
            ),
            "mean_proposal_abs_update": float(
                search_proposal_abs_update_sum[search_step].item()
                / search_graph_count
            ),
            "mean_accepted_abs_update": float(
                search_accepted_abs_update_sum[search_step].item()
                / search_graph_count
            ),
            "mean_selected_alpha": float(
                search_selected_alpha_sum[search_step].item()
                / search_graph_count
            ),
            "mean_backtracking_steps": float(
                search_backtracking_steps_sum[search_step].item()
                / search_graph_count
            ),
            "line_search_success_rate": float(
                search_line_search_success_sum[search_step].item()
                / search_graph_count
            ),
        }
        for search_step in range(INFERENCE_STEPS)
    ]
    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "split": args.split,
        "sample_count": len(per_sample_rows),
        "macro_roc_auc": float(
            np.mean([row["roc_auc"] for row in per_sample_rows])
        ),
        "macro_pr_auc": float(
            np.mean([row["pr_auc"] for row in per_sample_rows])
        ),
        "macro_average_precision": float(
            np.mean([row["average_precision"] for row in per_sample_rows])
        ),
        "macro_f1_at_0_5": float(
            np.mean([row["f1_at_0_5"] for row in per_sample_rows])
        ),
        "macro_jaccard_at_0_5": float(
            np.mean([row["jaccard_at_0_5"] for row in per_sample_rows])
        ),
        "macro_f1_at_0_1": float(
            np.mean([row["f1_at_0_1"] for row in per_sample_rows])
        ),
        "macro_jaccard_at_0_1": float(
            np.mean([row["jaccard_at_0_1"] for row in per_sample_rows])
        ),
        "macro_f1_top_true_edges": float(
            np.mean([row["f1_top_true_edges"] for row in per_sample_rows])
        ),
        "macro_jaccard_top_true_edges": float(
            np.mean([row["jaccard_top_true_edges"] for row in per_sample_rows])
        ),
        "mean_true_density": float(
            np.mean([row["true_density"] for row in per_sample_rows])
        ),
        "mean_predicted_density_at_0_1": float(
            np.mean(
                [row["predicted_density_at_0_1"] for row in per_sample_rows]
            )
        ),
        "mean_predicted_density_at_0_5": float(
            np.mean(
                [row["predicted_density_at_0_5"] for row in per_sample_rows]
            )
        ),
        "mean_predicted_density_top_true_edges": float(
            np.mean(
                [
                    row["predicted_density_top_true_edges"]
                    for row in per_sample_rows
                ]
            )
        ),
        "mean_initial_energy_per_node": float(
            np.mean(
                [row["initial_energy_per_node"] for row in per_sample_rows]
            )
        ),
        "mean_final_energy_per_node": float(
            np.mean([row["final_energy_per_node"] for row in per_sample_rows])
        ),
        "mean_energy_drop_per_node": float(
            np.mean([row["energy_drop_per_node"] for row in per_sample_rows])
        ),
        "mean_acceptance_rate": float(
            np.mean([row["acceptance_rate"] for row in per_sample_rows])
        ),
        "mean_cluster_edge_coverage": float(
            np.mean([row["cluster_edge_coverage"] for row in per_sample_rows])
        ),
        "mean_abs_logit_change": float(
            np.mean([row["mean_abs_logit_change"] for row in per_sample_rows])
        ),
        "mean_gradient_abs": float(
            np.mean([row["mean_gradient_abs"] for row in per_sample_rows])
        ),
        "mean_gradient_rms": float(
            np.mean([row["mean_gradient_rms"] for row in per_sample_rows])
        ),
        "mean_proposal_abs_update": float(
            np.mean(
                [row["mean_proposal_abs_update"] for row in per_sample_rows]
            )
        ),
        "mean_accepted_abs_update": float(
            np.mean(
                [row["mean_accepted_abs_update"] for row in per_sample_rows]
            )
        ),
        "mean_selected_alpha": float(
            np.mean([row["mean_selected_alpha"] for row in per_sample_rows])
        ),
        "mean_backtracking_steps": float(
            np.mean(
                [row["mean_backtracking_steps"] for row in per_sample_rows]
            )
        ),
        "line_search_success_rate": float(
            np.mean(
                [row["line_search_success_rate"] for row in per_sample_rows]
            )
        ),
        "mean_cluster_size": float(
            np.mean([row["mean_cluster_size"] for row in per_sample_rows])
        ),
        "min_mean_cluster_size": float(
            np.min([row["mean_cluster_size"] for row in per_sample_rows])
        ),
        "max_mean_cluster_size": float(
            np.max([row["mean_cluster_size"] for row in per_sample_rows])
        ),
        "by_dynamics": by_dynamics,
        "by_num_nodes": by_num_nodes,
        "search_history": search_history,
        "quality_by_search_step": quality_by_search_step,
        "quality_by_search_step_by_num_nodes": (
            quality_by_search_step_by_num_nodes
        ),
        "quality_by_search_step_by_dynamics": (
            quality_by_search_step_by_dynamics
        ),
    }

    per_sample_path = output_dir / "per_sample.csv"
    quality_by_search_step_path = output_dir / "quality_by_search_step.csv"
    summary_path = output_dir / "summary.json"
    _write_per_sample_csv(per_sample_path, per_sample_rows)
    _write_quality_by_search_step_csv(
        quality_by_search_step_path,
        quality_by_search_step_rows,
    )
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)
    torch.save(predictions, output_dir / "predictions.pt")

    for key in (
        "macro_average_precision",
        "macro_roc_auc",
        "macro_pr_auc",
        "macro_f1_at_0_1",
        "macro_jaccard_at_0_1",
        "macro_f1_at_0_5",
        "macro_jaccard_at_0_5",
        "macro_f1_top_true_edges",
        "macro_jaccard_top_true_edges",
        "mean_true_density",
        "mean_predicted_density_at_0_1",
        "mean_predicted_density_at_0_5",
        "mean_predicted_density_top_true_edges",
        "mean_initial_energy_per_node",
        "mean_final_energy_per_node",
        "mean_energy_drop_per_node",
        "mean_acceptance_rate",
        "mean_cluster_edge_coverage",
        "mean_abs_logit_change",
        "mean_gradient_abs",
        "mean_gradient_rms",
        "mean_proposal_abs_update",
        "mean_accepted_abs_update",
        "mean_selected_alpha",
        "mean_backtracking_steps",
        "line_search_success_rate",
        "mean_cluster_size",
        "min_mean_cluster_size",
        "max_mean_cluster_size",
    ):
        wandb.run.summary[key] = summary[key]

    quality_table = wandb.Table(
        columns=["metric", "value"],
        data=[
            ["Average Precision", summary["macro_average_precision"]],
            ["ROC-AUC", summary["macro_roc_auc"]],
            ["PR-AUC", summary["macro_pr_auc"]],
            ["F1@0.1", summary["macro_f1_at_0_1"]],
            ["Jaccard@0.1", summary["macro_jaccard_at_0_1"]],
            ["F1@0.5", summary["macro_f1_at_0_5"]],
            ["Jaccard@0.5", summary["macro_jaccard_at_0_5"]],
            ["F1 Top-|E|", summary["macro_f1_top_true_edges"]],
            ["Jaccard Top-|E|", summary["macro_jaccard_top_true_edges"]],
        ],
    )
    density_table = wandb.Table(
        columns=["metric", "value"],
        data=[
            ["True density", summary["mean_true_density"]],
            ["Predicted density @0.1", summary["mean_predicted_density_at_0_1"]],
            ["Predicted density @0.5", summary["mean_predicted_density_at_0_5"]],
            [
                "Predicted density Top-|E|",
                summary["mean_predicted_density_top_true_edges"],
            ],
        ],
    )
    energy_table = wandb.Table(
        columns=["metric", "value"],
        data=[
            ["Initial energy/node", summary["mean_initial_energy_per_node"]],
            ["Final energy/node", summary["mean_final_energy_per_node"]],
            ["Energy drop/node", summary["mean_energy_drop_per_node"]],
        ],
    )
    search_diagnostics_table = wandb.Table(
        columns=["metric", "value"],
        data=[
            [
                "Cluster edge coverage",
                summary["mean_cluster_edge_coverage"],
            ],
            ["Mean absolute logit change", summary["mean_abs_logit_change"]],
        ],
    )
    wandb.log(
        {
            "summary/quality_metrics": wandb.plot.bar(
                quality_table,
                "metric",
                "value",
                title="Blind inference quality",
            ),
            "summary/density": wandb.plot.bar(
                density_table,
                "metric",
                "value",
                title="Graph density",
            ),
            "summary/energy": wandb.plot.bar(
                energy_table,
                "metric",
                "value",
                title="Collective search energy",
            ),
            "summary/search_diagnostics": wandb.plot.bar(
                search_diagnostics_table,
                "metric",
                "value",
                title="Collective search diagnostics",
            ),
        }
    )

    dynamics_table = wandb.Table(
        columns=[
            "dynamics",
            "average_precision",
            "roc_auc",
            "pr_auc",
            "f1_at_0_1",
            "jaccard_at_0_1",
            "f1_at_0_5",
            "jaccard_at_0_5",
            "f1_top_true_edges",
            "jaccard_top_true_edges",
            "mean_gradient_abs",
            "mean_gradient_rms",
            "mean_proposal_abs_update",
            "mean_accepted_abs_update",
            "mean_acceptance_rate",
            "mean_selected_alpha",
            "mean_backtracking_steps",
            "line_search_success_rate",
        ]
    )
    for dynamics in DYNAMICS_FIELDS:
        metrics = by_dynamics[dynamics]
        dynamics_table.add_data(
            dynamics,
            metrics["average_precision"],
            metrics["roc_auc"],
            metrics["pr_auc"],
            metrics["f1_at_0_1"],
            metrics["jaccard_at_0_1"],
            metrics["f1_at_0_5"],
            metrics["jaccard_at_0_5"],
            metrics["f1_top_true_edges"],
            metrics["jaccard_top_true_edges"],
            metrics["mean_gradient_abs"],
            metrics["mean_gradient_rms"],
            metrics["mean_proposal_abs_update"],
            metrics["mean_accepted_abs_update"],
            metrics["mean_acceptance_rate"],
            metrics["mean_selected_alpha"],
            metrics["mean_backtracking_steps"],
            metrics["line_search_success_rate"],
        )
    wandb.log(
        {
            "dynamics/average_precision": wandb.plot.bar(
                dynamics_table, "dynamics", "average_precision", title="AP by dynamics"
            ),
            "dynamics/roc_auc": wandb.plot.bar(
                dynamics_table, "dynamics", "roc_auc", title="ROC-AUC by dynamics"
            ),
            "dynamics/pr_auc": wandb.plot.bar(
                dynamics_table, "dynamics", "pr_auc", title="PR-AUC by dynamics"
            ),
            "dynamics/f1_at_0_1": wandb.plot.bar(
                dynamics_table, "dynamics", "f1_at_0_1", title="F1@0.1 by dynamics"
            ),
            "dynamics/jaccard_at_0_1": wandb.plot.bar(
                dynamics_table,
                "dynamics",
                "jaccard_at_0_1",
                title="Jaccard@0.1 by dynamics",
            ),
            "dynamics/f1_at_0_5": wandb.plot.bar(
                dynamics_table, "dynamics", "f1_at_0_5", title="F1@0.5 by dynamics"
            ),
            "dynamics/jaccard_at_0_5": wandb.plot.bar(
                dynamics_table,
                "dynamics",
                "jaccard_at_0_5",
                title="Jaccard@0.5 by dynamics",
            ),
            "dynamics/f1_top_true_edges": wandb.plot.bar(
                dynamics_table,
                "dynamics",
                "f1_top_true_edges",
                title="F1 Top-|E| by dynamics",
            ),
            "dynamics/jaccard_top_true_edges": wandb.plot.bar(
                dynamics_table,
                "dynamics",
                "jaccard_top_true_edges",
                title="Jaccard Top-|E| by dynamics",
            ),
            "dynamics/mean_selected_alpha": wandb.plot.bar(
                dynamics_table,
                "dynamics",
                "mean_selected_alpha",
                title="Mean selected alpha by dynamics",
            ),
            "dynamics/mean_backtracking_steps": wandb.plot.bar(
                dynamics_table,
                "dynamics",
                "mean_backtracking_steps",
                title="Mean backtracking steps by dynamics",
            ),
            "dynamics/line_search_success_rate": wandb.plot.bar(
                dynamics_table,
                "dynamics",
                "line_search_success_rate",
                title="Line-search success rate by dynamics",
            ),
        }
    )

    per_sample_table = wandb.Table(columns=PER_SAMPLE_FIELDS)
    for row in per_sample_rows:
        per_sample_table.add_data(*(row[field] for field in PER_SAMPLE_FIELDS))
    wandb.log({"inference/per_sample": per_sample_table})

    by_num_nodes_columns = [
        "num_nodes",
        "sample_count",
        "roc_auc",
        "pr_auc",
        "average_precision",
        "f1_at_0_1",
        "jaccard_at_0_1",
        "f1_at_0_5",
        "jaccard_at_0_5",
        "f1_top_true_edges",
        "jaccard_top_true_edges",
        "mean_gradient_abs",
        "mean_gradient_rms",
        "mean_proposal_abs_update",
        "mean_accepted_abs_update",
        "mean_acceptance_rate",
        "mean_selected_alpha",
        "mean_backtracking_steps",
        "line_search_success_rate",
    ]
    by_num_nodes_table = wandb.Table(columns=by_num_nodes_columns)
    for num_nodes, metrics in sorted(
        by_num_nodes.items(),
        key=lambda item: int(item[0]),
    ):
        by_num_nodes_table.add_data(
            int(num_nodes),
            metrics["sample_count"],
            metrics["roc_auc"],
            metrics["pr_auc"],
            metrics["average_precision"],
            metrics["f1_at_0_1"],
            metrics["jaccard_at_0_1"],
            metrics["f1_at_0_5"],
            metrics["jaccard_at_0_5"],
            metrics["f1_top_true_edges"],
            metrics["jaccard_top_true_edges"],
            metrics["mean_gradient_abs"],
            metrics["mean_gradient_rms"],
            metrics["mean_proposal_abs_update"],
            metrics["mean_accepted_abs_update"],
            metrics["mean_acceptance_rate"],
            metrics["mean_selected_alpha"],
            metrics["mean_backtracking_steps"],
            metrics["line_search_success_rate"],
        )
    wandb.log({"inference/by_num_nodes": by_num_nodes_table})
    wandb.log(
        {
            "by_num_nodes/average_precision": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "average_precision",
                title="AP by node count",
            ),
            "by_num_nodes/roc_auc": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "roc_auc",
                title="ROC-AUC by node count",
            ),
            "by_num_nodes/pr_auc": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "pr_auc",
                title="PR-AUC by node count",
            ),
            "by_num_nodes/f1_at_0_1": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "f1_at_0_1",
                title="F1@0.1 by node count",
            ),
            "by_num_nodes/jaccard_at_0_1": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "jaccard_at_0_1",
                title="Jaccard@0.1 by node count",
            ),
            "by_num_nodes/f1_at_0_5": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "f1_at_0_5",
                title="F1@0.5 by node count",
            ),
            "by_num_nodes/jaccard_at_0_5": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "jaccard_at_0_5",
                title="Jaccard@0.5 by node count",
            ),
            "by_num_nodes/f1_top_true_edges": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "f1_top_true_edges",
                title="F1 Top-|E| by node count",
            ),
            "by_num_nodes/jaccard_top_true_edges": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "jaccard_top_true_edges",
                title="Jaccard Top-|E| by node count",
            ),
            "by_num_nodes/mean_gradient_abs": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "mean_gradient_abs",
                title="Mean gradient absolute magnitude by node count",
            ),
            "by_num_nodes/mean_gradient_rms": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "mean_gradient_rms",
                title="Gradient RMS by node count",
            ),
            "by_num_nodes/mean_proposal_abs_update": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "mean_proposal_abs_update",
                title="Mean proposal update magnitude by node count",
            ),
            "by_num_nodes/mean_accepted_abs_update": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "mean_accepted_abs_update",
                title="Mean accepted update magnitude by node count",
            ),
            "by_num_nodes/mean_acceptance_rate": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "mean_acceptance_rate",
                title="Mean acceptance rate by node count",
            ),
            "by_num_nodes/mean_selected_alpha": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "mean_selected_alpha",
                title="Mean selected alpha by node count",
            ),
            "by_num_nodes/mean_backtracking_steps": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "mean_backtracking_steps",
                title="Mean backtracking steps by node count",
            ),
            "by_num_nodes/line_search_success_rate": wandb.plot.line(
                by_num_nodes_table,
                "num_nodes",
                "line_search_success_rate",
                title="Line-search success rate by node count",
            ),
        }
    )

    search_table = wandb.Table(
        columns=[
            "search_step",
            "mean_energy_per_node",
            "acceptance_rate",
            "cluster_edge_coverage",
            "mean_cluster_size",
            "mean_gradient_abs",
            "mean_gradient_rms",
            "mean_proposal_abs_update",
            "mean_accepted_abs_update",
            "mean_selected_alpha",
            "mean_backtracking_steps",
            "line_search_success_rate",
        ],
        data=[
            [
                row["search_step"],
                row["mean_energy_per_node"],
                row["proposal_acceptance_rate"],
                row["cluster_edge_coverage"],
                row["mean_cluster_size"],
                row["mean_gradient_abs"],
                row["mean_gradient_rms"],
                row["mean_proposal_abs_update"],
                row["mean_accepted_abs_update"],
                row["mean_selected_alpha"],
                row["mean_backtracking_steps"],
                row["line_search_success_rate"],
            ]
            for row in search_history
        ],
    )
    wandb.log(
        {
            "search/mean_energy_per_node": wandb.plot.line(
                search_table,
                "search_step",
                "mean_energy_per_node",
                title="Collective search energy",
            ),
            "search/acceptance_rate": wandb.plot.line(
                search_table,
                "search_step",
                "acceptance_rate",
                title="Collective proposal acceptance",
            ),
            "search/cluster_edge_coverage": wandb.plot.line(
                search_table,
                "search_step",
                "cluster_edge_coverage",
                title="Cumulative cluster edge coverage",
            ),
            "search/mean_cluster_size": wandb.plot.line(
                search_table,
                "search_step",
                "mean_cluster_size",
                title="Entropy-adaptive cluster size",
            ),
            "search/mean_gradient_abs": wandb.plot.line(
                search_table,
                "search_step",
                "mean_gradient_abs",
                title="Mean gradient absolute magnitude",
            ),
            "search/mean_gradient_rms": wandb.plot.line(
                search_table,
                "search_step",
                "mean_gradient_rms",
                title="Gradient RMS",
            ),
            "search/mean_proposal_abs_update": wandb.plot.line(
                search_table,
                "search_step",
                "mean_proposal_abs_update",
                title="Mean proposal update magnitude",
            ),
            "search/mean_accepted_abs_update": wandb.plot.line(
                search_table,
                "search_step",
                "mean_accepted_abs_update",
                title="Mean accepted update magnitude",
            ),
            "search/mean_selected_alpha": wandb.plot.line(
                search_table,
                "search_step",
                "mean_selected_alpha",
                title="Mean selected line-search alpha",
            ),
            "search/mean_backtracking_steps": wandb.plot.line(
                search_table,
                "search_step",
                "mean_backtracking_steps",
                title="Mean backtracking steps",
            ),
            "search/line_search_success_rate": wandb.plot.line(
                search_table,
                "search_step",
                "line_search_success_rate",
                title="Line-search success rate",
            ),
        }
    )

    search_quality_table = wandb.Table(
        columns=[
            "search_step",
            "roc_auc",
            "pr_auc",
            "average_precision",
            "f1_at_0_1",
            "f1_at_0_5",
            "f1_top_true_edges",
        ],
        data=[
            [
                search_step,
                quality_by_search_step[str(search_step)]["macro_roc_auc"],
                quality_by_search_step[str(search_step)]["macro_pr_auc"],
                quality_by_search_step[str(search_step)][
                    "macro_average_precision"
                ],
                quality_by_search_step[str(search_step)]["macro_f1_at_0_1"],
                quality_by_search_step[str(search_step)]["macro_f1_at_0_5"],
                quality_by_search_step[str(search_step)][
                    "macro_f1_top_true_edges"
                ],
            ]
            for search_step in DIAGNOSTIC_SEARCH_STEPS
        ],
    )
    wandb.log(
        {
            "search_quality/average_precision": wandb.plot.line(
                search_quality_table,
                "search_step",
                "average_precision",
                title="Average precision vs search step",
            ),
            "search_quality/roc_auc": wandb.plot.line(
                search_quality_table,
                "search_step",
                "roc_auc",
                title="ROC-AUC vs search step",
            ),
            "search_quality/pr_auc": wandb.plot.line(
                search_quality_table,
                "search_step",
                "pr_auc",
                title="PR-AUC vs search step",
            ),
            "search_quality/f1_at_0_1": wandb.plot.line(
                search_quality_table,
                "search_step",
                "f1_at_0_1",
                title="F1@0.1 vs search step",
            ),
            "search_quality/f1_at_0_5": wandb.plot.line(
                search_quality_table,
                "search_step",
                "f1_at_0_5",
                title="F1@0.5 vs search step",
            ),
            "search_quality/f1_top_true_edges": wandb.plot.line(
                search_quality_table,
                "search_step",
                "f1_top_true_edges",
                title="F1 Top-|E| vs search step",
            ),
        }
    )

    search_quality_by_num_nodes_table = wandb.Table(
        columns=[
            "search_step",
            "num_nodes",
            "average_precision",
            "roc_auc",
            "f1_top_true_edges",
            "sample_count",
        ]
    )
    for search_step in DIAGNOSTIC_SEARCH_STEPS:
        for num_nodes, metrics in sorted(
            quality_by_search_step_by_num_nodes[str(search_step)].items(),
            key=lambda item: int(item[0]),
        ):
            search_quality_by_num_nodes_table.add_data(
                search_step,
                int(num_nodes),
                metrics["average_precision"],
                metrics["roc_auc"],
                metrics["f1_top_true_edges"],
                metrics["sample_count"],
            )
    wandb.log(
        {
            "search_quality_by_num_nodes/average_precision": (
                search_quality_by_num_nodes_table
            )
        }
    )
    wandb.save(str(per_sample_path))
    wandb.save(str(quality_by_search_step_path))
    wandb.save(str(summary_path))
    wandb.save(str(output_dir / "predictions.pt"))

    print("Blind inference completed")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Samples: {summary['sample_count']}")
    print(f"Macro AP: {summary['macro_average_precision']:.6f}")
    print(f"Macro ROC-AUC: {summary['macro_roc_auc']:.6f}")
    print(f"Macro PR-AUC: {summary['macro_pr_auc']:.6f}")
    print(f"Macro F1@0.1: {summary['macro_f1_at_0_1']:.6f}")
    print(f"Macro Jaccard@0.1: {summary['macro_jaccard_at_0_1']:.6f}")
    print(f"Macro F1@0.5: {summary['macro_f1_at_0_5']:.6f}")
    print(f"Macro Jaccard@0.5: {summary['macro_jaccard_at_0_5']:.6f}")
    print(f"Macro F1 Top-|E|: {summary['macro_f1_top_true_edges']:.6f}")
    print(
        "Macro Jaccard Top-|E|: "
        f"{summary['macro_jaccard_top_true_edges']:.6f}"
    )
    wandb.finish()


if __name__ == "__main__":
    main()
