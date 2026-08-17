"""Refine supervised graph predictions with the frozen RESCENE v4 graph EBM."""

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

from modeling.v3_supervised_structural import (  # noqa: E402
    RESCENESupervisedStructuralModel,
)
from modeling.v4_graph_ebm import RESCENEGraphEBM  # noqa: E402


BATCH_SIZE = 4
NUM_WORKERS = 0
INFERENCE_SEED = 30042
TRAJECTORY_CHECKPOINTS = (0, 10, 25, 50, 100, 200)
DYNAMICS_FIELDS = ("threshold", "voter", "sis", "ising")

QUALITY_METRICS = (
    "average_precision",
    "roc_auc",
    "pr_auc",
    "f1_at_0_1",
    "jaccard_at_0_1",
    "f1_at_0_5",
    "jaccard_at_0_5",
    "f1_top_true_edges",
    "jaccard_top_true_edges",
)

BEST_BINARY_METRICS = ("f1", "jaccard", "precision", "recall", "edge_count")
OCCUPANCY_METRICS = ("average_precision", "roc_auc", "pr_auc")

PER_SAMPLE_FIELDS = [
    "relative_path",
    "dynamics",
    "num_nodes",
    "true_edge_count",
    "before_AP",
    "before_ROC_AUC",
    "before_PR_AUC",
    "before_F1_0.1",
    "before_Jaccard_0.1",
    "before_F1_0.5",
    "before_Jaccard_0.5",
    "before_F1_topE",
    "before_Jaccard_topE",
    "after_best_F1",
    "after_best_Jaccard",
    "after_best_precision",
    "after_best_recall",
    "after_best_edge_count",
    "after_occupancy_AP",
    "after_occupancy_ROC_AUC",
    "after_occupancy_PR_AUC",
    "initial_energy",
    "final_state_energy",
    "best_energy",
    "initial_energy_per_node",
    "final_state_energy_per_node",
    "best_energy_per_node",
    "overall_proposal_count",
    "overall_accept_count",
    "overall_acceptance_rate",
    "downhill_proposal_count",
    "downhill_accept_count",
    "uphill_proposal_count",
    "uphill_accept_count",
    "occupancy_sample_count",
]

TRAJECTORY_FIELDS = [
    "relative_path",
    "dynamics",
    "num_nodes",
    "step",
    "current_energy_per_node",
    "best_energy_per_node",
    "acceptance_rate_so_far",
    "current_edge_count",
    "best_edge_count",
    "best_F1",
    "best_Jaccard",
    "occupancy_AP",
    "occupancy_ROC_AUC",
    "occupancy_PR_AUC",
]


def _scalar_int(value: np.ndarray, field: str) -> int:
    scalar = np.asarray(value)
    if scalar.shape != ():
        raise ValueError(f"{field} must be a scalar")
    return int(scalar.item())


def _extract_support_rollouts(
    data: np.lib.npyio.NpzFile,
    dynamics: str,
    num_nodes: int,
) -> np.ndarray:
    states_key = f"{dynamics}_states"
    indices_key = f"{dynamics}_support_indices"
    if states_key not in data or indices_key not in data:
        raise KeyError(f"missing {states_key} or {indices_key}")
    states = np.asarray(data[states_key])
    support_indices = np.asarray(data[indices_key], dtype=np.int64)
    if dynamics == "voter":
        if states.ndim != 3 or support_indices.ndim != 1:
            raise ValueError("voter support arrays have invalid shapes")
        selected = states[support_indices]
    else:
        if states.ndim != 4 or support_indices.ndim != 1:
            raise ValueError(f"{dynamics} support arrays have invalid shapes")
        selected = states[:, support_indices, :, :]
        selected = selected.reshape(-1, selected.shape[-2], selected.shape[-1])
    if selected.ndim != 3 or selected.shape[0] != 12:
        raise ValueError(f"{dynamics} must provide exactly 12 support rollouts")
    if selected.shape[-1] != num_nodes or selected.shape[1] < 2:
        raise ValueError(f"{dynamics} support trajectory shape is inconsistent")
    if not np.all((selected == 0) | (selected == 1)):
        raise ValueError(f"{dynamics} support states must be binary")
    return np.transpose(selected, (0, 2, 1))[..., None].astype(
        np.float32, copy=False
    )


class V4RefinementDataset(Dataset):
    """Blind manifest dataset retaining every graph size in the requested split."""

    def __init__(self, split: str, data_root: Path) -> None:
        self.data_root = Path(data_root).resolve()
        manifest_path = self.data_root / "manifests" / "iid_all_families.json"
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if split not in manifest or not isinstance(manifest[split], list):
            raise KeyError(f"manifest does not contain list split {split!r}")
        graph_records: list[tuple[str, int]] = []
        for relative_path in manifest[split]:
            if not isinstance(relative_path, str):
                raise TypeError("manifest graph paths must be strings")
            with np.load(self.data_root / relative_path, allow_pickle=False) as data:
                num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
            if num_nodes <= 0:
                raise ValueError(f"graph has no nodes: {relative_path}")
            graph_records.append((relative_path, num_nodes))
        self.graph_count = len(graph_records)
        self.samples = [
            (relative_path, num_nodes, dynamics)
            for relative_path, num_nodes in graph_records
            for dynamics in DYNAMICS_FIELDS
        ]
        if not self.samples:
            raise ValueError(f"split {split!r} contains no samples")
        self.node_counts = sorted({num_nodes for _, num_nodes in graph_records})

    def __len__(self) -> int:
        return len(self.samples)

    def sample_num_nodes(self, sample_index: int) -> int:
        return int(self.samples[sample_index][1])

    def __getitem__(self, sample_index: int) -> dict[str, Any]:
        relative_path, expected_num_nodes, dynamics = self.samples[sample_index]
        with np.load(self.data_root / relative_path, allow_pickle=False) as data:
            num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
            adjacency = np.asarray(data["adjacency"])
            trajectories = _extract_support_rollouts(data, dynamics, num_nodes)
        if num_nodes != expected_num_nodes:
            raise ValueError("num_nodes changed after dataset indexing")
        if adjacency.dtype != np.uint8 or adjacency.shape != (num_nodes, num_nodes):
            raise ValueError("adjacency dtype or shape is invalid")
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
    def __init__(self, dataset: V4RefinementDataset, batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.buckets: dict[int, list[int]] = {}
        for sample_index in range(len(dataset)):
            self.buckets.setdefault(
                dataset.sample_num_nodes(sample_index), []
            ).append(sample_index)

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
            [sample["sample_index"] for sample in samples], dtype=torch.long
        ),
        "relative_path": [sample["relative_path"] for sample in samples],
        "dynamics": [sample["dynamics"] for sample in samples],
        "num_nodes": next(iter(node_counts)),
        "x": torch.stack([sample["x"] for sample in samples]),
        "adjacency": torch.stack([sample["adjacency"] for sample in samples]),
    }


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _require_finite(values: torch.Tensor, description: str) -> None:
    if not bool(torch.isfinite(values).all().item()):
        raise FloatingPointError(f"{description} contains NaN or Inf")


def _symmetrize_zero_diagonal(values: torch.Tensor) -> torch.Tensor:
    if values.ndim != 3 or values.shape[-2] != values.shape[-1]:
        raise ValueError("values must have shape [batch, nodes, nodes]")
    symmetric = 0.5 * (values + values.transpose(-1, -2))
    diagonal = torch.eye(values.shape[-1], dtype=torch.bool, device=values.device)
    return symmetric.masked_fill(diagonal, 0.0)


def _probabilities_from_logits(
    logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    symmetric_logits = _symmetrize_zero_diagonal(logits)
    probabilities = torch.sigmoid(symmetric_logits / temperature)
    diagonal = torch.eye(
        logits.shape[-1], dtype=torch.bool, device=logits.device
    )
    return probabilities.masked_fill(diagonal, 0.0)


def _require_binary_adjacency(
    adjacency: torch.Tensor,
    description: str,
) -> None:
    if adjacency.ndim != 3 or adjacency.shape[-2] != adjacency.shape[-1]:
        raise ValueError(f"{description} must have shape [batch, nodes, nodes]")
    if not torch.equal(adjacency, adjacency.transpose(-1, -2)):
        raise ValueError(f"{description} must be symmetric")
    if bool((torch.diagonal(adjacency, dim1=-2, dim2=-1) != 0).any().item()):
        raise ValueError(f"{description} diagonal must be zero")
    if not bool(((adjacency == 0) | (adjacency == 1)).all().item()):
        raise ValueError(f"{description} must contain only 0 or 1")


def _ranking_metrics(
    edge_scores: torch.Tensor,
    true_adjacency: torch.Tensor,
) -> dict[str, float]:
    num_nodes = int(true_adjacency.shape[0])
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    labels = true_adjacency[upper[0], upper[1]].numpy()
    scores = edge_scores[upper[0], upper[1]].numpy()
    positive_count = int(labels.sum())
    if positive_count == 0 or positive_count == labels.size:
        raise ValueError("ranking metrics require a non-empty, non-complete graph")
    precision_curve, recall_curve, _ = precision_recall_curve(labels, scores)
    predictions_at_0_1 = (scores >= 0.1).astype(np.float32)
    predictions_at_0_5 = (scores >= 0.5).astype(np.float32)
    top_true_edges = np.zeros_like(scores, dtype=np.float32)
    top_edge_ids = np.argsort(-scores, kind="stable")[:positive_count]
    top_true_edges[top_edge_ids] = 1.0
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(auc(recall_curve[::-1], precision_curve[::-1])),
        "f1_at_0_1": float(f1_score(labels, predictions_at_0_1, zero_division=0)),
        "jaccard_at_0_1": float(
            jaccard_score(labels, predictions_at_0_1, zero_division=0)
        ),
        "f1_at_0_5": float(f1_score(labels, predictions_at_0_5, zero_division=0)),
        "jaccard_at_0_5": float(
            jaccard_score(labels, predictions_at_0_5, zero_division=0)
        ),
        "f1_top_true_edges": float(
            f1_score(labels, top_true_edges, zero_division=0)
        ),
        "jaccard_top_true_edges": float(
            jaccard_score(labels, top_true_edges, zero_division=0)
        ),
    }


def _binary_metrics(
    adjacency: torch.Tensor,
    true_adjacency: torch.Tensor,
) -> dict[str, float | int]:
    num_nodes = int(true_adjacency.shape[0])
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    prediction = adjacency[upper[0], upper[1]].to(torch.bool)
    labels = true_adjacency[upper[0], upper[1]].to(torch.bool)
    true_positive = int((prediction & labels).sum().item())
    false_positive = int((prediction & ~labels).sum().item())
    false_negative = int((~prediction & labels).sum().item())
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0
        else 0.0
    )
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    union = true_positive + false_positive + false_negative
    return {
        "f1": float(f1),
        "jaccard": float(true_positive / union if union > 0 else 0.0),
        "precision": float(precision),
        "recall": float(recall),
        "edge_count": int(prediction.sum().item()),
    }


def refine_batch(
    supervised_model: RESCENESupervisedStructuralModel,
    ebm: RESCENEGraphEBM,
    x: torch.Tensor,
    mcmc_steps: int,
    mcmc_temperature: float,
    burn_in: int,
    initial_probability_temperature: float,
    generator: torch.Generator,
) -> dict[str, Any]:
    """Blindly search strict binary graphs with uniform edge-flip Metropolis MCMC."""
    if (
        mcmc_steps <= 0
        or not math.isfinite(mcmc_temperature)
        or mcmc_temperature <= 0
    ):
        raise ValueError("mcmc_steps and mcmc_temperature must be positive")
    if burn_in < 0 or burn_in >= mcmc_steps:
        raise ValueError("burn_in must satisfy 0 <= burn_in < mcmc_steps")
    if (
        not math.isfinite(initial_probability_temperature)
        or initial_probability_temperature <= 0
    ):
        raise ValueError("initial_probability_temperature must be positive")
    batch_size, _, num_nodes, _, _ = x.shape
    if num_nodes < 2:
        raise ValueError("edge-flip MCMC requires at least two nodes")
    with torch.no_grad():
        initial_logits = _symmetrize_zero_diagonal(supervised_model(x))
        _require_finite(initial_logits, "initial supervised logits")
        initial_probabilities = _probabilities_from_logits(
            initial_logits, initial_probability_temperature
        )
        _require_finite(initial_probabilities, "initial supervised probabilities")
        current_adjacency = (initial_probabilities >= 0.5).to(
            initial_probabilities.dtype
        )
        diagonal = torch.eye(num_nodes, dtype=torch.bool, device=x.device)
        current_adjacency = current_adjacency.masked_fill(diagonal, 0.0)
        _require_binary_adjacency(current_adjacency, "initial adjacency")
        current_energy = ebm(x, current_adjacency)
        _require_finite(current_energy, "initial MCMC energy")
        initial_energy = current_energy.clone()
        best_adjacency = current_adjacency.clone()
        best_energy = current_energy.clone()
        upper = torch.triu_indices(num_nodes, num_nodes, offset=1, device=x.device)
        possible_edge_count = int(upper.shape[1])
        batch_indices = torch.arange(batch_size, device=x.device)
        accepted_count = torch.zeros(batch_size, dtype=torch.long, device=x.device)
        downhill_proposal_count = torch.zeros_like(accepted_count)
        downhill_accept_count = torch.zeros_like(accepted_count)
        uphill_proposal_count = torch.zeros_like(accepted_count)
        uphill_accept_count = torch.zeros_like(accepted_count)
        occupancy_sum = torch.zeros_like(current_adjacency)
        occupancy_sample_count = 0
        diagnostic_steps = {
            step for step in TRAJECTORY_CHECKPOINTS if step <= mcmc_steps
        }
        diagnostic_steps.add(mcmc_steps)
        trajectory: dict[int, dict[str, Any]] = {}

        def save_checkpoint(step: int) -> None:
            trajectory[step] = {
                "current_adjacency": current_adjacency.cpu(),
                "best_adjacency": best_adjacency.cpu(),
                "current_energy": current_energy.cpu(),
                "best_energy": best_energy.cpu(),
                "acceptance_rate": (accepted_count.float() / max(step, 1)).cpu(),
                "occupancy_scores": (
                    (occupancy_sum / occupancy_sample_count).cpu()
                    if occupancy_sample_count > 0
                    else None
                ),
                "occupancy_sample_count": occupancy_sample_count,
            }

        save_checkpoint(0)
        mcmc_progress = tqdm(
            range(1, mcmc_steps + 1),
            desc=f"MCMC N={num_nodes}",
            ncols=120,
            dynamic_ncols=False,
            ascii=True,
            leave=False,
        )
        for step in mcmc_progress:
            edge_ids = torch.randint(
                possible_edge_count,
                (batch_size,),
                generator=generator,
                device=x.device,
            )
            row_indices = upper[0, edge_ids]
            column_indices = upper[1, edge_ids]
            proposed_adjacency = current_adjacency.clone()
            flipped_values = 1.0 - proposed_adjacency[
                batch_indices, row_indices, column_indices
            ]
            proposed_adjacency[
                batch_indices, row_indices, column_indices
            ] = flipped_values
            proposed_adjacency[
                batch_indices, column_indices, row_indices
            ] = flipped_values
            proposed_energy = ebm(x, proposed_adjacency)
            _require_finite(proposed_energy, "proposed MCMC energy")
            delta_energy = proposed_energy - current_energy
            _require_finite(delta_energy, "MCMC energy difference")
            downhill = delta_energy <= 0
            acceptance_probability = torch.exp(
                torch.clamp(-delta_energy / mcmc_temperature, max=0.0)
            )
            _require_finite(
                acceptance_probability, "MCMC acceptance probability"
            )
            uniforms = torch.rand(
                batch_size, generator=generator, device=x.device
            )
            accepted = downhill | (uniforms < acceptance_probability)
            uphill = ~downhill
            accepted_count += accepted.to(torch.long)
            downhill_proposal_count += downhill.to(torch.long)
            downhill_accept_count += (downhill & accepted).to(torch.long)
            uphill_proposal_count += uphill.to(torch.long)
            uphill_accept_count += (uphill & accepted).to(torch.long)
            current_adjacency = torch.where(
                accepted[:, None, None], proposed_adjacency, current_adjacency
            )
            current_energy = torch.where(
                accepted, proposed_energy, current_energy
            )
            improved = accepted & (current_energy < best_energy)
            best_adjacency = torch.where(
                improved[:, None, None], current_adjacency, best_adjacency
            )
            best_energy = torch.where(improved, current_energy, best_energy)
            if step > burn_in:
                occupancy_sum += current_adjacency
                occupancy_sample_count += 1
            if step in diagnostic_steps:
                save_checkpoint(step)
            mcmc_progress.set_postfix(
                step=step,
                energy=f"{current_energy.mean().item():.3f}",
                best_energy=f"{best_energy.mean().item():.3f}",
                accept_rate=f"{accepted_count.float().mean().item() / step:.3f}",
                best_edge_count=(
                    f"{best_adjacency[:, upper[0], upper[1]].sum(dim=1).float().mean().item():.1f}"
                ),
            )

        final_adjacency = current_adjacency.clone()
        final_energy = current_energy.clone()
        occupancy_scores = occupancy_sum / occupancy_sample_count
        _require_binary_adjacency(final_adjacency, "final MCMC adjacency")
        _require_binary_adjacency(best_adjacency, "best MCMC adjacency")
        _require_finite(occupancy_scores, "MCMC occupancy probability")
    return {
        "initial_scores": initial_probabilities.detach().cpu(),
        "initial_adjacency": (initial_probabilities >= 0.5).float().masked_fill(
            torch.eye(num_nodes, dtype=torch.bool, device=x.device), 0.0
        ).cpu(),
        "final_adjacency": final_adjacency.cpu(),
        "best_adjacency": best_adjacency.cpu(),
        "occupancy_scores": occupancy_scores.cpu(),
        "occupancy_sample_count": occupancy_sample_count,
        "trajectory": trajectory,
        "initial_energy": initial_energy.cpu(),
        "final_energy": final_energy.cpu(),
        "best_energy": best_energy.cpu(),
        "proposal_count": torch.full(
            (batch_size,), mcmc_steps, dtype=torch.long
        ),
        "accepted_count": accepted_count.cpu(),
        "downhill_proposal_count": downhill_proposal_count.cpu(),
        "downhill_accept_count": downhill_accept_count.cpu(),
        "uphill_proposal_count": uphill_proposal_count.cpu(),
        "uphill_accept_count": uphill_accept_count.cpu(),
    }


def _metric_summary(
    metric_rows: list[dict[str, Any]],
    names: tuple[str, ...],
) -> dict[str, float | int] | None:
    if not metric_rows:
        return None
    return {
        "sample_count": len(metric_rows),
        **{
            name: float(np.mean([float(row[name]) for row in metric_rows]))
            for name in names
        },
    }


def _energy_summary(
    rows: list[dict[str, Any]],
) -> dict[str, float | int] | None:
    if not rows:
        return None
    return {
        "sample_count": len(rows),
        "initial_energy": float(np.mean([row["initial_energy"] for row in rows])),
        "final_state_energy": float(
            np.mean([row["final_state_energy"] for row in rows])
        ),
        "best_energy": float(np.mean([row["best_energy"] for row in rows])),
        "initial_energy_per_node": float(
            np.mean([row["initial_energy_per_node"] for row in rows])
        ),
        "final_state_energy_per_node": float(
            np.mean([row["final_state_energy_per_node"] for row in rows])
        ),
        "best_energy_per_node": float(
            np.mean([row["best_energy_per_node"] for row in rows])
        ),
        "initial_to_final_drop": float(
            np.mean(
                [row["initial_energy"] - row["final_state_energy"] for row in rows]
            )
        ),
        "initial_to_best_drop": float(
            np.mean([row["initial_energy"] - row["best_energy"] for row in rows])
        ),
    }


def _acceptance_summary(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    proposal_count = sum(int(row["overall_proposal_count"]) for row in rows)
    accept_count = sum(int(row["overall_accept_count"]) for row in rows)
    downhill_proposals = sum(
        int(row["downhill_proposal_count"]) for row in rows
    )
    downhill_accepts = sum(int(row["downhill_accept_count"]) for row in rows)
    uphill_proposals = sum(int(row["uphill_proposal_count"]) for row in rows)
    uphill_accepts = sum(int(row["uphill_accept_count"]) for row in rows)
    return {
        "sample_count": len(rows),
        "overall_proposal_count": proposal_count,
        "overall_accept_count": accept_count,
        "overall_acceptance_rate": accept_count / proposal_count
        if proposal_count > 0
        else 0.0,
        "downhill_proposal_count": downhill_proposals,
        "downhill_accept_count": downhill_accepts,
        "downhill_acceptance_rate": downhill_accepts / downhill_proposals
        if downhill_proposals > 0
        else 0.0,
        "uphill_proposal_count": uphill_proposals,
        "uphill_accept_count": uphill_accepts,
        "uphill_acceptance_rate": uphill_accepts / uphill_proposals
        if uphill_proposals > 0
        else 0.0,
    }


def _section_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    evaluable_rows = [row for row in rows if row["before_metrics"] is not None]
    return {
        "sample_count": len(rows),
        "quality_evaluable_sample_count": len(evaluable_rows),
        "before": _metric_summary(
            [row["before_metrics"] for row in evaluable_rows], QUALITY_METRICS
        ),
        "after_best_binary": _metric_summary(
            [row["best_binary_metrics"] for row in rows],
            BEST_BINARY_METRICS,
        ),
        "after_occupancy": _metric_summary(
            [row["occupancy_metrics"] for row in evaluable_rows],
            OCCUPANCY_METRICS,
        ),
        "energy_diagnostics": _energy_summary(rows),
        "acceptance_diagnostics": _acceptance_summary(rows),
    }


def _group_summary(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row[field]), []).append(row)
    return {
        key: _section_summary(group_rows)
        for key, group_rows in grouped.items()
    }


def _trajectory_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row["step"]), []).append(row)
    return {
        str(step): {
            "sample_count": len(step_rows),
            "current_energy_per_node": float(
                np.mean([row["current_energy_per_node"] for row in step_rows])
            ),
            "best_energy_per_node": float(
                np.mean([row["best_energy_per_node"] for row in step_rows])
            ),
            "acceptance_rate_so_far": float(
                np.mean([row["acceptance_rate_so_far"] for row in step_rows])
            ),
            "current_edge_count": float(
                np.mean([row["current_edge_count"] for row in step_rows])
            ),
            "best_edge_count": float(
                np.mean([row["best_edge_count"] for row in step_rows])
            ),
            "best_f1": float(np.mean([row["best_F1"] for row in step_rows])),
            "best_jaccard": float(
                np.mean([row["best_Jaccard"] for row in step_rows])
            ),
            "occupancy_average_precision": (
                float(
                    np.mean(
                        [
                            row["occupancy_AP"]
                            for row in step_rows
                            if row["occupancy_AP"] is not None
                        ]
                    )
                )
                if any(row["occupancy_AP"] is not None for row in step_rows)
                else None
            ),
            "occupancy_roc_auc": (
                float(
                    np.mean(
                        [
                            row["occupancy_ROC_AUC"]
                            for row in step_rows
                            if row["occupancy_ROC_AUC"] is not None
                        ]
                    )
                )
                if any(row["occupancy_ROC_AUC"] is not None for row in step_rows)
                else None
            ),
            "occupancy_pr_auc": (
                float(
                    np.mean(
                        [
                            row["occupancy_PR_AUC"]
                            for row in step_rows
                            if row["occupancy_PR_AUC"] is not None
                        ]
                    )
                )
                if any(row["occupancy_PR_AUC"] is not None for row in step_rows)
                else None
            ),
        }
        for step, step_rows in sorted(grouped.items())
    }


def _csv_quality(metrics: dict[str, float]) -> dict[str, float]:
    return {
        "AP": metrics["average_precision"],
        "ROC_AUC": metrics["roc_auc"],
        "PR_AUC": metrics["pr_auc"],
        "F1_0.1": metrics["f1_at_0_1"],
        "Jaccard_0.1": metrics["jaccard_at_0_1"],
        "F1_0.5": metrics["f1_at_0_5"],
        "Jaccard_0.5": metrics["jaccard_at_0_5"],
        "F1_topE": metrics["f1_top_true_edges"],
        "Jaccard_topE": metrics["jaccard_top_true_edges"],
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refine supervised graphs with v4 EBM.")
    parser.add_argument(
        "--supervised-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "runs" / "v3_supervised_structural" / "best.pt",
    )
    parser.add_argument(
        "--ebm-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "runs" / "v4_graph_ebm" / "best.pt",
    )
    parser.add_argument(
        "--v2-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation" / "data" / "v2",
    )
    parser.add_argument("--split", type=str, default="test_iid")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "v4_graph_ebm_refinement",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--mcmc-steps", type=int, default=200)
    parser.add_argument("--mcmc-temperature", type=float, default=1.0)
    parser.add_argument("--burn-in", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    _set_seed(INFERENCE_SEED)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {args.device!r} was requested, but CUDA is unavailable"
        )
    supervised_path = args.supervised_checkpoint.resolve()
    ebm_path = args.ebm_checkpoint.resolve()
    if not supervised_path.is_file():
        raise FileNotFoundError(f"supervised checkpoint not found: {supervised_path}")
    if not ebm_path.is_file():
        raise FileNotFoundError(f"v4 EBM checkpoint not found: {ebm_path}")
    supervised_checkpoint = torch.load(
        supervised_path, map_location=device, weights_only=False
    )
    ebm_checkpoint = torch.load(ebm_path, map_location=device, weights_only=False)
    if "adjacency_forward_mode" not in ebm_checkpoint:
        raise KeyError(
            "v4 EBM checkpoint does not declare adjacency_forward_mode"
        )
    if ebm_checkpoint["adjacency_forward_mode"] != "straight_through_binary":
        raise ValueError(
            "v4 EBM checkpoint was not trained with straight-through binary adjacency"
        )
    supervised_model = RESCENESupervisedStructuralModel(
        **supervised_checkpoint["model_config"]
    ).to(device)
    supervised_model.load_state_dict(
        supervised_checkpoint["model_state_dict"], strict=True
    )
    ebm = RESCENEGraphEBM(**ebm_checkpoint["model_config"]).to(device)
    ebm.load_state_dict(ebm_checkpoint["model_state_dict"], strict=True)
    supervised_model.eval()
    ebm.eval()
    for parameter in supervised_model.parameters():
        parameter.requires_grad_(False)
    for parameter in ebm.parameters():
        parameter.requires_grad_(False)

    initial_probability_temperature = float(
        ebm_checkpoint["langevin_config"]["adjacency_temperature"]
    )
    configuration = {
        "sampler": "metropolis_edge_flip",
        "supervised_checkpoint": str(supervised_path),
        "supervised_checkpoint_epoch": int(supervised_checkpoint["epoch"]),
        "ebm_checkpoint": str(ebm_path),
        "ebm_checkpoint_epoch": int(ebm_checkpoint["epoch"]),
        "v2_root": str(args.v2_root.resolve()),
        "split": args.split,
        "mcmc_steps": args.mcmc_steps,
        "mcmc_temperature": args.mcmc_temperature,
        "burn_in": args.burn_in,
        "initial_probability_temperature": initial_probability_temperature,
        "before_score_mode": "supervised_soft_probability",
        "after_score_mode": "binary_adjacency",
        "after_occupancy_score_mode": "mcmc_edge_occupancy_probability",
        "seed": INFERENCE_SEED,
        "device": str(device),
    }
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = V4RefinementDataset(args.split, args.v2_root)
    configuration.update(
        {
            "total_graph_count": dataset.graph_count,
            "total_sample_count": len(dataset),
            "node_counts": dataset.node_counts,
            "min_num_nodes": min(dataset.node_counts),
            "max_num_nodes": max(dataset.node_counts),
            "in_range_sample_count": sum(
                dataset.sample_num_nodes(index) <= 50
                for index in range(len(dataset))
            ),
            "extrapolation_sample_count": sum(
                dataset.sample_num_nodes(index) > 50
                for index in range(len(dataset))
            ),
        }
    )
    loader = DataLoader(
        dataset,
        batch_sampler=SameNodeCountBatchSampler(dataset, BATCH_SIZE),
        num_workers=NUM_WORKERS,
        collate_fn=_collate_same_node_count,
        pin_memory=device.type == "cuda",
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(INFERENCE_SEED)
    wandb.init(project="RESCENE", job_type="inference", config=configuration)
    wandb.run.name = (
        f"refine_v4_epoch{ebm_checkpoint['epoch']}_{args.split}"
    )

    result_rows: list[dict[str, Any]] = []
    per_sample_rows: list[dict[str, Any]] = []
    trajectory_rows: list[dict[str, Any]] = []
    skipped_empty_graph_samples: list[dict[str, Any]] = []
    skipped_complete_graph_samples: list[dict[str, Any]] = []
    progress = tqdm(
        loader,
        desc="Refinement inference",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=False,
    )
    for batch in progress:
        x = batch["x"].to(device)
        inferred = refine_batch(
            supervised_model=supervised_model,
            ebm=ebm,
            x=x,
            mcmc_steps=args.mcmc_steps,
            mcmc_temperature=args.mcmc_temperature,
            burn_in=args.burn_in,
            initial_probability_temperature=initial_probability_temperature,
            generator=generator,
        )
        true_adjacency_batch = batch["adjacency"]
        num_nodes = int(batch["num_nodes"])
        upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
        for index in range(int(x.shape[0])):
            true_adjacency = true_adjacency_batch[index]
            labels = true_adjacency[upper[0], upper[1]]
            positive_count = int(labels.sum().item())
            possible_edge_count = int(labels.numel())
            initial_energy = float(inferred["initial_energy"][index].item())
            final_state_energy = float(inferred["final_energy"][index].item())
            best_energy = float(inferred["best_energy"][index].item())
            proposal_count = int(inferred["proposal_count"][index].item())
            accepted_count = int(inferred["accepted_count"][index].item())
            record: dict[str, Any] = {
                "relative_path": batch["relative_path"][index],
                "dynamics": batch["dynamics"][index],
                "num_nodes": num_nodes,
                "true_edge_count": positive_count,
                "before_metrics": None,
                "best_binary_metrics": None,
                "occupancy_metrics": None,
                "initial_energy": initial_energy,
                "final_state_energy": final_state_energy,
                "best_energy": best_energy,
                "initial_energy_per_node": initial_energy / num_nodes,
                "final_state_energy_per_node": final_state_energy / num_nodes,
                "best_energy_per_node": best_energy / num_nodes,
                "overall_proposal_count": proposal_count,
                "overall_accept_count": accepted_count,
                "overall_acceptance_rate": accepted_count / proposal_count,
                "downhill_proposal_count": int(
                    inferred["downhill_proposal_count"][index].item()
                ),
                "downhill_accept_count": int(
                    inferred["downhill_accept_count"][index].item()
                ),
                "uphill_proposal_count": int(
                    inferred["uphill_proposal_count"][index].item()
                ),
                "uphill_accept_count": int(
                    inferred["uphill_accept_count"][index].item()
                ),
                "occupancy_sample_count": inferred["occupancy_sample_count"],
            }
            best_binary_metrics = _binary_metrics(
                inferred["best_adjacency"][index], true_adjacency
            )
            record["best_binary_metrics"] = best_binary_metrics
            if positive_count == 0:
                skipped_empty_graph_samples.append(
                    {
                        "relative_path": record["relative_path"],
                        "dynamics": record["dynamics"],
                        "num_nodes": num_nodes,
                    }
                )
            elif positive_count == possible_edge_count:
                skipped_complete_graph_samples.append(
                    {
                        "relative_path": record["relative_path"],
                        "dynamics": record["dynamics"],
                        "num_nodes": num_nodes,
                    }
                )
            else:
                before_metrics = _ranking_metrics(
                    inferred["initial_scores"][index], true_adjacency
                )
                occupancy_metrics = _ranking_metrics(
                    inferred["occupancy_scores"][index], true_adjacency
                )
                record["before_metrics"] = before_metrics
                record["occupancy_metrics"] = occupancy_metrics
            if record["before_metrics"] is not None:
                before_csv: dict[str, float | None] = _csv_quality(
                    record["before_metrics"]
                )
            else:
                before_csv = {
                    "AP": None,
                    "ROC_AUC": None,
                    "PR_AUC": None,
                    "F1_0.1": None,
                    "Jaccard_0.1": None,
                    "F1_0.5": None,
                    "Jaccard_0.5": None,
                    "F1_topE": None,
                    "Jaccard_topE": None,
                }
            occupancy_metrics = record["occupancy_metrics"]
            per_sample_rows.append(
                {
                    "relative_path": record["relative_path"],
                    "dynamics": record["dynamics"],
                    "num_nodes": num_nodes,
                    "true_edge_count": positive_count,
                    **{
                        f"before_{name}": value
                        for name, value in before_csv.items()
                    },
                    "after_best_F1": best_binary_metrics["f1"],
                    "after_best_Jaccard": best_binary_metrics["jaccard"],
                    "after_best_precision": best_binary_metrics["precision"],
                    "after_best_recall": best_binary_metrics["recall"],
                    "after_best_edge_count": best_binary_metrics["edge_count"],
                    "after_occupancy_AP": (
                        occupancy_metrics["average_precision"]
                        if occupancy_metrics is not None
                        else None
                    ),
                    "after_occupancy_ROC_AUC": (
                        occupancy_metrics["roc_auc"]
                        if occupancy_metrics is not None
                        else None
                    ),
                    "after_occupancy_PR_AUC": (
                        occupancy_metrics["pr_auc"]
                        if occupancy_metrics is not None
                        else None
                    ),
                    **{
                        field: record[field]
                        for field in PER_SAMPLE_FIELDS
                        if field in record
                    },
                }
            )
            for step, checkpoint in sorted(inferred["trajectory"].items()):
                best_metrics = _binary_metrics(
                    checkpoint["best_adjacency"][index], true_adjacency
                )
                occupancy_at_step = None
                if (
                    checkpoint["occupancy_scores"] is not None
                    and record["before_metrics"] is not None
                ):
                    occupancy_at_step = _ranking_metrics(
                        checkpoint["occupancy_scores"][index], true_adjacency
                    )
                trajectory_rows.append(
                    {
                        "relative_path": record["relative_path"],
                        "dynamics": record["dynamics"],
                        "num_nodes": num_nodes,
                        "step": step,
                        "current_energy_per_node": float(
                            checkpoint["current_energy"][index].item() / num_nodes
                        ),
                        "best_energy_per_node": float(
                            checkpoint["best_energy"][index].item() / num_nodes
                        ),
                        "acceptance_rate_so_far": float(
                            checkpoint["acceptance_rate"][index].item()
                        ),
                        "current_edge_count": int(
                            checkpoint["current_adjacency"][index][
                                upper[0], upper[1]
                            ].sum().item()
                        ),
                        "best_edge_count": int(best_metrics["edge_count"]),
                        "best_F1": best_metrics["f1"],
                        "best_Jaccard": best_metrics["jaccard"],
                        "occupancy_AP": (
                            occupancy_at_step["average_precision"]
                            if occupancy_at_step is not None
                            else None
                        ),
                        "occupancy_ROC_AUC": (
                            occupancy_at_step["roc_auc"]
                            if occupancy_at_step is not None
                            else None
                        ),
                        "occupancy_PR_AUC": (
                            occupancy_at_step["pr_auc"]
                            if occupancy_at_step is not None
                            else None
                        ),
                    }
                )
            result_rows.append(record)
        if result_rows:
            progress.set_postfix(
                step=args.mcmc_steps,
                energy=f"{np.mean([row['final_state_energy'] for row in result_rows]):.3f}",
                best_energy=f"{np.mean([row['best_energy'] for row in result_rows]):.3f}",
                accept_rate=f"{np.mean([row['overall_acceptance_rate'] for row in result_rows]):.3f}",
                best_edge_count=f"{np.mean([float(row['best_binary_metrics']['edge_count']) for row in result_rows]):.1f}",
            )

    all_summary = _section_summary(result_rows)
    in_range_rows = [row for row in result_rows if row["num_nodes"] <= 50]
    extrapolation_rows = [row for row in result_rows if row["num_nodes"] > 50]
    in_range_summary = _section_summary(in_range_rows)
    extrapolation_summary = _section_summary(extrapolation_rows)
    trajectory_summary = _trajectory_summary(trajectory_rows)
    summary = {
        "sampler": "metropolis_edge_flip",
        "mcmc_steps": args.mcmc_steps,
        "mcmc_temperature": args.mcmc_temperature,
        "burn_in": args.burn_in,
        "before_score_mode": "supervised_soft_probability",
        "after_score_mode": "binary_adjacency",
        "after_occupancy_score_mode": "mcmc_edge_occupancy_probability",
        "supervised_checkpoint": str(supervised_path),
        "ebm_checkpoint": str(ebm_path),
        "inference_config": configuration,
        "total_graph_count": dataset.graph_count,
        "total_sample_count": len(dataset),
        "evaluated_quality_sample_count": all_summary[
            "quality_evaluable_sample_count"
        ],
        "node_counts": dataset.node_counts,
        "min_num_nodes": min(dataset.node_counts),
        "max_num_nodes": max(dataset.node_counts),
        "in_range_sample_count": configuration["in_range_sample_count"],
        "extrapolation_sample_count": configuration[
            "extrapolation_sample_count"
        ],
        "energy_diagnostics_sample_count": len(result_rows),
        "quality_evaluable_sample_count": all_summary[
            "quality_evaluable_sample_count"
        ],
        "trajectory_sample_count": len(result_rows),
        "skipped_empty_graph_count": len(skipped_empty_graph_samples),
        "skipped_empty_graph_samples": skipped_empty_graph_samples,
        "skipped_complete_graph_count": len(skipped_complete_graph_samples),
        "skipped_complete_graph_samples": skipped_complete_graph_samples,
        "before": all_summary["before"],
        "after_best_binary": all_summary["after_best_binary"],
        "after_occupancy": all_summary["after_occupancy"],
        "energy_diagnostics": all_summary["energy_diagnostics"],
        "acceptance_diagnostics": all_summary["acceptance_diagnostics"],
        "all": all_summary,
        "in_range": in_range_summary,
        "extrapolation": extrapolation_summary,
        "by_dynamics": _group_summary(result_rows, "dynamics"),
        "by_num_nodes": _group_summary(result_rows, "num_nodes"),
        "trajectory": trajectory_summary,
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)
    per_sample_path = output_dir / "per_sample.csv"
    with per_sample_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PER_SAMPLE_FIELDS)
        writer.writeheader()
        writer.writerows(per_sample_rows)
    trajectory_path = output_dir / "trajectory.csv"
    with trajectory_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRAJECTORY_FIELDS)
        writer.writeheader()
        writer.writerows(trajectory_rows)

    wandb.define_metric("mcmc/step")
    for name in (
        "current_energy_per_node",
        "best_energy_per_node",
        "acceptance_rate",
        "current_edge_count",
        "best_edge_count",
        "best_f1",
        "best_jaccard",
        "occupancy_AP",
        "occupancy_ROC_AUC",
        "occupancy_PR_AUC",
    ):
        wandb.define_metric(f"mcmc/{name}", step_metric="mcmc/step")
    for step_text, metrics in trajectory_summary.items():
        payload = {
            "mcmc/step": int(step_text),
            "mcmc/current_energy_per_node": metrics["current_energy_per_node"],
            "mcmc/best_energy_per_node": metrics["best_energy_per_node"],
            "mcmc/acceptance_rate": metrics["acceptance_rate_so_far"],
            "mcmc/current_edge_count": metrics["current_edge_count"],
            "mcmc/best_edge_count": metrics["best_edge_count"],
            "mcmc/best_f1": metrics["best_f1"],
            "mcmc/best_jaccard": metrics["best_jaccard"],
        }
        if metrics["occupancy_average_precision"] is not None:
            payload.update(
                {
                    "mcmc/occupancy_AP": metrics["occupancy_average_precision"],
                    "mcmc/occupancy_ROC_AUC": metrics["occupancy_roc_auc"],
                    "mcmc/occupancy_PR_AUC": metrics["occupancy_pr_auc"],
                }
            )
        wandb.log(payload)
    for section_name in ("before", "after_best_binary", "after_occupancy"):
        section = summary[section_name]
        if section is not None:
            for name, value in section.items():
                if name != "sample_count":
                    wandb.run.summary[f"{section_name}/{name}"] = float(value)
    for name, value in summary["energy_diagnostics"].items():
        wandb.run.summary[f"energy/{name}"] = value
    for name, value in summary["acceptance_diagnostics"].items():
        wandb.run.summary[f"acceptance/{name}"] = value
    wandb.save(str(summary_path))
    wandb.save(str(per_sample_path))
    wandb.save(str(trajectory_path))
    wandb.finish()

    print("v4 graph EBM refinement completed")
    print(f"Samples: {len(dataset)}")
    print(f"Skipped empty graph samples: {len(skipped_empty_graph_samples)}")
    print(f"Skipped complete graph samples: {len(skipped_complete_graph_samples)}")
    for label, size_range in (
        ("ALL", "all"),
        ("N <= 50", "in_range"),
        ("N > 50", "extrapolation"),
    ):
        print(label)
        range_summary = summary[size_range]
        if range_summary["before"] is None:
            print("  no evaluable samples")
            continue
        print(f"  quality samples: {range_summary['before']['sample_count']}")
        print(
            "  before AP: "
            f"{range_summary['before']['average_precision']:.6f}"
        )
        print(
            "  after best-binary F1: "
            f"{range_summary['after_best_binary']['f1']:.6f}"
        )
        print(
            "  after occupancy AP: "
            f"{range_summary['after_occupancy']['average_precision']:.6f}"
        )
        print(
            "  MCMC acceptance rate: "
            f"{range_summary['acceptance_diagnostics']['overall_acceptance_rate']:.6f}"
        )


if __name__ == "__main__":
    main()
