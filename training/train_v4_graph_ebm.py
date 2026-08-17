"""Train the size-agnostic one-hop RESCENE graph EBM."""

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
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modeling.v3_supervised_structural import (  # noqa: E402
    RESCENESupervisedStructuralModel,
)
from modeling.v4_graph_ebm import RESCENEGraphEBM  # noqa: E402


DYNAMICS_FIELDS = ("threshold", "voter", "sis", "ising")
EPOCHS = 50
BATCH_SIZE = 4
NUM_WORKERS = 0
LEARNING_RATE = 1.0e-3
WEIGHT_DECAY = 1.0e-4
SEED = 42
VALIDATION_SEED = SEED + 10_000

ADJACENCY_TEMPERATURE = 1.0
INITIAL_LOGIT_MAGNITUDE = 4.0
INITIAL_LOGIT_JITTER = 0.05
LANGEVIN_INITIAL_STEPS = 20
LANGEVIN_PERSISTENT_STEPS = 8
LANGEVIN_VALIDATION_STEPS = 20
LANGEVIN_STEP_SIZE = 0.05
LANGEVIN_TEMPERATURE = 0.01
PERSISTENT_RESTART_PROBABILITY = 0.05
ENERGY_REG_WEIGHT = 1.0e-3

NEGATIVE_SOURCES = ("sparse", "dense", "balanced", "supervised", "global")
ARTIFICIAL_NEGATIVE_SOURCES = ("sparse", "dense", "balanced")
ARTIFICIAL_NEGATIVE_SEVERITIES = ("near", "medium", "far")

MODEL_CONFIG = {
    "input_dim": 1,
    "d_model": 64,
    "tcn_layers": 2,
    "dropout": 0.0,
}

SOURCE_METRIC_FIELDS = [
    field
    for source in NEGATIVE_SOURCES
    for field in (
        f"{source}_negative_energy_per_node",
        f"{source}_gap_per_node",
        f"{source}_rank_accuracy",
        f"{source}_valid_count",
        f"{source}_edge_count",
        f"{source}_edge_count_delta",
    )
]
SEVERITY_COUNT_FIELDS = [
    f"{source}_{severity}_count"
    for source in ARTIFICIAL_NEGATIVE_SOURCES
    for severity in ARTIFICIAL_NEGATIVE_SEVERITIES
]
TRAIN_METRIC_FIELDS = [
    "loss",
    "contrastive_loss",
    "energy_regularization",
    "cd_loss",
    "energy_reg",
    "total_loss",
    "positive_energy_per_node",
    "negative_energy_per_node",
    "gap_per_node",
    "rank_accuracy",
    "true_edge_count",
    "true_density",
    *SOURCE_METRIC_FIELDS,
    *SEVERITY_COUNT_FIELDS,
    "sparse_invalid_count",
    "dense_invalid_count",
    "balanced_invalid_count",
    "supervised_exact_match_count",
    "global_exact_match_count",
    "negative_density",
    "langevin_change",
    "langevin_initial_energy_per_node",
    "langevin_final_energy_per_node",
    "langevin_energy_drop_per_node",
    "langevin_gradient_abs_mean",
    "langevin_update_abs_mean",
    "persistent_restart_fraction",
]
VALIDATION_METRIC_FIELDS = [
    "positive_energy_per_node",
    "negative_energy_per_node",
    "gap_per_node",
    "rank_accuracy",
    "combined_rank_accuracy",
    "worst_negative_rank_accuracy",
    "density_bidirectional_rank",
    "mean_gap_per_node",
    "true_edge_count",
    "true_density",
    *SOURCE_METRIC_FIELDS,
    *SEVERITY_COUNT_FIELDS,
    "sparse_invalid_count",
    "dense_invalid_count",
    "balanced_invalid_count",
    "supervised_exact_match_count",
    "global_exact_match_count",
]
HISTORY_FIELDS = [
    "epoch",
    *[f"train_{field}" for field in TRAIN_METRIC_FIELDS],
    *[f"validation_{field}" for field in VALIDATION_METRIC_FIELDS],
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


class V4GraphEBMDataset(Dataset):
    """Manifest dataset retaining every graph size without padding or filtering."""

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
        self.samples = [
            (relative_path, num_nodes, dynamics)
            for relative_path, num_nodes in graph_records
            for dynamics in DYNAMICS_FIELDS
        ]
        if not self.samples:
            raise ValueError(f"split {split!r} contains no samples")
        self.node_counts = sorted({record[1] for record in self.samples})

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
    def __init__(self, dataset: V4GraphEBMDataset, batch_size: int, shuffle: bool) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.buckets: dict[int, list[int]] = {}
        for sample_index in range(len(dataset)):
            self.buckets.setdefault(
                dataset.sample_num_nodes(sample_index), []
            ).append(sample_index)

    def __iter__(self) -> Iterator[list[int]]:
        batches = []
        for num_nodes in sorted(self.buckets):
            indices = self.buckets[num_nodes].copy()
            if self.shuffle:
                random.shuffle(indices)
            batches.extend(
                indices[start : start + self.batch_size]
                for start in range(0, len(indices), self.batch_size)
            )
        if self.shuffle:
            random.shuffle(batches)
        yield from batches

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


def symmetrize_zero_diagonal(values: torch.Tensor) -> torch.Tensor:
    if values.ndim != 3 or values.shape[-2] != values.shape[-1]:
        raise ValueError("values must have shape [batch, nodes, nodes]")
    symmetric = 0.5 * (values + values.transpose(-1, -2))
    diagonal = torch.eye(values.shape[-1], dtype=torch.bool, device=values.device)
    return symmetric.masked_fill(diagonal, 0.0)


def _require_finite(values: torch.Tensor, description: str) -> None:
    if not bool(torch.isfinite(values).all().item()):
        raise FloatingPointError(f"{description} contains NaN or Inf")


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


def _edge_counts(adjacency: torch.Tensor) -> torch.Tensor:
    upper = torch.triu_indices(
        adjacency.shape[-1], adjacency.shape[-1], offset=1, device=adjacency.device
    )
    return adjacency[:, upper[0], upper[1]].sum(dim=1)


def _sample_edit_count(
    maximum_edits: int,
    severity: str,
    generator: torch.Generator,
) -> int:
    if maximum_edits <= 0:
        raise ValueError("maximum_edits must be positive")
    if severity == "near":
        lower = 1
        upper = min(3, maximum_edits)
    elif severity == "medium":
        lower = max(1, math.ceil(0.10 * maximum_edits))
        upper = min(maximum_edits, max(lower, math.ceil(0.30 * maximum_edits)))
    elif severity == "far":
        lower = max(1, math.ceil(0.40 * maximum_edits))
        upper = maximum_edits
    else:
        raise ValueError(f"unknown artificial-negative severity: {severity}")
    return int(
        torch.randint(lower, upper + 1, (), generator=generator).item()
    )


def make_artificial_negative_batch(
    positive_adjacency: torch.Tensor,
    generator: torch.Generator,
) -> dict[str, dict[str, Any]]:
    """Construct fresh sparse, dense, and edge-count-balanced binary negatives."""
    _require_binary_adjacency(positive_adjacency, "positive adjacency")
    batch_size, num_nodes, _ = positive_adjacency.shape
    upper = torch.triu_indices(
        num_nodes, num_nodes, offset=1, device=positive_adjacency.device
    )
    possible_edge_count = int(upper.shape[1])
    positive_upper = positive_adjacency[:, upper[0], upper[1]]
    output: dict[str, dict[str, Any]] = {}
    for source in ARTIFICIAL_NEGATIVE_SOURCES:
        adjacency = positive_adjacency.clone()
        valid_mask = torch.zeros(
            batch_size, dtype=torch.bool, device=positive_adjacency.device
        )
        severities: list[str | None] = [None] * batch_size
        for batch_index in range(batch_size):
            edge_positions = torch.nonzero(
                positive_upper[batch_index] == 1, as_tuple=False
            ).flatten()
            non_edge_positions = torch.nonzero(
                positive_upper[batch_index] == 0, as_tuple=False
            ).flatten()
            true_edge_count = int(edge_positions.numel())
            non_edge_count = int(non_edge_positions.numel())
            if source == "sparse":
                maximum_edits = true_edge_count
            elif source == "dense":
                if true_edge_count > 0:
                    maximum_edits = min(
                        non_edge_count, max(1, 2 * true_edge_count)
                    )
                else:
                    maximum_edits = min(
                        non_edge_count,
                        max(1, math.ceil(0.10 * possible_edge_count)),
                    )
            else:
                maximum_edits = min(true_edge_count, non_edge_count)
            if maximum_edits == 0:
                continue
            severity = ARTIFICIAL_NEGATIVE_SEVERITIES[
                int(
                    torch.randint(
                        len(ARTIFICIAL_NEGATIVE_SEVERITIES),
                        (),
                        generator=generator,
                    ).item()
                )
            ]
            edit_count = _sample_edit_count(maximum_edits, severity, generator)
            if source in ("sparse", "balanced"):
                removed_ids = torch.randperm(
                    true_edge_count, generator=generator, device="cpu"
                )[:edit_count].to(positive_adjacency.device)
                removed_positions = edge_positions[removed_ids]
                removed_rows = upper[0, removed_positions]
                removed_columns = upper[1, removed_positions]
                adjacency[batch_index, removed_rows, removed_columns] = 0.0
                adjacency[batch_index, removed_columns, removed_rows] = 0.0
            if source in ("dense", "balanced"):
                added_ids = torch.randperm(
                    non_edge_count, generator=generator, device="cpu"
                )[:edit_count].to(positive_adjacency.device)
                added_positions = non_edge_positions[added_ids]
                added_rows = upper[0, added_positions]
                added_columns = upper[1, added_positions]
                adjacency[batch_index, added_rows, added_columns] = 1.0
                adjacency[batch_index, added_columns, added_rows] = 1.0
            valid_mask[batch_index] = True
            severities[batch_index] = severity
        _require_binary_adjacency(adjacency, f"{source} negative adjacency")
        negative_edge_counts = _edge_counts(adjacency)
        true_edge_counts = _edge_counts(positive_adjacency)
        exact_match = (adjacency == positive_adjacency).reshape(batch_size, -1).all(
            dim=1
        )
        if bool((valid_mask & exact_match).any().item()):
            raise RuntimeError(f"valid {source} negative matches the positive graph")
        if source == "sparse":
            relation_holds = negative_edge_counts < true_edge_counts
        elif source == "dense":
            relation_holds = negative_edge_counts > true_edge_counts
        else:
            relation_holds = negative_edge_counts == true_edge_counts
        if bool((valid_mask & ~relation_holds).any().item()):
            raise RuntimeError(f"valid {source} negative violates its edge-count rule")
        output[source] = {
            "adjacency": adjacency,
            "valid_mask": valid_mask,
            "severities": severities,
        }
    return output


def make_random_negative_logits(
    batch_size: int,
    num_nodes: int,
    generator: torch.Generator,
) -> torch.Tensor:
    probabilities = 0.05 + 0.90 * torch.rand(batch_size, generator=generator)
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    uniforms = torch.rand(batch_size, upper.shape[1], generator=generator)
    edges = (uniforms < probabilities[:, None]).to(torch.float32)
    adjacency = torch.zeros(batch_size, num_nodes, num_nodes)
    adjacency[:, upper[0], upper[1]] = edges
    adjacency[:, upper[1], upper[0]] = edges
    logits = (2.0 * adjacency - 1.0) * INITIAL_LOGIT_MAGNITUDE
    if INITIAL_LOGIT_JITTER > 0:
        jitter_upper = torch.triu(
            torch.randn(logits.shape, generator=generator), diagonal=1
        )
        logits = logits + INITIAL_LOGIT_JITTER * (
            jitter_upper + jitter_upper.transpose(-1, -2)
        )
    return symmetrize_zero_diagonal(logits)


def langevin_sample(
    model: RESCENEGraphEBM,
    x: torch.Tensor,
    initial_logits: torch.Tensor,
    num_steps: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    previous_mode = model.training
    model.eval()
    z = symmetrize_zero_diagonal(initial_logits.detach().clone())
    _require_finite(z, "initial Langevin logits")
    initial_z = z.clone()
    initial_energy = model(
        x,
        model.logits_to_straight_through_adjacency(
            z, ADJACENCY_TEMPERATURE
        ),
    ).detach()
    _require_finite(initial_energy, "initial Langevin energy")
    noise_scale = math.sqrt(2.0 * LANGEVIN_STEP_SIZE * LANGEVIN_TEMPERATURE)
    upper = torch.triu_indices(
        z.shape[-1], z.shape[-1], offset=1, device=z.device
    )
    gradient_abs_sum = z.new_zeros(z.shape[0])
    update_abs_sum = z.new_zeros(z.shape[0])
    for _ in range(num_steps):
        z = z.detach().requires_grad_(True)
        adjacency = model.logits_to_straight_through_adjacency(
            z, ADJACENCY_TEMPERATURE
        )
        energy = model(x, adjacency)
        _require_finite(energy, "Langevin energy")
        gradient = torch.autograd.grad(energy.sum(), z)[0]
        gradient = 2.0 * symmetrize_zero_diagonal(gradient)
        _require_finite(gradient, "Langevin gradient")
        noise_upper = torch.triu(
            torch.randn(z.shape, generator=generator, device="cpu").to(z.device),
            diagonal=1,
        )
        noise = noise_upper + noise_upper.transpose(-1, -2)
        update = -LANGEVIN_STEP_SIZE * gradient + noise_scale * noise
        _require_finite(update, "Langevin update")
        gradient_abs_sum += gradient[
            :, upper[0], upper[1]
        ].detach().abs().mean(dim=1)
        update_abs_sum += update[
            :, upper[0], upper[1]
        ].detach().abs().mean(dim=1)
        z = symmetrize_zero_diagonal(z + update)
        _require_finite(z, "updated Langevin logits")
    negative_logits = z.detach()
    negative_adjacency = model.logits_to_straight_through_adjacency(
        negative_logits, ADJACENCY_TEMPERATURE
    )
    final_energy = model(x, negative_adjacency).detach()
    _require_finite(final_energy, "final Langevin energy")
    negative_density = negative_adjacency[
        :, upper[0], upper[1]
    ].detach().mean(dim=1)
    langevin_change = (
        negative_logits[:, upper[0], upper[1]]
        - initial_z[:, upper[0], upper[1]]
    ).abs().mean(dim=1)
    _require_finite(negative_density, "negative density")
    _require_finite(langevin_change, "Langevin change")
    gradient_abs_mean = gradient_abs_sum / num_steps
    update_abs_mean = update_abs_sum / num_steps
    _require_finite(gradient_abs_mean, "Langevin gradient absolute mean")
    _require_finite(update_abs_mean, "Langevin update absolute mean")
    model.train(previous_mode)
    return negative_logits, {
        "initial_energy": initial_energy,
        "final_energy": final_energy,
        "negative_density": negative_density,
        "langevin_change": langevin_change,
        "gradient_abs_mean": gradient_abs_mean,
        "update_abs_mean": update_abs_mean,
    }


def persistent_langevin_batch(
    model: RESCENEGraphEBM,
    x: torch.Tensor,
    sample_indices: list[int],
    buffer: dict[int, torch.Tensor],
    generator: torch.Generator,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], float]:
    use_long = []
    for sample_index in sample_indices:
        restart = sample_index not in buffer
        if not restart:
            restart = bool(
                torch.rand((), generator=generator).item()
                < PERSISTENT_RESTART_PROBABILITY
            )
        use_long.append(restart)
    long_mask = torch.tensor(use_long, dtype=torch.bool, device=x.device)
    short_mask = ~long_mask
    batch_size, _, num_nodes, _, _ = x.shape
    output = x.new_empty(batch_size, num_nodes, num_nodes)
    diagnostics = {
        name: x.new_empty(batch_size)
        for name in (
            "initial_energy",
            "final_energy",
            "negative_density",
            "langevin_change",
            "gradient_abs_mean",
            "update_abs_mean",
        )
    }
    if bool(long_mask.any().item()):
        initial = make_random_negative_logits(
            int(long_mask.sum().item()), num_nodes, generator
        ).to(x.device)
        sampled, values = langevin_sample(
            model, x[long_mask], initial, LANGEVIN_INITIAL_STEPS, generator
        )
        output[long_mask] = sampled
        for name in diagnostics:
            diagnostics[name][long_mask] = values[name]
    if bool(short_mask.any().item()):
        short_indices = [
            index for index, long in zip(sample_indices, use_long) if not long
        ]
        initial = torch.stack([buffer[index] for index in short_indices]).to(x.device)
        sampled, values = langevin_sample(
            model, x[short_mask], initial, LANGEVIN_PERSISTENT_STEPS, generator
        )
        output[short_mask] = sampled
        for name in diagnostics:
            diagnostics[name][short_mask] = values[name]
    for batch_index, sample_index in enumerate(sample_indices):
        buffer[sample_index] = output[batch_index].detach().cpu().clone()
    return output, diagnostics, sum(use_long) / batch_size


def _add(accumulator: dict[str, float], name: str, value: float) -> None:
    accumulator[name] = accumulator.get(name, 0.0) + value


def _accumulate_source_diagnostics(
    accumulator: dict[str, float],
    source: str,
    positive_norm: torch.Tensor,
    negative_norm: torch.Tensor,
    valid_mask: torch.Tensor,
    true_edge_counts: torch.Tensor,
    negative_edge_counts: torch.Tensor,
) -> None:
    valid_count = int(valid_mask.sum().item())
    _add(accumulator, f"{source}_valid_count", float(valid_count))
    if valid_count == 0:
        return
    source_gap = negative_norm - positive_norm
    source_rank = positive_norm < negative_norm
    _add(
        accumulator,
        f"{source}_energy_sum",
        float(negative_norm[valid_mask].detach().sum().item()),
    )
    _add(
        accumulator,
        f"{source}_gap_sum",
        float(source_gap[valid_mask].detach().sum().item()),
    )
    _add(
        accumulator,
        f"{source}_rank_sum",
        float(source_rank[valid_mask].float().sum().item()),
    )
    _add(
        accumulator,
        f"{source}_edge_count_sum",
        float(negative_edge_counts[valid_mask].sum().item()),
    )
    _add(
        accumulator,
        f"{source}_edge_count_delta_sum",
        float(
            (
                negative_edge_counts[valid_mask]
                - true_edge_counts[valid_mask]
            ).sum().item()
        ),
    )


def _accumulate_severity_counts(
    accumulator: dict[str, float],
    artificial_negatives: dict[str, dict[str, Any]],
) -> None:
    for source in ARTIFICIAL_NEGATIVE_SOURCES:
        severities = artificial_negatives[source]["severities"]
        for severity in ARTIFICIAL_NEGATIVE_SEVERITIES:
            _add(
                accumulator,
                f"{source}_{severity}_count",
                float(sum(value == severity for value in severities)),
            )


def _source_metrics_from_accumulator(
    accumulator: dict[str, float],
) -> dict[str, float | int | None]:
    metrics: dict[str, float | int | None] = {}
    for source in NEGATIVE_SOURCES:
        valid_count = int(accumulator.get(f"{source}_valid_count", 0.0))
        metrics[f"{source}_valid_count"] = valid_count
        for output_name, sum_name in (
            ("negative_energy_per_node", "energy_sum"),
            ("gap_per_node", "gap_sum"),
            ("rank_accuracy", "rank_sum"),
            ("edge_count", "edge_count_sum"),
            ("edge_count_delta", "edge_count_delta_sum"),
        ):
            metrics[f"{source}_{output_name}"] = (
                accumulator.get(f"{source}_{sum_name}", 0.0) / valid_count
                if valid_count > 0
                else None
            )
    return metrics


def _finalize_validation(
    accumulator: dict[str, float],
) -> dict[str, float | int | None]:
    sample_count = int(accumulator.get("sample_count", 0.0))
    if sample_count <= 0:
        raise ValueError("cannot finalize empty validation metrics")
    source_metrics = _source_metrics_from_accumulator(accumulator)
    source_ranks = [
        float(source_metrics[f"{source}_rank_accuracy"])
        for source in NEGATIVE_SOURCES
        if source_metrics[f"{source}_rank_accuracy"] is not None
    ]
    source_gaps = [
        float(source_metrics[f"{source}_gap_per_node"])
        for source in NEGATIVE_SOURCES
        if source_metrics[f"{source}_gap_per_node"] is not None
    ]
    source_energies = [
        float(source_metrics[f"{source}_negative_energy_per_node"])
        for source in NEGATIVE_SOURCES
        if source_metrics[f"{source}_negative_energy_per_node"] is not None
    ]
    if not source_ranks or not source_gaps or not source_energies:
        raise RuntimeError("validation group has no valid negative source")
    sparse_rank = source_metrics["sparse_rank_accuracy"]
    dense_rank = source_metrics["dense_rank_accuracy"]
    density_bidirectional_rank = (
        min(float(sparse_rank), float(dense_rank))
        if sparse_rank is not None and dense_rank is not None
        else None
    )
    metrics: dict[str, float | int | None] = {
        "sample_count": sample_count,
        "positive_energy_per_node": accumulator["positive_energy_sum"]
        / sample_count,
        "negative_energy_per_node": float(np.mean(source_energies)),
        "gap_per_node": float(np.mean(source_gaps)),
        "rank_accuracy": float(np.mean(source_ranks)),
        "combined_rank_accuracy": float(np.mean(source_ranks)),
        "worst_negative_rank_accuracy": min(source_ranks),
        "density_bidirectional_rank": density_bidirectional_rank,
        "mean_gap_per_node": float(np.mean(source_gaps)),
        "true_edge_count": accumulator["true_edge_count_sum"] / sample_count,
        "true_density": accumulator["true_density_sum"] / sample_count,
        **source_metrics,
    }
    for name in SEVERITY_COUNT_FIELDS:
        metrics[name] = int(accumulator.get(name, 0.0))
    for name in (
        "sparse_invalid_count",
        "dense_invalid_count",
        "balanced_invalid_count",
        "supervised_exact_match_count",
        "global_exact_match_count",
    ):
        metrics[name] = int(accumulator.get(name, 0.0))
    return metrics


def train_one_epoch(
    model: RESCENEGraphEBM,
    supervised_model: RESCENESupervisedStructuralModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    buffer: dict[int, torch.Tensor],
    generator: torch.Generator,
) -> dict[str, float | int | None]:
    model.train()
    supervised_model.eval()
    accumulator: dict[str, float] = {}
    progress = tqdm(
        loader, desc="Training", ncols=120, dynamic_ncols=False, ascii=True, leave=False
    )
    for batch in progress:
        x = batch["x"].to(device)
        positive_adjacency = batch["adjacency"].to(device)
        _require_binary_adjacency(positive_adjacency, "positive adjacency")
        batch_size = int(x.shape[0])
        num_nodes = int(batch["num_nodes"])
        upper = torch.triu_indices(num_nodes, num_nodes, offset=1, device=device)
        possible_edge_count = int(upper.shape[1])
        true_edge_counts = _edge_counts(positive_adjacency)
        artificial_negatives = make_artificial_negative_batch(
            positive_adjacency, generator
        )
        sample_indices = [int(value) for value in batch["sample_index"].tolist()]
        negative_logits, diagnostics, restart_fraction = persistent_langevin_batch(
            model, x, sample_indices, buffer, generator
        )
        global_negative_adjacency = model.logits_to_straight_through_adjacency(
            negative_logits.detach(), ADJACENCY_TEMPERATURE
        ).detach()
        _require_binary_adjacency(
            global_negative_adjacency, "global negative adjacency"
        )
        with torch.no_grad():
            supervised_logits = supervised_model(x)
            supervised_negative_adjacency = (
                model.logits_to_straight_through_adjacency(
                    supervised_logits, ADJACENCY_TEMPERATURE
                )
            ).detach()
        _require_binary_adjacency(
            supervised_negative_adjacency, "supervised negative adjacency"
        )
        supervised_exact_match = (
            supervised_negative_adjacency == positive_adjacency
        ).reshape(batch_size, -1).all(dim=1)
        global_exact_match = (
            global_negative_adjacency == positive_adjacency
        ).reshape(batch_size, -1).all(dim=1)
        adjacency_by_source = {
            "sparse": artificial_negatives["sparse"]["adjacency"],
            "dense": artificial_negatives["dense"]["adjacency"],
            "balanced": artificial_negatives["balanced"]["adjacency"],
            "supervised": supervised_negative_adjacency,
            "global": global_negative_adjacency,
        }
        valid_by_source = {
            "sparse": artificial_negatives["sparse"]["valid_mask"],
            "dense": artificial_negatives["dense"]["valid_mask"],
            "balanced": artificial_negatives["balanced"]["valid_mask"],
            "supervised": ~supervised_exact_match,
            "global": ~global_exact_match,
        }
        model.train()
        optimizer.zero_grad(set_to_none=True)
        positive_energy = model(x, positive_adjacency)
        energy_by_source = {
            source: model(x, adjacency_by_source[source])
            for source in NEGATIVE_SOURCES
        }
        positive_norm = positive_energy / num_nodes
        norm_by_source = {
            source: energy_by_source[source] / num_nodes
            for source in NEGATIVE_SOURCES
        }
        edge_counts_by_source = {
            source: _edge_counts(adjacency_by_source[source])
            for source in NEGATIVE_SOURCES
        }
        valid_stack = torch.stack(
            [valid_by_source[source] for source in NEGATIVE_SOURCES], dim=1
        )
        negative_stack = torch.stack(
            [norm_by_source[source] for source in NEGATIVE_SOURCES], dim=1
        )
        negative_count = valid_stack.sum(dim=1)
        if bool((negative_count == 0).any().item()):
            raise RuntimeError("sample has no valid negative source")
        valid_float = valid_stack.to(negative_stack.dtype)
        effective_negative_norm = (
            (negative_stack * valid_float).sum(dim=1) / negative_count
        )
        contrastive_loss = (positive_norm - effective_negative_norm).mean()
        mean_valid_negative_square = (
            (negative_stack.square() * valid_float).sum(dim=1) / negative_count
        )
        regularization_per_sample = (
            positive_norm.square() + mean_valid_negative_square
        )
        energy_regularization = regularization_per_sample.mean()
        loss = contrastive_loss + ENERGY_REG_WEIGHT * energy_regularization
        _require_finite(loss.reshape(1), "training loss")
        loss.backward()
        optimizer.step()
        rank_stack = torch.stack(
            [
                (positive_norm < norm_by_source[source]).float()
                for source in NEGATIVE_SOURCES
            ],
            dim=1,
        )
        effective_rank = (rank_stack * valid_float).sum(dim=1) / negative_count
        _add(accumulator, "sample_count", float(batch_size))
        for name, value in (
            ("loss_sum", loss.detach()),
            ("contrastive_loss_sum", contrastive_loss.detach()),
            ("energy_regularization_sum", energy_regularization.detach()),
            ("positive_energy_sum", positive_norm.detach().mean()),
            ("negative_energy_sum", effective_negative_norm.detach().mean()),
            (
                "gap_sum",
                (effective_negative_norm - positive_norm).detach().mean(),
            ),
            ("rank_sum", effective_rank.detach().mean()),
            ("negative_density_sum", diagnostics["negative_density"].mean()),
            ("langevin_change_sum", diagnostics["langevin_change"].mean()),
            (
                "langevin_initial_energy_sum",
                (diagnostics["initial_energy"] / num_nodes).mean(),
            ),
            (
                "langevin_final_energy_sum",
                (diagnostics["final_energy"] / num_nodes).mean(),
            ),
            (
                "langevin_energy_drop_sum",
                (
                    (diagnostics["initial_energy"] - diagnostics["final_energy"])
                    / num_nodes
                ).mean(),
            ),
            (
                "langevin_gradient_abs_sum",
                diagnostics["gradient_abs_mean"].mean(),
            ),
            (
                "langevin_update_abs_sum",
                diagnostics["update_abs_mean"].mean(),
            ),
        ):
            _add(accumulator, name, float(value.item()) * batch_size)
        _add(
            accumulator,
            "persistent_restart_sum",
            restart_fraction * batch_size,
        )
        _add(accumulator, "true_edge_count_sum", float(true_edge_counts.sum().item()))
        _add(
            accumulator,
            "true_density_sum",
            float((true_edge_counts / possible_edge_count).sum().item()),
        )
        for source in NEGATIVE_SOURCES:
            _accumulate_source_diagnostics(
                accumulator,
                source,
                positive_norm,
                norm_by_source[source],
                valid_by_source[source],
                true_edge_counts,
                edge_counts_by_source[source],
            )
        _accumulate_severity_counts(accumulator, artificial_negatives)
        for source in ARTIFICIAL_NEGATIVE_SOURCES:
            _add(
                accumulator,
                f"{source}_invalid_count",
                float((~valid_by_source[source]).sum().item()),
            )
        _add(
            accumulator,
            "supervised_exact_match_count",
            float(supervised_exact_match.sum().item()),
        )
        _add(
            accumulator,
            "global_exact_match_count",
            float(global_exact_match.sum().item()),
        )
        progress.set_postfix(
            loss=f"{loss.detach().item():.4f}",
            gap=f"{(effective_negative_norm - positive_norm).detach().mean().item():.4f}",
            rank=f"{effective_rank.detach().mean().item():.3f}",
        )
    sample_count = int(accumulator.get("sample_count", 0.0))
    if sample_count == 0:
        raise RuntimeError("training epoch contains no samples")
    finalized: dict[str, float | int | None] = {
        "loss": accumulator["loss_sum"] / sample_count,
        "contrastive_loss": accumulator["contrastive_loss_sum"] / sample_count,
        "energy_regularization": accumulator["energy_regularization_sum"]
        / sample_count,
        "cd_loss": accumulator["contrastive_loss_sum"] / sample_count,
        "energy_reg": accumulator["energy_regularization_sum"] / sample_count,
        "total_loss": accumulator["loss_sum"] / sample_count,
        "positive_energy_per_node": accumulator["positive_energy_sum"]
        / sample_count,
        "negative_energy_per_node": accumulator["negative_energy_sum"]
        / sample_count,
        "gap_per_node": accumulator["gap_sum"] / sample_count,
        "rank_accuracy": accumulator["rank_sum"] / sample_count,
        "true_edge_count": accumulator["true_edge_count_sum"] / sample_count,
        "true_density": accumulator["true_density_sum"] / sample_count,
        "negative_density": accumulator["negative_density_sum"] / sample_count,
        "langevin_change": accumulator["langevin_change_sum"] / sample_count,
        "langevin_initial_energy_per_node": accumulator[
            "langevin_initial_energy_sum"
        ]
        / sample_count,
        "langevin_final_energy_per_node": accumulator[
            "langevin_final_energy_sum"
        ]
        / sample_count,
        "langevin_energy_drop_per_node": accumulator[
            "langevin_energy_drop_sum"
        ]
        / sample_count,
        "langevin_gradient_abs_mean": accumulator["langevin_gradient_abs_sum"]
        / sample_count,
        "langevin_update_abs_mean": accumulator["langevin_update_abs_sum"]
        / sample_count,
        "persistent_restart_fraction": accumulator["persistent_restart_sum"]
        / sample_count,
        **_source_metrics_from_accumulator(accumulator),
    }
    for name in SEVERITY_COUNT_FIELDS:
        finalized[name] = int(accumulator.get(name, 0.0))
    for name in (
        "sparse_invalid_count",
        "dense_invalid_count",
        "balanced_invalid_count",
        "supervised_exact_match_count",
        "global_exact_match_count",
    ):
        finalized[name] = int(accumulator.get(name, 0.0))
    return finalized


def validate(
    model: RESCENEGraphEBM,
    supervised_model: RESCENESupervisedStructuralModel,
    loader: DataLoader,
    device: torch.device,
) -> tuple[
    dict[str, float | int | None],
    dict[str, dict[str, float | int | None]],
    dict[str, dict[str, float | int | None]],
    dict[str, dict[str, float | int | None]],
]:
    model.eval()
    supervised_model.eval()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(VALIDATION_SEED)
    overall: dict[str, float] = {}
    by_num_nodes: dict[str, dict[str, float]] = {}
    by_dynamics: dict[str, dict[str, float]] = {}
    by_size_range: dict[str, dict[str, float]] = {}
    progress = tqdm(
        loader, desc="Validation", ncols=120, dynamic_ncols=False, ascii=True, leave=False
    )
    for batch in progress:
        x = batch["x"].to(device)
        positive_adjacency = batch["adjacency"].to(device)
        _require_binary_adjacency(positive_adjacency, "validation positive adjacency")
        batch_size = int(x.shape[0])
        num_nodes = int(batch["num_nodes"])
        possible_edge_count = num_nodes * (num_nodes - 1) // 2
        true_edge_counts = _edge_counts(positive_adjacency)
        artificial_negatives = make_artificial_negative_batch(
            positive_adjacency, generator
        )
        initial = make_random_negative_logits(batch_size, num_nodes, generator).to(device)
        negative_logits, _ = langevin_sample(
            model, x, initial, LANGEVIN_VALIDATION_STEPS, generator
        )
        with torch.no_grad():
            positive_energy = model(x, positive_adjacency)
            global_negative_adjacency = (
                model.logits_to_straight_through_adjacency(
                    negative_logits, ADJACENCY_TEMPERATURE
                )
            ).detach()
            _require_binary_adjacency(
                global_negative_adjacency, "validation global negative adjacency"
            )
            supervised_logits = supervised_model(x)
            supervised_negative_adjacency = (
                model.logits_to_straight_through_adjacency(
                    supervised_logits, ADJACENCY_TEMPERATURE
                )
            ).detach()
            _require_binary_adjacency(
                supervised_negative_adjacency,
                "validation supervised negative adjacency",
            )
            adjacency_by_source = {
                "sparse": artificial_negatives["sparse"]["adjacency"],
                "dense": artificial_negatives["dense"]["adjacency"],
                "balanced": artificial_negatives["balanced"]["adjacency"],
                "supervised": supervised_negative_adjacency,
                "global": global_negative_adjacency,
            }
            energy_by_source = {
                source: model(x, adjacency_by_source[source])
                for source in NEGATIVE_SOURCES
            }
        supervised_exact_match = (
            supervised_negative_adjacency == positive_adjacency
        ).reshape(batch_size, -1).all(dim=1)
        global_exact_match = (
            global_negative_adjacency == positive_adjacency
        ).reshape(batch_size, -1).all(dim=1)
        valid_by_source = {
            "sparse": artificial_negatives["sparse"]["valid_mask"],
            "dense": artificial_negatives["dense"]["valid_mask"],
            "balanced": artificial_negatives["balanced"]["valid_mask"],
            "supervised": ~supervised_exact_match,
            "global": ~global_exact_match,
        }
        positive_norm = positive_energy / num_nodes
        norm_by_source = {
            source: energy_by_source[source] / num_nodes
            for source in NEGATIVE_SOURCES
        }
        edge_counts_by_source = {
            source: _edge_counts(adjacency_by_source[source])
            for source in NEGATIVE_SOURCES
        }
        for index in range(batch_size):
            node_key = str(num_nodes)
            dynamics_key = batch["dynamics"][index]
            size_key = "in_range" if num_nodes <= 50 else "extrapolation"
            for accumulator in (
                overall,
                by_num_nodes.setdefault(node_key, {}),
                by_dynamics.setdefault(dynamics_key, {}),
                by_size_range.setdefault(size_key, {}),
            ):
                _add(accumulator, "sample_count", 1.0)
                _add(
                    accumulator,
                    "positive_energy_sum",
                    float(positive_norm[index].item()),
                )
                _add(
                    accumulator,
                    "true_edge_count_sum",
                    float(true_edge_counts[index].item()),
                )
                _add(
                    accumulator,
                    "true_density_sum",
                    float(true_edge_counts[index].item() / possible_edge_count),
                )
                for source in NEGATIVE_SOURCES:
                    valid = bool(valid_by_source[source][index].item())
                    if valid:
                        negative_value = float(norm_by_source[source][index].item())
                        positive_value = float(positive_norm[index].item())
                        negative_edge_count = float(
                            edge_counts_by_source[source][index].item()
                        )
                        _add(accumulator, f"{source}_valid_count", 1.0)
                        _add(accumulator, f"{source}_energy_sum", negative_value)
                        _add(
                            accumulator,
                            f"{source}_gap_sum",
                            negative_value - positive_value,
                        )
                        _add(
                            accumulator,
                            f"{source}_rank_sum",
                            float(positive_value < negative_value),
                        )
                        _add(
                            accumulator,
                            f"{source}_edge_count_sum",
                            negative_edge_count,
                        )
                        _add(
                            accumulator,
                            f"{source}_edge_count_delta_sum",
                            negative_edge_count - float(true_edge_counts[index].item()),
                        )
                    elif source in ARTIFICIAL_NEGATIVE_SOURCES:
                        _add(accumulator, f"{source}_invalid_count", 1.0)
                    else:
                        _add(accumulator, f"{source}_exact_match_count", 1.0)
                for source in ARTIFICIAL_NEGATIVE_SOURCES:
                    severity = artificial_negatives[source]["severities"][index]
                    if severity is not None:
                        _add(accumulator, f"{source}_{severity}_count", 1.0)
    overall_metrics = _finalize_validation(overall)
    return (
        overall_metrics,
        {key: _finalize_validation(value) for key, value in by_num_nodes.items()},
        {key: _finalize_validation(value) for key, value in by_dynamics.items()},
        {key: _finalize_validation(value) for key, value in by_size_range.items()},
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def _write_history(
    path: Path,
    history: list[dict[str, float | int | None]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(history)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the RESCENE v4 graph EBM.")
    parser.add_argument(
        "--train-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation" / "data" / "v2_expanded_5k",
    )
    parser.add_argument(
        "--validation-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation" / "data" / "v2",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "v4_graph_ebm"
    )
    parser.add_argument(
        "--supervised-checkpoint",
        type=Path,
        default=(
            PROJECT_ROOT / "runs" / "v3_supervised_structural" / "best.pt"
        ),
    )
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    _set_seed(SEED)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {args.device!r} was requested, but CUDA is unavailable"
        )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    supervised_checkpoint_path = args.supervised_checkpoint.resolve()
    if not supervised_checkpoint_path.is_file():
        raise FileNotFoundError(
            f"supervised checkpoint not found: {supervised_checkpoint_path}"
        )
    supervised_checkpoint = torch.load(
        supervised_checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    supervised_model = RESCENESupervisedStructuralModel(
        **supervised_checkpoint["model_config"]
    ).to(device)
    supervised_model.load_state_dict(
        supervised_checkpoint["model_state_dict"], strict=True
    )
    supervised_model.eval()
    for parameter in supervised_model.parameters():
        parameter.requires_grad_(False)
    train_dataset = V4GraphEBMDataset("train", args.train_root)
    validation_dataset = V4GraphEBMDataset("validation", args.validation_root)
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=SameNodeCountBatchSampler(train_dataset, BATCH_SIZE, True),
        num_workers=NUM_WORKERS,
        collate_fn=_collate_same_node_count,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_sampler=SameNodeCountBatchSampler(validation_dataset, BATCH_SIZE, False),
        num_workers=NUM_WORKERS,
        collate_fn=_collate_same_node_count,
        pin_memory=device.type == "cuda",
    )
    model = RESCENEGraphEBM(**MODEL_CONFIG).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    langevin_config = {
        "initial_steps": LANGEVIN_INITIAL_STEPS,
        "persistent_steps": LANGEVIN_PERSISTENT_STEPS,
        "validation_steps": LANGEVIN_VALIDATION_STEPS,
        "step_size": LANGEVIN_STEP_SIZE,
        "temperature": LANGEVIN_TEMPERATURE,
        "adjacency_temperature": ADJACENCY_TEMPERATURE,
        "initial_logit_magnitude": INITIAL_LOGIT_MAGNITUDE,
        "initial_logit_jitter": INITIAL_LOGIT_JITTER,
        "persistent_restart_probability": PERSISTENT_RESTART_PROBABILITY,
        "adjacency_forward_mode": "straight_through_binary",
    }
    training_config = {
        "train_root": str(args.train_root.resolve()),
        "train_manifest": str(
            args.train_root.resolve() / "manifests" / "iid_all_families.json"
        ),
        "validation_root": str(args.validation_root.resolve()),
        "validation_manifest": str(
            args.validation_root.resolve()
            / "manifests"
            / "iid_all_families.json"
        ),
        "output_dir": str(output_dir),
        "train_split": "train",
        "validation_split": "validation",
        "train_sample_count": len(train_dataset),
        "validation_sample_count": len(validation_dataset),
        "train_node_counts": train_dataset.node_counts,
        "validation_node_counts": validation_dataset.node_counts,
        "supervised_checkpoint": str(supervised_checkpoint_path),
        "supervised_checkpoint_epoch": int(supervised_checkpoint["epoch"]),
        "adjacency_forward_mode": "straight_through_binary",
        "negative_sources": [
            "sparse_from_true",
            "dense_from_true",
            "balanced_from_true",
            "supervised_hard",
            "global_persistent_langevin",
        ],
        "artificial_negative_severity": ["near", "medium", "far"],
        "artificial_negative_edit_count_sampling": {
            "severity_sampling": "uniform over near, medium, far",
            "near": "uniform integer from 1 to min(3, K_max)",
            "medium": "uniform integer from max(1, ceil(0.10*K_max)) to min(K_max, max(lower, ceil(0.30*K_max)))",
            "far": "uniform integer from max(1, ceil(0.40*K_max)) to K_max",
            "sparse_K_max": "true_edge_count",
            "dense_K_max_nonempty": "min(non_edge_count, max(1, 2*true_edge_count))",
            "dense_K_max_empty": "min(non_edge_count, max(1, ceil(0.10*possible_edge_count)))",
            "balanced_K_max": "min(true_edge_count, non_edge_count)",
            "edge_selection": "uniform without replacement",
        },
        "model_config": MODEL_CONFIG,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "seed": SEED,
        "validation_seed": VALIDATION_SEED,
        "energy_reg_weight": ENERGY_REG_WEIGHT,
        "langevin": langevin_config,
        "device": str(device),
    }
    _write_json(output_dir / "config.json", training_config)
    wandb.init(project="RESCENE", job_type="training", config=training_config)
    wandb.run.name = f"train_v4_{args.train_root.resolve().name}_seed{SEED}"
    wandb.define_metric("epoch")
    wandb.define_metric("train/*", step_metric="epoch")
    wandb.define_metric("validation/*", step_metric="epoch")
    wandb.define_metric("validation_by_num_nodes/*", step_metric="epoch")
    wandb.define_metric("validation_by_dynamics/*", step_metric="epoch")
    wandb.define_metric("validation_by_size_range/*", step_metric="epoch")

    history: list[dict[str, float | int | None]] = []
    best_combined_accuracy = -math.inf
    best_worst_accuracy = -math.inf
    best_density_bidirectional_rank = -math.inf
    best_gap = -math.inf
    persistent_buffer: dict[int, torch.Tensor] = {}
    train_generator = torch.Generator(device="cpu")
    train_generator.manual_seed(SEED + 20_000)
    for epoch in range(1, EPOCHS + 1):
        train_metrics = train_one_epoch(
            model,
            supervised_model,
            train_loader,
            optimizer,
            device,
            persistent_buffer,
            train_generator,
        )
        (
            validation_metrics,
            validation_by_n,
            validation_by_dynamics,
            validation_by_size_range,
        ) = validate(model, supervised_model, validation_loader, device)
        row: dict[str, float | int | None] = {
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{
                f"validation_{key}": value
                for key, value in validation_metrics.items()
                if f"validation_{key}" in HISTORY_FIELDS
            },
        }
        history.append(row)
        _write_history(output_dir / "history.csv", history)
        payload: dict[str, float | int] = {"epoch": epoch}
        for field in HISTORY_FIELDS[1:]:
            prefix, name = field.split("_", maxsplit=1)
            if row[field] is not None:
                payload[f"{prefix}/{name}"] = float(row[field])
        for num_nodes, metrics in validation_by_n.items():
            for name, value in metrics.items():
                if value is not None:
                    payload[
                        f"validation_by_num_nodes/N{num_nodes}/{name}"
                    ] = float(value)
        for dynamics, metrics in validation_by_dynamics.items():
            for name, value in metrics.items():
                if value is not None:
                    payload[f"validation_by_dynamics/{dynamics}/{name}"] = float(value)
        for size_range, metrics in validation_by_size_range.items():
            for name, value in metrics.items():
                if value is not None:
                    payload[
                        f"validation_by_size_range/{size_range}/{name}"
                    ] = float(value)
        wandb.log(payload)

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": MODEL_CONFIG,
            "supervised_checkpoint": str(supervised_checkpoint_path),
            "adjacency_forward_mode": "straight_through_binary",
            "negative_sources": [
                "sparse_from_true",
                "dense_from_true",
                "balanced_from_true",
                "supervised_hard",
                "global_persistent_langevin",
            ],
            "artificial_negative_severity": ["near", "medium", "far"],
            "artificial_negative_edit_count_sampling": training_config[
                "artificial_negative_edit_count_sampling"
            ],
            "training_config": training_config,
            "validation_metrics": validation_metrics,
            "validation_by_num_nodes": validation_by_n,
            "validation_by_dynamics": validation_by_dynamics,
            "validation_by_size_range": validation_by_size_range,
            "langevin_config": langevin_config,
        }
        torch.save(checkpoint, output_dir / "last.pt")
        combined_accuracy = float(
            validation_metrics["combined_rank_accuracy"]
        )
        worst_accuracy = float(
            validation_metrics["worst_negative_rank_accuracy"]
        )
        density_bidirectional_rank_value = validation_metrics[
            "density_bidirectional_rank"
        ]
        if density_bidirectional_rank_value is None:
            raise RuntimeError(
                "validation cannot select a checkpoint without both sparse and dense ranks"
            )
        density_bidirectional_rank = float(density_bidirectional_rank_value)
        gap = float(validation_metrics["mean_gap_per_node"])
        selection_key = (
            combined_accuracy,
            worst_accuracy,
            density_bidirectional_rank,
            gap,
        )
        best_key = (
            best_combined_accuracy,
            best_worst_accuracy,
            best_density_bidirectional_rank,
            best_gap,
        )
        is_best = selection_key > best_key
        if is_best:
            best_combined_accuracy = combined_accuracy
            best_worst_accuracy = worst_accuracy
            best_density_bidirectional_rank = density_bidirectional_rank
            best_gap = gap
            torch.save(checkpoint, output_dir / "best.pt")
            wandb.run.summary["best_epoch"] = epoch
            wandb.run.summary[
                "best_validation_combined_rank_accuracy"
            ] = best_combined_accuracy
            wandb.run.summary[
                "best_validation_worst_negative_rank_accuracy"
            ] = best_worst_accuracy
            wandb.run.summary[
                "best_validation_density_bidirectional_rank"
            ] = best_density_bidirectional_rank
            wandb.run.summary[
                "best_validation_mean_gap_per_node"
            ] = best_gap
        print(
            f"Epoch {epoch:03d}/{EPOCHS:03d} | loss={train_metrics['loss']:.6f} | "
            f"val gap={gap:.6f} | val combined rank={combined_accuracy:.6f}"
        )
    wandb.save(str(output_dir / "config.json"))
    wandb.save(str(output_dir / "history.csv"))
    wandb.save(str(output_dir / "best.pt"))
    wandb.save(str(output_dir / "last.pt"))
    wandb.finish()


if __name__ == "__main__":
    main()
