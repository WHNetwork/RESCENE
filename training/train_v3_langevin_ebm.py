"""Train the RESCENE v3 energy model with continuous Langevin negatives."""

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

from modeling.v3_langevin_ebm import RESCENELangevinEBM  # noqa: E402


DYNAMICS_FIELDS = ("threshold", "voter", "sis", "ising")
MAX_NUM_NODES = 50

EPOCHS = 50
BATCH_SIZE = 4
NUM_WORKERS = 0
LEARNING_RATE = 1.0e-3
WEIGHT_DECAY = 1.0e-4
SEED = 42
VALIDATION_SEED = SEED + 10_000

ADJACENCY_TEMPERATURE = 1.0
TRUE_LOGIT_MAGNITUDE = 4.0

LANGEVIN_INITIAL_STEPS = 20
LANGEVIN_PERSISTENT_STEPS = 8
LANGEVIN_STEP_SIZE = 0.05
LANGEVIN_TEMPERATURE = 0.01
PERSISTENT_RESTART_PROBABILITY = 0.05

SWAP_FRACTION = 0.10
INITIAL_LOGIT_JITTER = 0.05
ENERGY_REG_WEIGHT = 1.0e-4
RANKING_MARGIN = 1.0

MODEL_CONFIG = {
    "input_dim": 1,
    "d_model": 64,
    "n_heads": 4,
    "tcn_layers": 2,
    "temporal_layers": 1,
    "object_layers": 1,
    "dropout": 0.1,
}

HISTORY_FIELDS = [
    "epoch",
    "train_loss",
    "train_contrastive_loss",
    "train_energy_reg",
    "train_positive_energy_per_node",
    "train_negative_energy_per_node",
    "train_energy_gap_per_node",
    "train_pairwise_accuracy",
    "train_initial_swapped_positive_energy_per_node",
    "train_initial_swapped_negative_energy_per_node",
    "train_initial_swapped_energy_gap_per_node",
    "train_initial_swapped_pairwise_accuracy",
    "train_langevin_initial_energy_per_node",
    "train_langevin_final_energy_per_node",
    "train_langevin_energy_drop_per_node",
    "train_langevin_mean_abs_grad",
    "train_langevin_mean_abs_update",
    "train_langevin_initial_soft_density",
    "train_langevin_final_soft_density",
    "train_langevin_soft_density_change",
    "train_persistent_reinitialized_fraction",
    "validation_positive_energy_per_node",
    "validation_negative_energy_per_node",
    "validation_energy_gap_per_node",
    "validation_pairwise_accuracy",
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

    # Stored states are [R, T, N]; the model consumes [R, N, T, C].
    return np.transpose(selected, (0, 2, 1))[..., None].astype(
        np.float32,
        copy=False,
    )


class V3LangevinTrainingDataset(Dataset):
    """Manifest-backed trajectories; dynamics metadata only selects stored states."""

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
            (relative_path, num_nodes, dynamics_field)
            for relative_path, num_nodes in graph_records
            for dynamics_field in DYNAMICS_FIELDS
        ]
        if not self.samples:
            raise ValueError(
                f"split {split!r} contains no samples with N <= {MAX_NUM_NODES}"
            )
        self.node_counts = sorted({num_nodes for _, num_nodes, _ in self.samples})

    def __len__(self) -> int:
        return len(self.samples)

    def sample_num_nodes(self, sample_index: int) -> int:
        return int(self.samples[sample_index][1])

    def __getitem__(self, sample_index: int) -> dict[str, torch.Tensor]:
        relative_path, expected_num_nodes, dynamics_field = self.samples[sample_index]
        graph_path = self.v2_root / relative_path
        with np.load(graph_path, allow_pickle=False) as data:
            num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
            adjacency = np.asarray(data["adjacency"])
            trajectories = _extract_support_rollouts(
                data,
                dynamics_field,
                num_nodes,
            )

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
            "x": torch.from_numpy(trajectories),
            "adjacency": torch.from_numpy(adjacency.astype(np.float32)),
        }


class SameNodeCountBatchSampler(Sampler[list[int]]):
    """Yield batches whose samples have one shared, unpadded node count."""

    def __init__(
        self,
        dataset: V3LangevinTrainingDataset,
        batch_size: int,
        shuffle: bool,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.buckets: dict[int, list[int]] = {}
        for sample_index in range(len(dataset)):
            num_nodes = dataset.sample_num_nodes(sample_index)
            self.buckets.setdefault(num_nodes, []).append(sample_index)

    def __iter__(self) -> Iterator[list[int]]:
        batches: list[list[int]] = []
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


def _collate_same_node_count(
    samples: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    if not samples:
        raise ValueError("cannot collate an empty batch")
    node_counts = {int(sample["adjacency"].shape[0]) for sample in samples}
    if len(node_counts) != 1:
        raise ValueError("a batch must contain exactly one node count")
    return {
        "sample_index": torch.tensor(
            [sample["sample_index"] for sample in samples],
            dtype=torch.long,
        ),
        "x": torch.stack([sample["x"] for sample in samples], dim=0),
        "adjacency": torch.stack(
            [sample["adjacency"] for sample in samples],
            dim=0,
        ),
    }


def symmetrize_zero_diagonal(values: torch.Tensor) -> torch.Tensor:
    """Return a symmetric [B, N, N] tensor with an exactly zero diagonal."""
    if values.ndim != 3 or values.shape[-2] != values.shape[-1]:
        raise ValueError("values must have shape [batch, nodes, nodes]")
    symmetric = 0.5 * (values + values.transpose(-1, -2))
    diagonal = torch.eye(
        values.shape[-1],
        dtype=torch.bool,
        device=values.device,
    )
    return symmetric.masked_fill(diagonal, 0.0)


def adjacency_to_logits(
    adjacency: torch.Tensor,
    logit_magnitude: float = TRUE_LOGIT_MAGNITUDE,
) -> torch.Tensor:
    """Convert binary undirected adjacency to symmetric finite +/-L logits."""
    if adjacency.ndim != 3 or adjacency.shape[-2] != adjacency.shape[-1]:
        raise ValueError("adjacency must have shape [batch, nodes, nodes]")
    if logit_magnitude <= 0:
        raise ValueError("logit_magnitude must be positive")
    if not bool(((adjacency == 0) | (adjacency == 1)).all().item()):
        raise ValueError("adjacency must be binary")
    if not torch.equal(adjacency, adjacency.transpose(-1, -2)):
        raise ValueError("adjacency must be symmetric")
    if bool((torch.diagonal(adjacency, dim1=-2, dim2=-1) != 0).any().item()):
        raise ValueError("adjacency diagonal must be zero")

    logits = (2.0 * adjacency.to(dtype=torch.float32) - 1.0) * logit_magnitude
    return symmetrize_zero_diagonal(logits)


def make_same_density_negative(
    adjacency: torch.Tensor,
    swap_fraction: float = SWAP_FRACTION,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Swap true edges with non-edges while preserving each graph's edge count."""
    if adjacency.ndim != 3 or adjacency.shape[-2] != adjacency.shape[-1]:
        raise ValueError("adjacency must have shape [batch, nodes, nodes]")
    if swap_fraction <= 0:
        raise ValueError("swap_fraction must be positive")

    num_nodes = int(adjacency.shape[-1])
    upper_indices = torch.triu_indices(
        num_nodes,
        num_nodes,
        offset=1,
        device=adjacency.device,
    )
    upper_values = adjacency[:, upper_indices[0], upper_indices[1]]
    negative = adjacency.clone()

    for batch_index in range(int(adjacency.shape[0])):
        existing_edges = torch.nonzero(
            upper_values[batch_index] == 1,
            as_tuple=False,
        ).flatten()
        non_edges = torch.nonzero(
            upper_values[batch_index] == 0,
            as_tuple=False,
        ).flatten()
        true_edge_count = int(existing_edges.numel())
        if true_edge_count == 0 or non_edges.numel() == 0:
            raise ValueError(
                "batch sample "
                f"{batch_index} has no legal same-density negative "
                "because its graph is empty or complete"
            )

        num_swaps = max(1, round(swap_fraction * true_edge_count))
        num_swaps = min(num_swaps, true_edge_count, int(non_edges.numel()))
        removed_edge_ids = existing_edges[
            torch.randperm(
                true_edge_count,
                generator=generator,
                device=adjacency.device,
            )[:num_swaps]
        ]
        added_edge_ids = non_edges[
            torch.randperm(
                int(non_edges.numel()),
                generator=generator,
                device=adjacency.device,
            )[:num_swaps]
        ]

        removed_sources = upper_indices[0, removed_edge_ids]
        removed_targets = upper_indices[1, removed_edge_ids]
        added_sources = upper_indices[0, added_edge_ids]
        added_targets = upper_indices[1, added_edge_ids]
        negative[batch_index, removed_sources, removed_targets] = 0
        negative[batch_index, removed_targets, removed_sources] = 0
        negative[batch_index, added_sources, added_targets] = 1
        negative[batch_index, added_targets, added_sources] = 1

    return negative


def _add_symmetric_logit_jitter(
    edge_logits: torch.Tensor,
    magnitude: float,
    generator: torch.Generator,
) -> torch.Tensor:
    if magnitude == 0:
        return edge_logits
    noise_upper = torch.triu(
        torch.randn(
            edge_logits.shape,
            dtype=edge_logits.dtype,
            device="cpu",
            generator=generator,
        ).to(edge_logits.device),
        diagonal=1,
    )
    noise = noise_upper + noise_upper.transpose(-1, -2)
    return symmetrize_zero_diagonal(edge_logits + magnitude * noise)


def _require_finite(values: torch.Tensor, description: str) -> None:
    if not bool(torch.isfinite(values).all().item()):
        raise FloatingPointError(f"{description} contains NaN or Inf")


def mean_soft_density(
    model: RESCENELangevinEBM,
    edge_logits: torch.Tensor,
    adjacency_temperature: float,
) -> torch.Tensor:
    """Return batch-mean soft density over independent undirected edges."""
    return soft_density_per_sample(
        model,
        edge_logits,
        adjacency_temperature,
    ).mean()


def soft_density_per_sample(
    model: RESCENELangevinEBM,
    edge_logits: torch.Tensor,
    adjacency_temperature: float,
) -> torch.Tensor:
    """Return one strict-upper-triangle soft density per graph."""
    soft_adjacency = model.edge_logits_to_soft_adjacency(
        edge_logits,
        adjacency_temperature,
    )
    num_nodes = int(edge_logits.shape[-1])
    upper_indices = torch.triu_indices(
        num_nodes,
        num_nodes,
        offset=1,
        device=edge_logits.device,
    )
    return soft_adjacency[:, upper_indices[0], upper_indices[1]].mean(dim=1)


def langevin_sample(
    model: RESCENELangevinEBM,
    x: torch.Tensor,
    initial_edge_logits: torch.Tensor,
    adjacency_temperature: float,
    num_steps: int,
    step_size: float,
    temperature: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Sample continuous symmetric edge logits from the model energy."""
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if step_size <= 0:
        raise ValueError("step_size must be positive")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    previous_training_mode = model.training
    model.eval()
    z = symmetrize_zero_diagonal(initial_edge_logits.detach().clone())
    _require_finite(z, "initial Langevin logits")
    initial_soft_density = soft_density_per_sample(
        model,
        z,
        adjacency_temperature,
    ).detach()
    _require_finite(initial_soft_density, "initial Langevin soft density")
    initial_energy = model(x, z, adjacency_temperature).detach()
    _require_finite(initial_energy, "initial Langevin energy")

    num_nodes = int(z.shape[-1])
    upper_indices = torch.triu_indices(
        num_nodes,
        num_nodes,
        offset=1,
        device=z.device,
    )
    noise_scale = math.sqrt(2.0 * step_size * temperature)
    absolute_gradient_sum = z.new_zeros(z.shape[0])
    absolute_update_sum = z.new_zeros(z.shape[0])
    independent_variable_count = 0

    for _ in range(num_steps):
        z = z.detach().requires_grad_(True)
        energy = model(x, z, adjacency_temperature)
        _require_finite(energy, "Langevin energy")
        gradient = torch.autograd.grad(
            energy.sum(),
            z,
            create_graph=False,
            retain_graph=False,
        )[0]
        gradient = 2.0 * symmetrize_zero_diagonal(gradient)
        _require_finite(gradient, "Langevin energy gradient")

        noise_upper = torch.triu(torch.randn_like(z), diagonal=1)
        noise = noise_upper + noise_upper.transpose(-1, -2)
        update = -step_size * gradient + noise_scale * noise
        _require_finite(update, "Langevin update")

        independent_gradients = gradient[
            :, upper_indices[0], upper_indices[1]
        ]
        independent_updates = update[:, upper_indices[0], upper_indices[1]]
        absolute_gradient_sum += independent_gradients.detach().abs().sum(dim=1)
        absolute_update_sum += independent_updates.detach().abs().sum(dim=1)
        independent_variable_count += independent_gradients.shape[1]

        z = symmetrize_zero_diagonal(z + update)
        _require_finite(z, "updated Langevin logits")

    negative_logits = z.detach()
    final_soft_density = soft_density_per_sample(
        model,
        negative_logits,
        adjacency_temperature,
    ).detach()
    _require_finite(final_soft_density, "final Langevin soft density")
    final_energy = model(x, negative_logits, adjacency_temperature).detach()
    _require_finite(final_energy, "final Langevin energy")
    model.train(previous_training_mode)

    return negative_logits, {
        "initial_energy": initial_energy,
        "final_energy": final_energy,
        "initial_soft_density": initial_soft_density,
        "final_soft_density": final_soft_density,
        "mean_abs_grad": absolute_gradient_sum / independent_variable_count,
        "mean_abs_update": absolute_update_sum / independent_variable_count,
    }


def make_random_negative_logits(
    batch_size: int,
    num_nodes: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Create random undirected graph logits without observing positive graphs."""
    edge_probabilities = 0.05 + 0.90 * torch.rand(
        batch_size,
        generator=generator,
        device="cpu",
    )
    upper_indices = torch.triu_indices(
        num_nodes,
        num_nodes,
        offset=1,
        device="cpu",
    )
    uniforms = torch.rand(
        batch_size,
        upper_indices.shape[1],
        generator=generator,
        device="cpu",
    )
    upper_edges = (
        uniforms < edge_probabilities.unsqueeze(1)
    ).to(torch.float32)
    random_adjacency = torch.zeros(
        batch_size,
        num_nodes,
        num_nodes,
        dtype=torch.float32,
        device="cpu",
    )
    random_adjacency[:, upper_indices[0], upper_indices[1]] = upper_edges
    random_adjacency[:, upper_indices[1], upper_indices[0]] = upper_edges
    return adjacency_to_logits(random_adjacency, TRUE_LOGIT_MAGNITUDE)


def persistent_langevin_batch(
    model: RESCENELangevinEBM,
    x: torch.Tensor,
    sample_indices: list[int],
    persistent_negative_buffer: dict[int, torch.Tensor],
    restart_generator: torch.Generator,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], float]:
    """Advance fresh/restarted and persistent chains in two batched subsets."""
    long_chain_mask = []
    for sample_index in sample_indices:
        if sample_index not in persistent_negative_buffer:
            long_chain_mask.append(True)
        else:
            restart = bool(
                torch.rand((), generator=restart_generator, device="cpu").item()
                < PERSISTENT_RESTART_PROBABILITY
            )
            long_chain_mask.append(restart)

    long_chain_mask_tensor = torch.tensor(long_chain_mask, device=x.device)
    short_chain_mask_tensor = ~long_chain_mask_tensor
    batch_size = int(x.shape[0])
    num_nodes = int(x.shape[2])
    negative_logits = x.new_empty(batch_size, num_nodes, num_nodes)
    diagnostics = {
        "initial_energy": x.new_empty(batch_size),
        "final_energy": x.new_empty(batch_size),
        "initial_soft_density": x.new_empty(batch_size),
        "final_soft_density": x.new_empty(batch_size),
        "mean_abs_grad": x.new_empty(batch_size),
        "mean_abs_update": x.new_empty(batch_size),
    }

    if bool(long_chain_mask_tensor.any().item()):
        long_chain_count = int(long_chain_mask_tensor.sum().item())
        random_initial_logits = make_random_negative_logits(
            long_chain_count,
            num_nodes,
            restart_generator,
        ).to(device=x.device)
        long_initial_logits = _add_symmetric_logit_jitter(
            random_initial_logits,
            INITIAL_LOGIT_JITTER,
            restart_generator,
        )
        long_logits, long_diagnostics = langevin_sample(
            model=model,
            x=x[long_chain_mask_tensor],
            initial_edge_logits=long_initial_logits,
            adjacency_temperature=ADJACENCY_TEMPERATURE,
            num_steps=LANGEVIN_INITIAL_STEPS,
            step_size=LANGEVIN_STEP_SIZE,
            temperature=LANGEVIN_TEMPERATURE,
        )
        negative_logits[long_chain_mask_tensor] = long_logits
        for name in diagnostics:
            diagnostics[name][long_chain_mask_tensor] = long_diagnostics[name]

    if bool(short_chain_mask_tensor.any().item()):
        short_sample_indices = [
            sample_index
            for sample_index, use_long_chain in zip(sample_indices, long_chain_mask)
            if not use_long_chain
        ]
        short_initial_logits = torch.stack(
            [persistent_negative_buffer[index] for index in short_sample_indices],
            dim=0,
        ).to(device=x.device)
        short_logits, short_diagnostics = langevin_sample(
            model=model,
            x=x[short_chain_mask_tensor],
            initial_edge_logits=short_initial_logits,
            adjacency_temperature=ADJACENCY_TEMPERATURE,
            num_steps=LANGEVIN_PERSISTENT_STEPS,
            step_size=LANGEVIN_STEP_SIZE,
            temperature=LANGEVIN_TEMPERATURE,
        )
        negative_logits[short_chain_mask_tensor] = short_logits
        for name in diagnostics:
            diagnostics[name][short_chain_mask_tensor] = short_diagnostics[name]

    for batch_index, sample_index in enumerate(sample_indices):
        persistent_negative_buffer[sample_index] = (
            negative_logits[batch_index].detach().cpu().clone()
        )

    reinitialized_fraction = sum(long_chain_mask) / batch_size
    return negative_logits, diagnostics, reinitialized_fraction


def _new_accumulator() -> dict[str, float]:
    return {"sample_count": 0.0}


def _accumulate_metrics(
    accumulator: dict[str, float],
    batch_metrics: dict[str, float],
    batch_size: int,
) -> None:
    accumulator["sample_count"] += batch_size
    for name, value in batch_metrics.items():
        accumulator[name] = accumulator.get(name, 0.0) + value * batch_size


def _finalize_metrics(accumulator: dict[str, float]) -> dict[str, float]:
    sample_count = int(accumulator["sample_count"])
    if sample_count <= 0:
        raise ValueError("cannot finalize metrics without samples")
    return {
        name: value / sample_count
        for name, value in accumulator.items()
        if name != "sample_count"
    }


def train_one_epoch(
    model: RESCENELangevinEBM,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    persistent_negative_buffer: dict[int, torch.Tensor],
    restart_generator: torch.Generator,
) -> dict[str, float]:
    model.train()
    accumulator = _new_accumulator()

    progress = tqdm(
        loader,
        desc="Training",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=False,
    )
    for batch in progress:
        sample_indices = [int(value) for value in batch["sample_index"].tolist()]
        negative_adjacency = make_same_density_negative(batch["adjacency"])
        x = batch["x"].to(device)
        true_adjacency = batch["adjacency"].to(device)
        negative_adjacency = negative_adjacency.to(device)
        batch_size, _, num_nodes, _, _ = x.shape

        positive_logits = adjacency_to_logits(
            true_adjacency,
            TRUE_LOGIT_MAGNITUDE,
        )
        swapped_negative_logits = adjacency_to_logits(
            negative_adjacency,
            TRUE_LOGIT_MAGNITUDE,
        )
        model.eval()
        with torch.no_grad():
            initial_positive_energy = model(
                x,
                positive_logits,
                adjacency_temperature=ADJACENCY_TEMPERATURE,
            )
            initial_swapped_energy = model(
                x,
                swapped_negative_logits,
                adjacency_temperature=ADJACENCY_TEMPERATURE,
            )
        model.train()
        initial_positive_energy_per_node = initial_positive_energy / num_nodes
        initial_swapped_energy_per_node = initial_swapped_energy / num_nodes
        initial_swapped_gap_per_node = (
            initial_swapped_energy_per_node
            - initial_positive_energy_per_node
        )
        initial_swapped_pairwise_accuracy = (
            (initial_positive_energy < initial_swapped_energy)
            .to(torch.float32)
            .mean()
        )
        negative_logits, langevin_diagnostics, reinitialized_fraction = (
            persistent_langevin_batch(
                model=model,
                x=x,
                sample_indices=sample_indices,
                persistent_negative_buffer=persistent_negative_buffer,
                restart_generator=restart_generator,
            )
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        positive_energy = model(
            x,
            positive_logits,
            adjacency_temperature=ADJACENCY_TEMPERATURE,
        )
        negative_energy = model(
            x,
            negative_logits.detach(),
            adjacency_temperature=ADJACENCY_TEMPERATURE,
        )
        _require_finite(positive_energy, "positive training energy")
        _require_finite(negative_energy, "negative training energy")

        positive_energy_per_node = positive_energy / num_nodes
        negative_energy_per_node = negative_energy / num_nodes
        contrastive_loss = torch.nn.functional.softplus(
            RANKING_MARGIN
            + positive_energy_per_node
            - negative_energy_per_node
        ).mean()
        energy_reg = (
            positive_energy_per_node.pow(2)
            + negative_energy_per_node.pow(2)
        ).mean()
        loss = contrastive_loss + ENERGY_REG_WEIGHT * energy_reg
        _require_finite(loss.reshape(1), "training loss")
        loss.backward()
        optimizer.step()

        initial_langevin_energy_per_node = (
            langevin_diagnostics["initial_energy"] / num_nodes
        )
        final_langevin_energy_per_node = (
            langevin_diagnostics["final_energy"] / num_nodes
        )
        energy_gap_per_node = (
            negative_energy_per_node - positive_energy_per_node
        )
        batch_metrics = {
            "loss": float(loss.detach().item()),
            "contrastive_loss": float(contrastive_loss.detach().item()),
            "energy_reg": float(energy_reg.detach().item()),
            "positive_energy_per_node": float(
                positive_energy_per_node.detach().mean().item()
            ),
            "negative_energy_per_node": float(
                negative_energy_per_node.detach().mean().item()
            ),
            "energy_gap_per_node": float(
                energy_gap_per_node.detach().mean().item()
            ),
            "pairwise_accuracy": float(
                (positive_energy.detach() < negative_energy.detach())
                .to(torch.float32)
                .mean()
                .item()
            ),
            "initial_swapped_positive_energy_per_node": float(
                initial_positive_energy_per_node.mean().item()
            ),
            "initial_swapped_negative_energy_per_node": float(
                initial_swapped_energy_per_node.mean().item()
            ),
            "initial_swapped_energy_gap_per_node": float(
                initial_swapped_gap_per_node.mean().item()
            ),
            "initial_swapped_pairwise_accuracy": float(
                initial_swapped_pairwise_accuracy.item()
            ),
            "langevin_initial_energy_per_node": float(
                initial_langevin_energy_per_node.mean().item()
            ),
            "langevin_final_energy_per_node": float(
                final_langevin_energy_per_node.mean().item()
            ),
            "langevin_energy_drop_per_node": float(
                (
                    initial_langevin_energy_per_node
                    - final_langevin_energy_per_node
                ).mean().item()
            ),
            "langevin_mean_abs_grad": float(
                langevin_diagnostics["mean_abs_grad"].mean().item()
            ),
            "langevin_mean_abs_update": float(
                langevin_diagnostics["mean_abs_update"].mean().item()
            ),
            "langevin_initial_soft_density": float(
                langevin_diagnostics["initial_soft_density"].mean().item()
            ),
            "langevin_final_soft_density": float(
                langevin_diagnostics["final_soft_density"].mean().item()
            ),
            "langevin_soft_density_change": float(
                (
                    langevin_diagnostics["final_soft_density"]
                    - langevin_diagnostics["initial_soft_density"]
                ).mean().item()
            ),
            "persistent_reinitialized_fraction": reinitialized_fraction,
        }
        progress.set_postfix(
            loss=f"{batch_metrics['loss']:.4f}",
            gap=f"{batch_metrics['energy_gap_per_node']:.4f}",
            rank=f"{batch_metrics['pairwise_accuracy']:.3f}",
        )
        _accumulate_metrics(accumulator, batch_metrics, batch_size)

    return _finalize_metrics(accumulator)


def validate(
    model: RESCENELangevinEBM,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    accumulator = _new_accumulator()
    validation_generator = torch.Generator(device="cpu")
    validation_generator.manual_seed(VALIDATION_SEED)

    progress = tqdm(
        loader,
        desc="Validation",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=False,
    )
    with torch.no_grad():
        for batch in progress:
            negative_adjacency = make_same_density_negative(
                batch["adjacency"],
                generator=validation_generator,
            )
            x = batch["x"].to(device)
            true_adjacency = batch["adjacency"].to(device)
            negative_adjacency = negative_adjacency.to(device)
            batch_size, _, num_nodes, _, _ = x.shape

            positive_logits = adjacency_to_logits(
                true_adjacency,
                TRUE_LOGIT_MAGNITUDE,
            )
            negative_logits = adjacency_to_logits(
                negative_adjacency,
                TRUE_LOGIT_MAGNITUDE,
            )
            positive_energy = model(
                x,
                positive_logits,
                adjacency_temperature=ADJACENCY_TEMPERATURE,
            )
            negative_energy = model(
                x,
                negative_logits,
                adjacency_temperature=ADJACENCY_TEMPERATURE,
            )
            _require_finite(positive_energy, "positive validation energy")
            _require_finite(negative_energy, "negative validation energy")

            positive_per_node = positive_energy / num_nodes
            negative_per_node = negative_energy / num_nodes
            batch_metrics = {
                "positive_energy_per_node": float(
                    positive_per_node.mean().item()
                ),
                "negative_energy_per_node": float(
                    negative_per_node.mean().item()
                ),
                "energy_gap_per_node": float(
                    (negative_per_node - positive_per_node).mean().item()
                ),
                "pairwise_accuracy": float(
                    (positive_energy < negative_energy)
                    .to(torch.float32)
                    .mean()
                    .item()
                ),
            }
            _accumulate_metrics(accumulator, batch_metrics, batch_size)

    return _finalize_metrics(accumulator)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_json(filepath: Path, value: Any) -> None:
    with filepath.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def _write_history(filepath: Path, history: list[dict[str, float | int]]) -> None:
    with filepath.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(history)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train RESCENE v3 with continuous Langevin graph negatives."
    )
    parser.add_argument(
        "--train-root",
        type=Path,
        default=(
            PROJECT_ROOT / "data_generation" / "data" / "v2_expanded_5k"
        ),
    )
    parser.add_argument(
        "--validation-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation" / "data" / "v2",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "v3_langevin_ebm",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    _set_seed(SEED)
    device = torch.device(args.device)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = V3LangevinTrainingDataset("train", args.train_root)
    validation_dataset = V3LangevinTrainingDataset(
        "validation",
        args.validation_root,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=SameNodeCountBatchSampler(
            train_dataset,
            BATCH_SIZE,
            shuffle=True,
        ),
        num_workers=NUM_WORKERS,
        collate_fn=_collate_same_node_count,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_sampler=SameNodeCountBatchSampler(
            validation_dataset,
            BATCH_SIZE,
            shuffle=False,
        ),
        num_workers=NUM_WORKERS,
        collate_fn=_collate_same_node_count,
        pin_memory=device.type == "cuda",
    )

    model = RESCENELangevinEBM(**MODEL_CONFIG).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    configuration = {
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
        "max_num_nodes": MAX_NUM_NODES,
        "train_node_counts": train_dataset.node_counts,
        "validation_node_counts": validation_dataset.node_counts,
        "train_sample_count": len(train_dataset),
        "validation_sample_count": len(validation_dataset),
        "model_config": MODEL_CONFIG,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "seed": SEED,
        "validation_seed": VALIDATION_SEED,
        "adjacency_temperature": ADJACENCY_TEMPERATURE,
        "true_logit_magnitude": TRUE_LOGIT_MAGNITUDE,
        "langevin_initial_steps": LANGEVIN_INITIAL_STEPS,
        "langevin_persistent_steps": LANGEVIN_PERSISTENT_STEPS,
        "langevin_step_size": LANGEVIN_STEP_SIZE,
        "langevin_temperature": LANGEVIN_TEMPERATURE,
        "persistent_restart_probability": PERSISTENT_RESTART_PROBABILITY,
        "density_projection": False,
        "swap_fraction": SWAP_FRACTION,
        "initial_logit_jitter": INITIAL_LOGIT_JITTER,
        "energy_reg_weight": ENERGY_REG_WEIGHT,
        "ranking_margin": RANKING_MARGIN,
        "device": str(device),
    }
    _write_json(output_dir / "config.json", configuration)
    wandb.init(
        project="RESCENE",
        job_type="training",
        config=configuration,
    )
    wandb.run.name = (
        f"train_v3_{args.train_root.resolve().name}_seed{SEED}"
    )
    wandb.define_metric("epoch")
    wandb.define_metric("train/*", step_metric="epoch")
    wandb.define_metric("validation/*", step_metric="epoch")

    history: list[dict[str, float | int]] = []
    best_accuracy = -math.inf
    best_gap = -math.inf
    best_epoch = 0
    persistent_negative_buffer: dict[int, torch.Tensor] = {}
    restart_generator = torch.Generator(device="cpu")
    restart_generator.manual_seed(SEED + 20_000)

    for epoch in range(1, EPOCHS + 1):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            persistent_negative_buffer,
            restart_generator,
        )
        validation_metrics = validate(
            model,
            validation_loader,
            device,
        )
        history_row: dict[str, float | int] = {
            "epoch": epoch,
            **{f"train_{name}": value for name, value in train_metrics.items()},
            **{
                f"validation_{name}": value
                for name, value in validation_metrics.items()
            },
        }
        history.append(history_row)
        _write_history(output_dir / "history.csv", history)
        wandb_payload = {"epoch": int(history_row["epoch"])}
        for field in HISTORY_FIELDS:
            if field == "epoch":
                continue
            value = history_row[field]
            if field.startswith("train_"):
                wandb_key = f"train/{field[len('train_') :]}"
            elif field.startswith("validation_"):
                wandb_key = f"validation/{field[len('validation_') :]}"
            else:
                raise ValueError(f"Unexpected history field: {field}")
            wandb_payload[wandb_key] = float(value)
        wandb.log(wandb_payload)

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "validation_pairwise_accuracy": validation_metrics[
                "pairwise_accuracy"
            ],
            "validation_energy_gap_per_node": validation_metrics[
                "energy_gap_per_node"
            ],
            "model_config": MODEL_CONFIG,
            "training_configuration": configuration,
        }
        torch.save(checkpoint, output_dir / f"epoch_{epoch:03d}.pt")

        validation_accuracy = validation_metrics["pairwise_accuracy"]
        validation_gap = validation_metrics["energy_gap_per_node"]
        is_best = validation_accuracy > best_accuracy or (
            validation_accuracy == best_accuracy and validation_gap > best_gap
        )
        if is_best:
            best_accuracy = validation_accuracy
            best_gap = validation_gap
            best_epoch = epoch
            torch.save(checkpoint, output_dir / "best.pt")
            wandb.run.summary["best_epoch"] = int(best_epoch)
            wandb.run.summary[
                "best_validation_pairwise_accuracy"
            ] = float(best_accuracy)
            wandb.run.summary[
                "best_validation_energy_gap_per_node"
            ] = float(best_gap)

        print(
            f"Epoch {epoch:03d}/{EPOCHS:03d} | "
            f"loss={train_metrics['loss']:.6f} | "
            f"train gap/N={train_metrics['energy_gap_per_node']:.6f} | "
            f"train rank={train_metrics['pairwise_accuracy']:.4f} | "
            f"Langevin drop/N="
            f"{train_metrics['langevin_energy_drop_per_node']:.6f}"
        )
        print(
            "Validation | "
            f"gap/N={validation_gap:.6f} | "
            f"rank={validation_accuracy:.4f}"
        )

    wandb.run.summary["final_epoch"] = int(history_row["epoch"])
    wandb.run.summary["final_train_loss"] = float(
        history_row["train_loss"]
    )
    wandb.run.summary["final_train_pairwise_accuracy"] = float(
        history_row["train_pairwise_accuracy"]
    )
    wandb.run.summary["final_train_energy_gap_per_node"] = float(
        history_row["train_energy_gap_per_node"]
    )
    wandb.run.summary["final_validation_pairwise_accuracy"] = float(
        history_row["validation_pairwise_accuracy"]
    )
    wandb.run.summary["final_validation_energy_gap_per_node"] = float(
        history_row["validation_energy_gap_per_node"]
    )
    wandb.save(str(output_dir / "config.json"))
    wandb.save(str(output_dir / "history.csv"))
    wandb.save(str(output_dir / "best.pt"))
    wandb.finish()


if __name__ == "__main__":
    main()
