"""Shared data loading for supervised structural training and inference."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


DYNAMICS_FIELDS = ("threshold", "voter", "sis", "ising")
MAX_NUM_NODES = 50
DEFAULT_OBSERVATION_BUDGET = 100
MAX_OBSERVATION_BUDGET = 1000


def _scalar_int(value: np.ndarray, field: str) -> int:
    scalar = np.asarray(value)
    if scalar.shape != ():
        raise ValueError(f"{field} must be a scalar")
    return int(scalar.item())


def _validate_adjacency(
    adjacency: np.ndarray,
    num_nodes: int,
    expected_num_nodes: int,
) -> None:
    if num_nodes != expected_num_nodes:
        raise ValueError("num_nodes changed after dataset indexing")
    if adjacency.dtype != np.uint8:
        raise ValueError("adjacency must have dtype uint8")
    if adjacency.ndim != 2 or adjacency.shape != (num_nodes, num_nodes):
        raise ValueError("adjacency shape is inconsistent with num_nodes")
    if not np.array_equal(adjacency, adjacency.T):
        raise ValueError("adjacency must be symmetric")
    if np.any(np.diag(adjacency) != 0):
        raise ValueError("adjacency diagonal must be zero")
    if not np.all((adjacency == 0) | (adjacency == 1)):
        raise ValueError("adjacency must be binary")


def _load_adjacency(graph_path: Path, expected_num_nodes: int) -> torch.Tensor:
    with np.load(graph_path, allow_pickle=False) as data:
        num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
        adjacency = np.asarray(data["adjacency"])
    _validate_adjacency(adjacency, num_nodes, expected_num_nodes)
    return torch.from_numpy(adjacency.astype(np.float32))


def _selected_rollout_count(observation_budget: int, num_steps: int) -> int:
    if not isinstance(observation_budget, int):
        raise ValueError("observation_budget must be an integer")
    if observation_budget <= 0:
        raise ValueError("observation_budget must be positive")
    if observation_budget > MAX_OBSERVATION_BUDGET:
        raise ValueError(
            f"observation_budget must be <= {MAX_OBSERVATION_BUDGET}"
        )
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if observation_budget % num_steps != 0:
        raise ValueError("observation_budget must be divisible by num_steps")
    return observation_budget // num_steps


def _extract_pool_rollouts(
    data: np.lib.npyio.NpzFile,
    dynamics_field: str,
    pool: str,
    num_nodes: int,
    observation_budget: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    if pool not in {"support", "query"}:
        raise ValueError("trajectory_pool must be 'support' or 'query'")
    states_key = f"{dynamics_field}_states"
    indices_key = f"{dynamics_field}_{pool}_indices"
    if states_key not in data or indices_key not in data or "num_steps" not in data:
        raise KeyError(f"missing {states_key}, {indices_key}, or num_steps")

    support_key = f"{dynamics_field}_support_indices"
    query_key = f"{dynamics_field}_query_indices"
    if support_key not in data or query_key not in data:
        raise KeyError(f"missing {support_key} or {query_key}")
    support_indices = np.asarray(data[support_key])
    query_indices = np.asarray(data[query_key])
    if support_indices.dtype != np.int64 or query_indices.dtype != np.int64:
        raise ValueError("support/query indices must have dtype int64")
    if support_indices.ndim != 1 or query_indices.ndim != 1:
        raise ValueError("support/query indices must be one-dimensional")
    if np.intersect1d(support_indices, query_indices).size:
        raise ValueError(f"{dynamics_field} support and query pools overlap")

    num_steps = _scalar_int(data["num_steps"], "num_steps")
    num_selected_rollouts = _selected_rollout_count(
        observation_budget,
        num_steps,
    )
    states = np.asarray(data[states_key])
    pool_indices = np.asarray(data[indices_key])
    if dynamics_field == "voter":
        if states.ndim != 3 or pool_indices.ndim != 1:
            raise ValueError(f"voter {pool} arrays have invalid shapes")
        if pool_indices.size < num_selected_rollouts:
            raise ValueError(f"voter {pool} pool is smaller than observation_budget")
        if states.shape[1:] != (num_steps + 1, num_nodes):
            raise ValueError("voter states shape is inconsistent with num_steps or nodes")
        if np.any(pool_indices < 0) or np.any(pool_indices >= states.shape[0]):
            raise ValueError(f"voter {pool} indices are out of range")
        if rng is None:
            selected_indices = pool_indices[:num_selected_rollouts]
        else:
            selected_indices = rng.choice(
                pool_indices,
                size=num_selected_rollouts,
                replace=False,
            )
        selected = states[selected_indices]
    else:
        if states.ndim != 4 or pool_indices.ndim != 1:
            raise ValueError(f"{dynamics_field} {pool} arrays have invalid shapes")
        if states.shape[2:] != (num_steps + 1, num_nodes):
            raise ValueError(
                f"{dynamics_field} states shape is inconsistent with num_steps or nodes"
            )
        if np.any(pool_indices < 0) or np.any(pool_indices >= states.shape[1]):
            raise ValueError(f"{dynamics_field} {pool} indices are out of range")
        if states.shape[0] * pool_indices.size < num_selected_rollouts:
            raise ValueError(
                f"{dynamics_field} {pool} pool is smaller than observation_budget"
            )
        if rng is None:
            selected = states[:, pool_indices, :, :].transpose(1, 0, 2, 3)
            selected = selected.reshape(-1, num_steps + 1, num_nodes)
            selected = selected[:num_selected_rollouts]
        else:
            condition_count = states.shape[0]
            base, remainder = divmod(num_selected_rollouts, condition_count)
            rollout_counts = np.full(condition_count, base, dtype=np.int64)
            if remainder:
                extra_conditions = rng.choice(
                    condition_count,
                    size=remainder,
                    replace=False,
                )
                rollout_counts[extra_conditions] += 1
            selected_by_condition = []
            for condition_index, rollout_count in enumerate(rollout_counts):
                if rollout_count > pool_indices.size:
                    raise ValueError(
                        f"{dynamics_field} condition {condition_index} has an "
                        f"insufficient {pool} pool"
                    )
                selected_indices = rng.choice(
                    pool_indices,
                    size=int(rollout_count),
                    replace=False,
                )
                selected_by_condition.append(
                    states[condition_index, selected_indices, :, :]
                )
            selected = np.concatenate(selected_by_condition, axis=0)
            selected = selected[rng.permutation(num_selected_rollouts)]

    if selected.shape != (num_selected_rollouts, num_steps + 1, num_nodes):
        raise ValueError(f"{dynamics_field} selected {pool} shape is inconsistent")
    if not np.all((selected == 0) | (selected == 1)):
        raise ValueError(f"{dynamics_field} {pool} states must be binary")

    # Stored states are [R, T, N]; the model consumes [R, N, T, C].
    return np.transpose(selected, (0, 2, 1))[..., None].astype(
        np.float32,
        copy=False,
    )


class StructuralTrainingDataset(Dataset):
    """Manifest trajectories selected by a budget of real dynamics transitions."""

    def __init__(
        self,
        split: str,
        data_root: Path,
        observation_budget: int = DEFAULT_OBSERVATION_BUDGET,
        trajectory_pool: str = "support",
        randomize_rollouts: bool = False,
        sampling_seed: int = 0,
    ) -> None:
        if not isinstance(observation_budget, int):
            raise ValueError("observation_budget must be an integer")
        if not 0 < observation_budget <= MAX_OBSERVATION_BUDGET:
            raise ValueError(
                f"observation_budget must be in [1, {MAX_OBSERVATION_BUDGET}]"
            )
        self.observation_budget = observation_budget
        if trajectory_pool not in {"support", "query"}:
            raise ValueError("trajectory_pool must be 'support' or 'query'")
        self.trajectory_pool = trajectory_pool
        if not isinstance(randomize_rollouts, bool):
            raise ValueError("randomize_rollouts must be boolean")
        if not isinstance(sampling_seed, int) or sampling_seed < 0:
            raise ValueError("sampling_seed must be a non-negative integer")
        self.randomize_rollouts = randomize_rollouts
        self.sampling_seed = sampling_seed
        self.epoch = 0
        self.data_root = Path(data_root).resolve()
        manifest_path = self.data_root / "manifests" / "iid_all_families.json"
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if split not in manifest or not isinstance(manifest[split], list):
            raise KeyError(f"manifest does not contain list split {split!r}")

        graph_records: list[tuple[str, int]] = []
        num_steps_values = set()
        for relative_path in manifest[split]:
            if not isinstance(relative_path, str):
                raise TypeError("manifest graph paths must be strings")
            graph_path = self.data_root / relative_path
            with np.load(graph_path, allow_pickle=False) as data:
                num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
                num_steps = _scalar_int(data["num_steps"], "num_steps")
            if num_nodes <= 0:
                raise ValueError(f"graph has no nodes: {relative_path}")
            if num_nodes <= MAX_NUM_NODES:
                _selected_rollout_count(observation_budget, num_steps)
                graph_records.append((relative_path, num_nodes))
                num_steps_values.add(num_steps)

        self.samples = [
            (relative_path, num_nodes, dynamics_field)
            for relative_path, num_nodes in graph_records
            for dynamics_field in DYNAMICS_FIELDS
        ]
        if not self.samples:
            raise ValueError(
                f"split {split!r} contains no samples with N <= {MAX_NUM_NODES}"
            )
        if len(num_steps_values) != 1:
            raise ValueError("all retained graphs must have one shared num_steps value")
        self.num_steps_per_rollout = num_steps_values.pop()
        self.selected_rollouts = _selected_rollout_count(
            observation_budget,
            self.num_steps_per_rollout,
        )
        self.node_counts = sorted({num_nodes for _, num_nodes, _ in self.samples})

    def __len__(self) -> int:
        return len(self.samples)

    def sample_num_nodes(self, sample_index: int) -> int:
        return int(self.samples[sample_index][1])

    def set_epoch(self, epoch: int) -> None:
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self.epoch = epoch

    def load_adjacency(self, sample_index: int) -> torch.Tensor:
        relative_path, expected_num_nodes, _ = self.samples[sample_index]
        return _load_adjacency(
            self.data_root / relative_path,
            expected_num_nodes,
        )

    def __getitem__(self, sample_index: int) -> dict[str, torch.Tensor]:
        relative_path, expected_num_nodes, dynamics_field = self.samples[sample_index]
        graph_path = self.data_root / relative_path
        with np.load(graph_path, allow_pickle=False) as data:
            num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
            adjacency = np.asarray(data["adjacency"])
            rng = None
            if self.randomize_rollouts:
                rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [self.sampling_seed, self.epoch, sample_index]
                    )
                )
            trajectories = _extract_pool_rollouts(
                data,
                dynamics_field,
                self.trajectory_pool,
                num_nodes,
                self.observation_budget,
                rng=rng,
            )

        _validate_adjacency(adjacency, num_nodes, expected_num_nodes)

        return {
            "sample_index": int(sample_index),
            "x": torch.from_numpy(trajectories),
            "adjacency": torch.from_numpy(adjacency.astype(np.float32)),
        }


class TrainingSameNodeCountBatchSampler(Sampler[list[int]]):
    """Yield batches whose samples have one shared, unpadded node count."""

    def __init__(
        self,
        dataset: StructuralTrainingDataset,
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


def collate_structural_training_batch(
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


class StructuralInferenceDataset(Dataset):
    """Inference trajectories selected by a budget of real dynamics transitions."""

    def __init__(
        self,
        split: str,
        v2_root: Path,
        observation_budget: int = DEFAULT_OBSERVATION_BUDGET,
    ) -> None:
        if not isinstance(observation_budget, int):
            raise ValueError("observation_budget must be an integer")
        if not 0 < observation_budget <= MAX_OBSERVATION_BUDGET:
            raise ValueError(
                f"observation_budget must be in [1, {MAX_OBSERVATION_BUDGET}]"
            )
        self.observation_budget = observation_budget
        self.v2_root = Path(v2_root).resolve()
        manifest_path = self.v2_root / "manifests" / "iid_all_families.json"
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if split not in manifest or not isinstance(manifest[split], list):
            raise KeyError(f"manifest does not contain list split {split!r}")

        graph_records: list[tuple[str, int]] = []
        num_steps_values = set()
        for relative_path in manifest[split]:
            if not isinstance(relative_path, str):
                raise TypeError("manifest graph paths must be strings")
            graph_path = self.v2_root / relative_path
            with np.load(graph_path, allow_pickle=False) as data:
                num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
                num_steps = _scalar_int(data["num_steps"], "num_steps")
            if num_nodes <= 0:
                raise ValueError(f"graph has no nodes: {relative_path}")
            if num_nodes <= MAX_NUM_NODES:
                _selected_rollout_count(observation_budget, num_steps)
                graph_records.append((relative_path, num_nodes))
                num_steps_values.add(num_steps)

        self.samples = [
            (relative_path, num_nodes, dynamics)
            for relative_path, num_nodes in graph_records
            for dynamics in DYNAMICS_FIELDS
        ]
        if not self.samples:
            raise ValueError(
                f"split {split!r} contains no samples with N <= {MAX_NUM_NODES}"
            )
        if len(num_steps_values) != 1:
            raise ValueError("all retained graphs must have one shared num_steps value")
        self.num_steps_per_rollout = num_steps_values.pop()
        self.selected_support_rollouts = _selected_rollout_count(
            observation_budget,
            self.num_steps_per_rollout,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def sample_num_nodes(self, sample_index: int) -> int:
        return int(self.samples[sample_index][1])

    def load_adjacency(self, sample_index: int) -> torch.Tensor:
        relative_path, expected_num_nodes, _ = self.samples[sample_index]
        return _load_adjacency(
            self.v2_root / relative_path,
            expected_num_nodes,
        )

    def __getitem__(self, sample_index: int) -> dict[str, Any]:
        relative_path, expected_num_nodes, dynamics = self.samples[sample_index]
        graph_path = self.v2_root / relative_path
        with np.load(graph_path, allow_pickle=False) as data:
            num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
            adjacency = np.asarray(data["adjacency"])
            trajectories = _extract_pool_rollouts(
                data,
                dynamics,
                "support",
                num_nodes,
                self.observation_budget,
            )

        _validate_adjacency(adjacency, num_nodes, expected_num_nodes)

        return {
            "sample_index": int(sample_index),
            "relative_path": relative_path,
            "dynamics": dynamics,
            "num_nodes": num_nodes,
            "x": torch.from_numpy(trajectories),
            "adjacency": torch.from_numpy(adjacency.astype(np.float32)),
        }


class InferenceSameNodeCountBatchSampler(Sampler[list[int]]):
    """Yield unpadded batches whose samples share one node count."""

    def __init__(self, dataset: StructuralInferenceDataset, batch_size: int) -> None:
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


def collate_structural_inference_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
