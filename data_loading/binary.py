"""Data loading and variable-(R, T) batch sampling for the 15-dynamics binary datasets."""

from __future__ import annotations

from collections.abc import Iterator
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from data_generation.binary_dynamics import (
    BINARY_DYNAMICS,
    LARGE_EVALUATION_ROLLOUTS,
    LARGE_INFERENCE_ROLLOUTS,
    NUM_ROLLOUTS,
    NUM_STEPS,
)


TRAIN_R_MIN = 1
TRAIN_R_MAX = 100
TRAIN_T_MIN = 5
TRAIN_T_MAX = 30
EVAL_ROLLOUTS = 100
EVAL_STEPS = 10


def _deterministic_sample_seed(sampling_seed: int, sample_index: int) -> int:
    """Return a sample-level seed invariant to batch size, workers, and iteration order."""
    seq = np.random.SeedSequence([int(sampling_seed), int(sample_index)])
    return int(seq.generate_state(1, dtype=np.uint64)[0])


def _read_manifest_jsonl(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"binary dataset manifest not found: {manifest_path}")
    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    if not records:
        raise ValueError(f"manifest contains no graph records: {manifest_path}")
    return records


def _extract_rollouts_mmap(
    states_path: Path,
    *,
    num_rollouts: int,
    num_steps: int,
    rollout_seed: int | None,
    pool_start: int = 0,
    pool_end: int | None = None,
) -> np.ndarray:
    """Read only the selected rollouts and T+1 steps from a [R_total, T_total+1, N] uint8 .npy."""
    states_mm = np.load(states_path, mmap_mode="r")
    if states_mm.ndim != 3:
        raise ValueError(f"expected 3D states array [R, T+1, N], got {states_mm.shape}")
    total_rollouts, total_states, _ = states_mm.shape
    end = total_rollouts if pool_end is None else int(pool_end)
    if not (0 <= pool_start < end <= total_rollouts):
        raise ValueError(f"invalid rollout pool range [{pool_start}, {end}) for {total_rollouts}")
    pool_size = end - pool_start
    if not (1 <= num_rollouts <= pool_size):
        raise ValueError(f"num_rollouts={num_rollouts} out of range [1, {pool_size}]")
    if not (1 <= num_steps <= total_states - 1):
        raise ValueError(f"num_steps={num_steps} out of range [1, {total_states - 1}]")

    if rollout_seed is None:
        rollout_indices = np.arange(pool_start, pool_start + num_rollouts, dtype=np.int64)
    else:
        rng = np.random.default_rng(rollout_seed)
        rollout_indices = pool_start + rng.choice(
            pool_size,
            size=num_rollouts,
            replace=False,
        )

    # Slice [R, T+1, N] directly from mmap -> convert to float32 [R, N, T+1, 1].
    # Keep all 4 dimensions intact even when R == 1.
    selected = np.array(
        states_mm[rollout_indices, : num_steps + 1, :],
        dtype=np.float32,
        copy=True,
    )
    return np.ascontiguousarray(np.transpose(selected, (0, 2, 1))[..., None])


class BinaryStructuralDataset(Dataset):
    """Small-graph binary dataset indexed solely from <split>/manifest.jsonl."""

    def __init__(
        self,
        split: str,
        data_root: Path,
        *,
        default_rollouts: int = EVAL_ROLLOUTS,
        default_steps: int = EVAL_STEPS,
        sampling_seed: int = 42,
        dynamics: tuple[str, ...] = BINARY_DYNAMICS,
    ) -> None:
        if default_rollouts <= 0 or default_steps <= 0:
            raise ValueError("default_rollouts and default_steps must be positive")
        if sampling_seed < 0:
            raise ValueError("sampling_seed must be non-negative")
        if not dynamics:
            raise ValueError("dynamics must not be empty")

        self.split = str(split)
        self.data_root = Path(data_root).resolve()
        self.default_rollouts = int(default_rollouts)
        self.default_steps = int(default_steps)
        self.sampling_seed = int(sampling_seed)
        self.dynamics = tuple(dynamics)

        manifest_path = self.data_root / self.split / "manifest.jsonl"
        self.graph_records = _read_manifest_jsonl(manifest_path)

        stored_rollouts = {int(rec["num_rollouts"]) for rec in self.graph_records}
        stored_steps = {int(rec["num_steps"]) for rec in self.graph_records}
        if len(stored_rollouts) != 1 or len(stored_steps) != 1:
            raise ValueError("all graphs in a split must share num_rollouts and num_steps")
        self.total_rollouts = stored_rollouts.pop()
        self.max_steps = stored_steps.pop()
        if self.default_rollouts > self.total_rollouts:
            raise ValueError("default_rollouts exceeds stored num_rollouts")
        if self.default_steps > self.max_steps:
            raise ValueError("default_steps exceeds stored num_steps")

        self.samples: list[dict[str, Any]] = []
        for graph_record in self.graph_records:
            for dyn in self.dynamics:
                self.samples.append(
                    {
                        "sample_index": len(self.samples),
                        "graph_id": str(graph_record["graph_id"]),
                        "graph_dir": str(graph_record["graph_dir"]),
                        "graph_family": str(graph_record["graph_family"]),
                        "source_num_nodes": int(graph_record["source_num_nodes"]),
                        "num_nodes": int(graph_record["num_nodes"]),
                        "target_mean_degree": int(graph_record["target_mean_degree"]),
                        "actual_num_edges": int(graph_record["actual_num_edges"]),
                        "actual_mean_degree": float(graph_record["actual_mean_degree"]),
                        "edge_density": float(graph_record["edge_density"]),
                        "maximum_degree": int(graph_record["maximum_degree"]),
                        "replicate_id": int(graph_record["replicate_id"]),
                        "pair_id": int(graph_record.get("pair_id", -1)),
                        "dynamics": dyn,
                    }
                )

        node_counts_per_graph = [int(rec["num_nodes"]) for rec in self.graph_records]
        self.node_counts = sorted(set(node_counts_per_graph))
        self.node_count_distribution = {
            str(n): sum(value == n for value in node_counts_per_graph)
            for n in self.node_counts
        }

    def __len__(self) -> int:
        return len(self.samples)

    def sample_num_nodes(self, sample_index: int) -> int:
        return int(self.samples[sample_index]["num_nodes"])

    def sample_metadata(self, sample_index: int) -> dict[str, Any]:
        return dict(self.samples[sample_index])

    def load_adjacency(self, sample_index: int) -> torch.Tensor:
        sample = self.samples[sample_index]
        adj_path = self.data_root / sample["graph_dir"] / "adjacency.npy"
        adjacency = np.load(adj_path).astype(np.float32, copy=False)
        return torch.from_numpy(adjacency)

    def __getitem__(
        self,
        item: int | tuple[int, int, int, int],
    ) -> dict[str, Any]:
        if isinstance(item, tuple):
            sample_index, num_rollouts, num_steps, rollout_seed = item
        else:
            sample_index = int(item)
            num_rollouts = self.default_rollouts
            num_steps = self.default_steps
            rollout_seed = _deterministic_sample_seed(
                self.sampling_seed,
                sample_index,
            )

        sample = self.samples[sample_index]
        graph_dir = self.data_root / sample["graph_dir"]
        states_path = graph_dir / f"{sample['dynamics']}.npy"
        adj_path = graph_dir / "adjacency.npy"

        x = _extract_rollouts_mmap(
            states_path,
            num_rollouts=int(num_rollouts),
            num_steps=int(num_steps),
            rollout_seed=int(rollout_seed),
        )
        adjacency = np.load(adj_path).astype(np.float32, copy=False)
        return {
            "sample_index": int(sample_index),
            "x": torch.from_numpy(x),
            "adjacency": torch.from_numpy(adjacency),
        }


class BinarySameNodeCountBatchSampler(Sampler[list[tuple[int, int, int, int]]]):
    """Group samples by actual N and assign shared (R, T) per batch without padding."""

    def __init__(
        self,
        dataset: BinaryStructuralDataset,
        batch_size: int,
        *,
        shuffle: bool,
        r_min: int,
        r_max: int,
        t_min: int,
        t_max: int,
        sampling_seed: int = 42,
        fixed_sample_seeds: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not (1 <= r_min <= r_max <= dataset.total_rollouts):
            raise ValueError(
                f"invalid rollout range [{r_min}, {r_max}] for total_rollouts={dataset.total_rollouts}"
            )
        if not (1 <= t_min <= t_max <= dataset.max_steps):
            raise ValueError(
                f"invalid step range [{t_min}, {t_max}] for max_steps={dataset.max_steps}"
            )
        if sampling_seed < 0:
            raise ValueError("sampling_seed must be non-negative")

        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.r_min = int(r_min)
        self.r_max = int(r_max)
        self.t_min = int(t_min)
        self.t_max = int(t_max)
        self.sampling_seed = int(sampling_seed)
        self.fixed_sample_seeds = bool(fixed_sample_seeds)
        self.epoch = 0

        self.buckets: dict[int, list[int]] = {}
        for sample_index in range(len(dataset)):
            num_nodes = dataset.sample_num_nodes(sample_index)
            self.buckets.setdefault(num_nodes, []).append(sample_index)

    def set_epoch(self, epoch: int) -> None:
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self.epoch = epoch

    def __iter__(self) -> Iterator[list[tuple[int, int, int, int]]]:
        # Dedicated sampler RNG stream kept independent from model/global RNG.
        rng = np.random.default_rng(
            np.random.SeedSequence([self.sampling_seed, self.epoch])
        )
        raw_batches: list[list[int]] = []
        for num_nodes in sorted(self.buckets):
            indices = list(self.buckets[num_nodes])
            if self.shuffle:
                order = rng.permutation(len(indices))
                indices = [indices[int(pos)] for pos in order]
            for start in range(0, len(indices), self.batch_size):
                raw_batches.append(indices[start : start + self.batch_size])

        if self.shuffle and len(raw_batches) > 1:
            batch_order = rng.permutation(len(raw_batches))
            raw_batches = [raw_batches[int(pos)] for pos in batch_order]

        max_int64 = np.iinfo(np.int64).max
        for batch_indices in raw_batches:
            num_rollouts = (
                self.r_min
                if self.r_min == self.r_max
                else int(rng.integers(self.r_min, self.r_max + 1))
            )
            num_steps = (
                self.t_min
                if self.t_min == self.t_max
                else int(rng.integers(self.t_min, self.t_max + 1))
            )
            if self.fixed_sample_seeds:
                yield [
                    (
                        idx,
                        num_rollouts,
                        num_steps,
                        _deterministic_sample_seed(self.sampling_seed, idx),
                    )
                    for idx in batch_indices
                ]
            else:
                batch_seeds = rng.integers(
                    0,
                    max_int64,
                    size=len(batch_indices),
                    dtype=np.int64,
                )
                yield [
                    (idx, num_rollouts, num_steps, int(seed))
                    for idx, seed in zip(batch_indices, batch_seeds)
                ]

    def __len__(self) -> int:
        return sum(
            math.ceil(len(indices) / self.batch_size)
            for indices in self.buckets.values()
        )


def collate_binary_structural_batch(
    samples: list[dict[str, Any]],
) -> dict[str, torch.Tensor]:
    """Collate [R, N, T+1, 1] trajectories into [B, R, N, T+1, 1] without squeezing."""
    if not samples:
        raise ValueError("cannot collate an empty batch")
    expected_x_shape = tuple(samples[0]["x"].shape)
    expected_adj_shape = tuple(samples[0]["adjacency"].shape)
    for sample in samples[1:]:
        if tuple(sample["x"].shape) != expected_x_shape:
            raise ValueError("all samples in a batch must share [R, N, T+1, 1] shape")
        if tuple(sample["adjacency"].shape) != expected_adj_shape:
            raise ValueError("all samples in a batch must share [N, N] adjacency shape")

    return {
        "sample_index": torch.tensor(
            [int(sample["sample_index"]) for sample in samples],
            dtype=torch.long,
        ),
        "x": torch.stack([sample["x"] for sample in samples], dim=0),
        "adjacency": torch.stack([sample["adjacency"] for sample in samples], dim=0),
    }


class LargeBinaryDynamicsDataset:
    """Lightweight reader for large_binary splits with 400 inference / 100 evaluation rollouts."""

    def __init__(
        self,
        split: str,
        data_root: Path,
        *,
        dynamics: tuple[str, ...] = BINARY_DYNAMICS,
    ) -> None:
        self.split = str(split)
        self.data_root = Path(data_root).resolve()
        self.dynamics = tuple(dynamics)
        manifest_path = self.data_root / self.split / "manifest.jsonl"
        self.graph_records = _read_manifest_jsonl(manifest_path)

        self.samples: list[dict[str, Any]] = []
        for graph_record in self.graph_records:
            num_rollouts = int(graph_record.get("num_rollouts", NUM_ROLLOUTS))
            num_steps = int(graph_record.get("num_steps", NUM_STEPS))
            inference_rollouts = int(
                graph_record.get("inference_rollouts", LARGE_INFERENCE_ROLLOUTS)
            )
            evaluation_rollouts = int(
                graph_record.get("evaluation_rollouts", LARGE_EVALUATION_ROLLOUTS)
            )
            if inference_rollouts + evaluation_rollouts != num_rollouts:
                raise ValueError(
                    f"invalid inference/evaluation rollout split in {graph_record['graph_id']}"
                )
            for dyn in self.dynamics:
                self.samples.append(
                    {
                        "sample_index": len(self.samples),
                        "graph_id": str(graph_record["graph_id"]),
                        "split": str(graph_record["split"]),
                        "graph_dir": str(graph_record["graph_dir"]),
                        "graph_family": str(graph_record["graph_family"]),
                        "source_num_nodes": int(graph_record["source_num_nodes"]),
                        "num_nodes": int(graph_record["num_nodes"]),
                        "target_mean_degree": int(graph_record["target_mean_degree"]),
                        "actual_num_edges": int(graph_record["actual_num_edges"]),
                        "actual_mean_degree": float(graph_record["actual_mean_degree"]),
                        "edge_density": float(graph_record["edge_density"]),
                        "maximum_degree": int(graph_record["maximum_degree"]),
                        "replicate_id": int(graph_record["replicate_id"]),
                        "pair_id": int(graph_record.get("pair_id", -1)),
                        "num_rollouts": num_rollouts,
                        "num_steps": num_steps,
                        "inference_rollouts": inference_rollouts,
                        "evaluation_rollouts": evaluation_rollouts,
                        "dynamics": dyn,
                    }
                )
        self.graph_count = len(self.graph_records)

    def __len__(self) -> int:
        return len(self.samples)

    def sample_metadata(self, sample_index: int) -> dict[str, Any]:
        return dict(self.samples[sample_index])

    def load_adjacency(self, sample_index: int) -> torch.Tensor:
        sample = self.samples[sample_index]
        adj_path = self.data_root / sample["graph_dir"] / "adjacency.npy"
        adjacency = np.load(adj_path).astype(np.float32, copy=False)
        return torch.from_numpy(adjacency)

    def load_inference_x(
        self,
        sample_index: int,
        *,
        num_rollouts: int | None = None,
        num_steps: int | None = None,
        rollout_seed: int | None = None,
    ) -> torch.Tensor:
        """Load trajectories [R, N, T+1, 1] from the first 400 rollouts reserved for inference."""
        sample = self.samples[sample_index]
        pool_end = int(sample["inference_rollouts"])
        selected_rollouts = pool_end if num_rollouts is None else int(num_rollouts)
        selected_steps = int(sample["num_steps"]) if num_steps is None else int(num_steps)
        states_path = self.data_root / sample["graph_dir"] / f"{sample['dynamics']}.npy"
        x = _extract_rollouts_mmap(
            states_path,
            num_rollouts=selected_rollouts,
            num_steps=selected_steps,
            rollout_seed=rollout_seed,
            pool_start=0,
            pool_end=pool_end,
        )
        return torch.from_numpy(x)

    def load_evaluation_x(
        self,
        sample_index: int,
        *,
        num_rollouts: int | None = None,
        num_steps: int | None = None,
        rollout_seed: int | None = None,
    ) -> torch.Tensor:
        """Load trajectories [R, N, T+1, 1] from the last 100 rollouts reserved for evaluation."""
        sample = self.samples[sample_index]
        pool_start = int(sample["inference_rollouts"])
        pool_end = int(sample["num_rollouts"])
        pool_size = pool_end - pool_start
        selected_rollouts = pool_size if num_rollouts is None else int(num_rollouts)
        selected_steps = int(sample["num_steps"]) if num_steps is None else int(num_steps)
        states_path = self.data_root / sample["graph_dir"] / f"{sample['dynamics']}.npy"
        x = _extract_rollouts_mmap(
            states_path,
            num_rollouts=selected_rollouts,
            num_steps=selected_steps,
            rollout_seed=rollout_seed,
            pool_start=pool_start,
            pool_end=pool_end,
        )
        return torch.from_numpy(x)
