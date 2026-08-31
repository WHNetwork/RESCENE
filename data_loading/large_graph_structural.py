"""Large-graph trajectory loading for multiscale dynamics-only post-training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from data_loading.structural import (
    DEFAULT_OBSERVATION_BUDGET,
    DYNAMICS_FIELDS,
    MAX_OBSERVATION_BUDGET,
    _scalar_int,
    _selected_rollout_count,
    _validate_adjacency,
)


def _scalar_string(value: np.ndarray, field: str) -> str:
    scalar = np.asarray(value)
    if scalar.shape != ():
        raise ValueError(f"{field} must be a scalar")
    result = str(scalar.item())
    if not result:
        raise ValueError(f"{field} must not be empty")
    return result


def _extract_pool_rollouts(
    data: np.lib.npyio.NpzFile,
    dynamics: str,
    pool: str,
    num_nodes: int,
    observation_budget: int,
    rng: np.random.Generator | None,
) -> np.ndarray:
    if pool not in {"support", "query"}:
        raise ValueError("pool must be 'support' or 'query'")
    states_key = f"{dynamics}_states"
    indices_key = f"{dynamics}_{pool}_indices"
    for field in (states_key, indices_key, "num_steps"):
        if field not in data:
            raise KeyError(f"missing required NPZ field: {field}")

    num_steps = _scalar_int(data["num_steps"], "num_steps")
    selected_rollouts = _selected_rollout_count(
        observation_budget,
        num_steps,
    )
    states = np.asarray(data[states_key])
    indices = np.asarray(data[indices_key])
    if indices.dtype.kind not in "iu" or indices.ndim != 1:
        raise ValueError(f"{indices_key} must be a one-dimensional integer array")
    indices = indices.astype(np.int64, copy=False)

    if dynamics == "voter":
        if states.ndim != 3:
            raise ValueError("voter states must have shape [R, T, N]")
        if states.shape[1:] != (num_steps + 1, num_nodes):
            raise ValueError("voter states shape is inconsistent with num_steps or N")
        if np.any(indices < 0) or np.any(indices >= states.shape[0]):
            raise ValueError(f"{indices_key} contains an out-of-range index")
        if indices.size < selected_rollouts:
            raise ValueError(f"{pool} voter pool is smaller than its budget")
        selected_indices = (
            indices[:selected_rollouts]
            if rng is None
            else rng.choice(indices, size=selected_rollouts, replace=False)
        )
        selected = states[selected_indices]
    else:
        if states.ndim != 4:
            raise ValueError(f"{dynamics} states must have shape [C, R, T, N]")
        if states.shape[2:] != (num_steps + 1, num_nodes):
            raise ValueError(
                f"{dynamics} states shape is inconsistent with num_steps or N"
            )
        if np.any(indices < 0) or np.any(indices >= states.shape[1]):
            raise ValueError(f"{indices_key} contains an out-of-range index")
        condition_count = int(states.shape[0])
        if condition_count * indices.size < selected_rollouts:
            raise ValueError(f"{pool} {dynamics} pool is smaller than its budget")
        if rng is None:
            selected = states[:, indices, :, :].transpose(1, 0, 2, 3)
            selected = selected.reshape(-1, num_steps + 1, num_nodes)
            selected = selected[:selected_rollouts]
        else:
            base, remainder = divmod(selected_rollouts, condition_count)
            counts = np.full(condition_count, base, dtype=np.int64)
            if remainder:
                extra_conditions = rng.choice(
                    condition_count,
                    size=remainder,
                    replace=False,
                )
                counts[extra_conditions] += 1
            selected_by_condition = []
            for condition_index, count in enumerate(counts):
                if count > indices.size:
                    raise ValueError(
                        f"{pool} {dynamics} condition {condition_index} "
                        "has insufficient rollouts"
                    )
                selected_indices = rng.choice(
                    indices,
                    size=int(count),
                    replace=False,
                )
                selected_by_condition.append(
                    states[condition_index, selected_indices, :, :]
                )
            selected = np.concatenate(selected_by_condition, axis=0)
            selected = selected[rng.permutation(selected_rollouts)]

    expected_shape = (selected_rollouts, num_steps + 1, num_nodes)
    if selected.shape != expected_shape:
        raise ValueError(
            f"{pool} {dynamics} selected shape {selected.shape} != {expected_shape}"
        )
    if states.dtype != np.uint8 or not np.all((selected == 0) | (selected == 1)):
        raise ValueError(f"{dynamics} states must be binary uint8")
    return np.transpose(selected, (0, 2, 1))[..., None].astype(
        np.float32,
        copy=False,
    )


def _validate_disjoint_pools(
    data: np.lib.npyio.NpzFile,
    dynamics: str,
) -> None:
    support_key = f"{dynamics}_support_indices"
    query_key = f"{dynamics}_query_indices"
    for field in (support_key, query_key):
        if field not in data:
            raise KeyError(f"missing required NPZ field: {field}")
    support_indices = np.asarray(data[support_key])
    query_indices = np.asarray(data[query_key])
    if support_indices.ndim != 1 or query_indices.ndim != 1:
        raise ValueError("support/query indices must be one-dimensional")
    if np.intersect1d(support_indices, query_indices).size:
        raise ValueError(f"{dynamics} support and query pools overlap")


def _extract_full_dynamics_rollouts(
    data: np.lib.npyio.NpzFile,
    dynamics: str,
    num_nodes: int,
    observation_budget: int,
) -> np.ndarray:
    states_key = f"{dynamics}_states"
    for field in (states_key, "num_steps"):
        if field not in data:
            raise KeyError(f"missing required NPZ field: {field}")
    num_steps = _scalar_int(data["num_steps"], "num_steps")
    selected_rollouts = _selected_rollout_count(
        observation_budget,
        num_steps,
    )
    states = np.asarray(data[states_key])
    if dynamics == "voter":
        if states.ndim != 3 or states.shape[1:] != (
            num_steps + 1,
            num_nodes,
        ):
            raise ValueError("voter states have an invalid shape")
        candidates = states
    else:
        if states.ndim != 4 or states.shape[2:] != (
            num_steps + 1,
            num_nodes,
        ):
            raise ValueError(f"{dynamics} states have an invalid shape")
        candidates = states.transpose(1, 0, 2, 3).reshape(
            -1,
            num_steps + 1,
            num_nodes,
        )
    if candidates.shape[0] < selected_rollouts:
        raise ValueError(
            f"{dynamics} complete rollout pool is smaller than observation_budget"
        )
    selected = candidates[:selected_rollouts]
    if states.dtype != np.uint8 or not np.all((selected == 0) | (selected == 1)):
        raise ValueError(f"{dynamics} states must be binary uint8")
    return np.transpose(selected, (0, 2, 1))[..., None].astype(
        np.float32,
        copy=False,
    )


class LargeGraphDynamicsDataset(Dataset):
    """Manifest samples filtered by actual LCC node count, without the old N<=50 cap."""

    def __init__(
        self,
        split: str,
        data_root: Path,
        observation_budget: int = DEFAULT_OBSERVATION_BUDGET,
        query_observation_budget: int = DEFAULT_OBSERVATION_BUDGET,
        min_nodes: int = 50,
        max_nodes: int = 100,
        randomize_rollouts: bool = False,
        sampling_seed: int = 0,
        include_adjacency: bool = True,
        full_dynamics: bool = False,
        source_num_nodes_filter: int | None = None,
    ) -> None:
        if not isinstance(observation_budget, int):
            raise ValueError("observation_budget must be an integer")
        if not 0 < observation_budget <= MAX_OBSERVATION_BUDGET:
            raise ValueError(
                f"observation_budget must be in [1, {MAX_OBSERVATION_BUDGET}]"
            )
        if not isinstance(query_observation_budget, int):
            raise ValueError("query_observation_budget must be an integer")
        if not 0 < query_observation_budget <= MAX_OBSERVATION_BUDGET:
            raise ValueError(
                "query_observation_budget must be in "
                f"[1, {MAX_OBSERVATION_BUDGET}]"
            )
        if not isinstance(min_nodes, int) or not isinstance(max_nodes, int):
            raise ValueError("min_nodes and max_nodes must be integers")
        if min_nodes < 2 or max_nodes < min_nodes:
            raise ValueError("node range must satisfy 2 <= min_nodes <= max_nodes")
        if not isinstance(randomize_rollouts, bool):
            raise ValueError("randomize_rollouts must be boolean")
        if not isinstance(include_adjacency, bool):
            raise ValueError("include_adjacency must be boolean")
        if not isinstance(full_dynamics, bool):
            raise ValueError("full_dynamics must be boolean")
        if source_num_nodes_filter is not None and (
            not isinstance(source_num_nodes_filter, int)
            or source_num_nodes_filter < 2
        ):
            raise ValueError("source_num_nodes_filter must be at least 2")
        if not isinstance(sampling_seed, int) or sampling_seed < 0:
            raise ValueError("sampling_seed must be a non-negative integer")

        self.data_root = Path(data_root).resolve()
        self.split = split
        self.observation_budget = observation_budget
        self.query_observation_budget = query_observation_budget
        self.min_nodes = min_nodes
        self.max_nodes = max_nodes
        self.randomize_rollouts = randomize_rollouts
        self.sampling_seed = sampling_seed
        self.include_adjacency = include_adjacency
        self.full_dynamics = full_dynamics
        self.source_num_nodes_filter = source_num_nodes_filter
        self.epoch = 0

        manifest_path = self.data_root / "manifests" / "iid_all_families.json"
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if split not in manifest or not isinstance(manifest[split], list):
            raise KeyError(f"manifest does not contain list split {split!r}")

        available_node_counts: set[int] = set()
        retained_graphs: list[tuple[str, int, int, str]] = []
        num_steps_values: set[int] = set()
        for relative_path in manifest[split]:
            if not isinstance(relative_path, str):
                raise TypeError("manifest graph paths must be strings")
            graph_path = self.data_root / relative_path
            with np.load(graph_path, allow_pickle=False) as data:
                num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
                num_steps = _scalar_int(data["num_steps"], "num_steps")
                source_num_nodes_value = np.asarray(data["source_num_nodes"])
                if (
                    source_num_nodes_value.shape != ()
                    or not np.issubdtype(
                        source_num_nodes_value.dtype, np.integer
                    )
                ):
                    raise ValueError("source_num_nodes must be a scalar integer")
                source_num_nodes = int(source_num_nodes_value.item())
                graph_family = _scalar_string(data["graph_family"], "graph_family")
            if num_nodes <= 0:
                raise ValueError(f"graph has no nodes: {relative_path}")
            if source_num_nodes < num_nodes:
                raise ValueError(
                    f"source_num_nodes is smaller than num_nodes: {relative_path}"
                )
            available_node_counts.add(num_nodes)
            retained = (
                source_num_nodes == source_num_nodes_filter
                if source_num_nodes_filter is not None
                else min_nodes <= num_nodes <= max_nodes
            )
            if retained:
                _selected_rollout_count(observation_budget, num_steps)
                if not full_dynamics:
                    _selected_rollout_count(query_observation_budget, num_steps)
                retained_graphs.append(
                    (relative_path, num_nodes, source_num_nodes, graph_family)
                )
                num_steps_values.add(num_steps)

        self.available_node_counts = sorted(available_node_counts)
        self.retained_graph_count = len(retained_graphs)
        print(f"{split}: available actual num_nodes={self.available_node_counts}")
        if source_num_nodes_filter is None:
            print(
                f"{split}: retained graphs in [{min_nodes}, {max_nodes}]="
                f"{self.retained_graph_count}"
            )
        else:
            print(
                f"{split}: retained graphs with source_num_nodes="
                f"{source_num_nodes_filter}: {self.retained_graph_count}"
            )
        if not retained_graphs:
            raise ValueError(
                f"split {split!r} contains no graphs matching the requested "
                "large-source filter"
            )
        if len(num_steps_values) != 1:
            raise ValueError("all retained graphs must share one num_steps value")

        self.samples = [
            (relative_path, num_nodes, source_num_nodes, graph_family, dynamics)
            for relative_path, num_nodes, source_num_nodes, graph_family in retained_graphs
            for dynamics in DYNAMICS_FIELDS
        ]
        self.num_steps_per_rollout = num_steps_values.pop()
        self.selected_support_rollouts = _selected_rollout_count(
            observation_budget,
            self.num_steps_per_rollout,
        )
        self.selected_dynamics_rollouts = self.selected_support_rollouts
        self.selected_query_rollouts = _selected_rollout_count(
            query_observation_budget,
            self.num_steps_per_rollout,
        )
        self.node_counts = sorted({record[1] for record in retained_graphs})

    def __len__(self) -> int:
        return len(self.samples)

    def set_epoch(self, epoch: int) -> None:
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self.epoch = epoch

    def __getitem__(self, sample_index: int) -> dict[str, Any]:
        (
            relative_path,
            expected_num_nodes,
            source_num_nodes,
            graph_family,
            dynamics,
        ) = self.samples[sample_index]
        graph_path = self.data_root / relative_path
        with np.load(graph_path, allow_pickle=False) as data:
            num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
            if self.full_dynamics:
                dynamics_trajectories = _extract_full_dynamics_rollouts(
                    data,
                    dynamics,
                    num_nodes,
                    self.observation_budget,
                )
                adjacency = None
                if self.include_adjacency:
                    adjacency = np.asarray(data["adjacency"])
            else:
                dynamics_trajectories = None
                adjacency = None
            support_rng = None
            query_rng = None
            if self.randomize_rollouts and not self.full_dynamics:
                support_rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [self.sampling_seed, self.epoch, sample_index, 0]
                    )
                )
                query_rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [self.sampling_seed, self.epoch, sample_index, 1]
                    )
                )
            if not self.full_dynamics:
                _validate_disjoint_pools(data, dynamics)
                support_trajectories = _extract_pool_rollouts(
                    data,
                    dynamics,
                    "support",
                    num_nodes,
                    self.observation_budget,
                    support_rng,
                )
                query_trajectories = _extract_pool_rollouts(
                    data,
                    dynamics,
                    "query",
                    num_nodes,
                    self.query_observation_budget,
                    query_rng,
                )
                if self.include_adjacency:
                    adjacency = np.asarray(data["adjacency"])

        if num_nodes != expected_num_nodes:
            raise ValueError("num_nodes changed after dataset indexing")
        sample: dict[str, Any] = {
            "sample_index": int(sample_index),
            "relative_path": relative_path,
            "dynamics": dynamics,
            "source_num_nodes": source_num_nodes,
            "num_nodes": num_nodes,
            "graph_family": graph_family,
        }
        if self.full_dynamics:
            sample["dynamics_x"] = torch.from_numpy(dynamics_trajectories)
        else:
            sample["support_x"] = torch.from_numpy(support_trajectories)
            sample["query_x"] = torch.from_numpy(query_trajectories)
        if adjacency is not None:
            _validate_adjacency(adjacency, num_nodes, expected_num_nodes)
            sample["adjacency"] = torch.from_numpy(
                adjacency.astype(np.float32)
            )
        return sample


def collate_large_graph_sample(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep graph-level batch size exactly one and avoid padding."""
    if len(samples) != 1:
        raise ValueError("large-graph pipeline requires graph-level batch size 1")
    return samples[0]
