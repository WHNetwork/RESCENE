"""Discrete large-graph dynamics loading for Threshold, Voter, SIS, and Ising."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from data_loading.structural import (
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
    if support_indices.dtype.kind not in "iu" or query_indices.dtype.kind not in "iu":
        raise ValueError("support/query indices must be integer arrays")
    if support_indices.ndim != 1 or query_indices.ndim != 1:
        raise ValueError("support/query indices must be one-dimensional")
    if np.intersect1d(support_indices, query_indices).size:
        raise ValueError(f"{dynamics} support and query pools overlap")


def _extract_pool_rollouts(
    data: np.lib.npyio.NpzFile,
    dynamics: str,
    pool: str,
    num_nodes: int,
    observation_budget: int,
) -> np.ndarray:
    if pool not in {"support", "query"}:
        raise ValueError("pool must be 'support' or 'query'")
    states_key = f"{dynamics}_states"
    indices_key = f"{dynamics}_{pool}_indices"
    for field in (states_key, indices_key, "num_steps"):
        if field not in data:
            raise KeyError(f"missing required NPZ field: {field}")

    num_steps = _scalar_int(data["num_steps"], "num_steps")
    selected_rollouts = _selected_rollout_count(observation_budget, num_steps)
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
        selected = states[indices[:selected_rollouts]]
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
        selected = states[:, indices, :, :].transpose(1, 0, 2, 3)
        selected = selected.reshape(-1, num_steps + 1, num_nodes)
        selected = selected[:selected_rollouts]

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


class LargeDiscreteDynamicsDataset:
    """Manifest-indexed samples for the four supported discrete dynamics."""

    def __init__(
        self,
        split: str,
        data_root: Path,
        support_observation_budget: int = 1000,
        query_observation_budget: int = 1000,
        source_num_nodes_filter: int | None = None,
    ) -> None:
        for name, budget in (
            ("support_observation_budget", support_observation_budget),
            ("query_observation_budget", query_observation_budget),
        ):
            if not isinstance(budget, int) or not 0 < budget <= MAX_OBSERVATION_BUDGET:
                raise ValueError(
                    f"{name} must be an integer in [1, {MAX_OBSERVATION_BUDGET}]"
                )
        if source_num_nodes_filter is not None and (
            not isinstance(source_num_nodes_filter, int)
            or source_num_nodes_filter < 2
        ):
            raise ValueError("source_num_nodes_filter must be at least 2")

        self.data_root = Path(data_root).resolve()
        self.split = split
        self.support_observation_budget = support_observation_budget
        self.query_observation_budget = query_observation_budget
        self.source_num_nodes_filter = source_num_nodes_filter

        manifest_path = self.data_root / "manifests" / "iid_all_families.json"
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if split not in manifest or not isinstance(manifest[split], list):
            raise KeyError(f"manifest does not contain list split {split!r}")

        graph_records: list[tuple[str, int, int, str]] = []
        num_steps_values: set[int] = set()
        for relative_path in manifest[split]:
            if not isinstance(relative_path, str):
                raise TypeError("manifest graph paths must be strings")
            graph_path = self.data_root / relative_path
            with np.load(graph_path, allow_pickle=False) as data:
                for field in (
                    "num_nodes",
                    "source_num_nodes",
                    "num_steps",
                    "graph_family",
                ):
                    if field not in data:
                        raise KeyError(f"missing required NPZ field: {field}")
                num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
                source_num_nodes = _scalar_int(
                    data["source_num_nodes"],
                    "source_num_nodes",
                )
                num_steps = _scalar_int(data["num_steps"], "num_steps")
                graph_family = _scalar_string(data["graph_family"], "graph_family")
            if source_num_nodes < num_nodes or num_nodes < 2:
                raise ValueError(
                    f"source_num_nodes must be >= num_nodes >= 2: {relative_path}"
                )
            if (
                source_num_nodes_filter is not None
                and source_num_nodes != source_num_nodes_filter
            ):
                continue
            _selected_rollout_count(support_observation_budget, num_steps)
            _selected_rollout_count(query_observation_budget, num_steps)
            graph_records.append(
                (relative_path, num_nodes, source_num_nodes, graph_family)
            )
            num_steps_values.add(num_steps)

        if not graph_records:
            raise ValueError(
                f"split {split!r} contains no graphs matching "
                f"source_num_nodes={source_num_nodes_filter}"
            )
        if len(num_steps_values) != 1:
            raise ValueError("all retained graphs must share one num_steps value")

        self.samples = [
            (relative_path, dynamics, source_num_nodes, num_nodes, graph_family)
            for relative_path, num_nodes, source_num_nodes, graph_family in graph_records
            for dynamics in DYNAMICS_FIELDS
        ]
        self.graph_count = len(graph_records)
        self.num_steps_per_rollout = num_steps_values.pop()
        self.selected_support_rollouts = _selected_rollout_count(
            support_observation_budget,
            self.num_steps_per_rollout,
        )
        self.selected_query_rollouts = _selected_rollout_count(
            query_observation_budget,
            self.num_steps_per_rollout,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _record(self, sample_index: int) -> tuple[str, str, int, int, str]:
        if not isinstance(sample_index, int):
            raise TypeError("sample_index must be an integer")
        try:
            return self.samples[sample_index]
        except IndexError as error:
            raise IndexError(f"sample_index out of range: {sample_index}") from error

    def _load_pool(self, sample_index: int, pool: str) -> torch.Tensor:
        relative_path, dynamics, _, expected_num_nodes, _ = self._record(
            sample_index
        )
        graph_path = self.data_root / relative_path
        with np.load(graph_path, allow_pickle=False) as data:
            num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
            if num_nodes != expected_num_nodes:
                raise ValueError("num_nodes changed after dataset indexing")
            _validate_disjoint_pools(data, dynamics)
            observation_budget = (
                self.support_observation_budget
                if pool == "support"
                else self.query_observation_budget
            )
            trajectories = _extract_pool_rollouts(
                data,
                dynamics,
                pool,
                num_nodes,
                observation_budget,
            )
        return torch.from_numpy(trajectories)

    def load_support_x(self, sample_index: int) -> torch.Tensor:
        """Load only the frozen-initializer support trajectories [R, N, T, 1]."""
        return self._load_pool(sample_index, "support")

    def load_query_x(self, sample_index: int) -> torch.Tensor:
        """Load only the dynamics-prediction query trajectories [R, N, T, 1]."""
        return self._load_pool(sample_index, "query")

    def load_adjacency(self, sample_index: int) -> torch.Tensor:
        """Load the binary ground-truth adjacency [N, N]."""
        relative_path, _, _, expected_num_nodes, _ = self._record(sample_index)
        graph_path = self.data_root / relative_path
        with np.load(graph_path, allow_pickle=False) as data:
            num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
            adjacency = np.asarray(data["adjacency"])
        _validate_adjacency(adjacency, num_nodes, expected_num_nodes)
        return torch.from_numpy(adjacency.astype(np.float32))

    def sample_metadata(self, sample_index: int) -> dict[str, int | str]:
        """Return plain identifying metadata without loading trajectory arrays."""
        (
            relative_path,
            dynamics,
            source_num_nodes,
            num_nodes,
            graph_family,
        ) = self._record(sample_index)
        return {
            "sample_index": sample_index,
            "relative_path": relative_path,
            "dynamics": dynamics,
            "source_num_nodes": source_num_nodes,
            "num_nodes": num_nodes,
            "graph_family": graph_family,
        }
