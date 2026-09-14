"""Continuous large-graph trajectories for blind structural refinement."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from data_loading.structural_continuous import (
    DYNAMICS_CHANNELS,
    DYNAMICS_FIELDS,
    MAX_OBSERVATION_BUDGET,
    _extract_pool_rollouts,
    _selected_rollout_count,
    _validate_adjacency,
)


DATASET_VERSION = "large_continuous_v1"


def _scalar_string(value: np.ndarray, field: str) -> str:
    scalar = np.asarray(value)
    if scalar.shape != ():
        raise ValueError(f"{field} must be a scalar")
    result = str(scalar.item())
    if not result:
        raise ValueError(f"{field} must not be empty")
    return result


def _scalar_int64(value: np.ndarray, field: str) -> int:
    scalar = np.asarray(value)
    if scalar.dtype != np.int64 or scalar.shape != ():
        raise ValueError(f"{field} must be a scalar int64")
    return int(scalar.item())


def _scalar_float64(value: np.ndarray, field: str) -> float:
    scalar = np.asarray(value)
    if scalar.dtype != np.float64 or scalar.shape != ():
        raise ValueError(f"{field} must be a scalar float64")
    return float(scalar.item())


class LargeGraphContinuousDataset:
    """Manifest-indexed continuous graph/dynamics samples."""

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
            if (
                not isinstance(budget, int)
                or isinstance(budget, bool)
                or not 0 < budget <= MAX_OBSERVATION_BUDGET
            ):
                raise ValueError(
                    f"{name} must be an integer in [1, "
                    f"{MAX_OBSERVATION_BUDGET}]"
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
        manifest_paths = manifest[split]
        if len(manifest_paths) != len(set(manifest_paths)):
            raise ValueError(f"manifest split {split!r} contains duplicate paths")

        graph_records: list[dict[str, float | int | str]] = []
        num_steps_values: set[int] = set()
        for relative_path in manifest_paths:
            if not isinstance(relative_path, str):
                raise TypeError("manifest graph paths must be strings")
            if "\\" in relative_path or Path(relative_path).is_absolute():
                raise ValueError("manifest graph paths must be relative POSIX paths")
            graph_path = self.data_root / relative_path
            with np.load(graph_path, allow_pickle=False) as data:
                required_fields = (
                    "dataset_version",
                    "dataset_seed",
                    "split",
                    "num_nodes",
                    "source_num_nodes",
                    "num_steps",
                    "graph_family",
                    "target_mean_degree",
                    "graph_seed",
                    "permutation_seed",
                    "pair_id",
                    "replicate_id",
                    "actual_num_edges",
                    "actual_mean_degree",
                    "edge_density",
                    "degree_variance",
                    "maximum_degree",
                    "spring_trajectory_seed",
                    "mmk_trajectory_seed",
                    "kuramoto_parameter_seed",
                    "kuramoto_trajectory_seed",
                    "cml_trajectory_seed",
                )
                for field in required_fields:
                    if field not in data:
                        raise KeyError(f"missing required NPZ field: {field}")
                dataset_version = _scalar_string(
                    data["dataset_version"], "dataset_version"
                )
                if dataset_version != DATASET_VERSION:
                    raise ValueError(
                        f"dataset_version must be {DATASET_VERSION!r}: "
                        f"{relative_path}"
                    )
                stored_split = _scalar_string(data["split"], "split")
                if stored_split != split:
                    raise ValueError(
                        f"stored split does not match manifest: {relative_path}"
                    )
                num_nodes = _scalar_int64(data["num_nodes"], "num_nodes")
                source_num_nodes = _scalar_int64(
                    data["source_num_nodes"], "source_num_nodes"
                )
                num_steps = _scalar_int64(data["num_steps"], "num_steps")
                record: dict[str, float | int | str] = {
                    "relative_path": relative_path,
                    "dataset_version": dataset_version,
                    "dataset_seed": _scalar_int64(
                        data["dataset_seed"], "dataset_seed"
                    ),
                    "split": stored_split,
                    "graph_family": _scalar_string(
                        data["graph_family"], "graph_family"
                    ),
                    "source_num_nodes": source_num_nodes,
                    "num_nodes": num_nodes,
                    "target_mean_degree": _scalar_int64(
                        data["target_mean_degree"], "target_mean_degree"
                    ),
                    "graph_seed": _scalar_int64(data["graph_seed"], "graph_seed"),
                    "permutation_seed": _scalar_int64(
                        data["permutation_seed"], "permutation_seed"
                    ),
                    "pair_id": _scalar_int64(data["pair_id"], "pair_id"),
                    "replicate_id": _scalar_int64(
                        data["replicate_id"], "replicate_id"
                    ),
                    "actual_num_edges": _scalar_int64(
                        data["actual_num_edges"], "actual_num_edges"
                    ),
                    "actual_mean_degree": _scalar_float64(
                        data["actual_mean_degree"], "actual_mean_degree"
                    ),
                    "edge_density": _scalar_float64(
                        data["edge_density"], "edge_density"
                    ),
                    "degree_variance": _scalar_float64(
                        data["degree_variance"], "degree_variance"
                    ),
                    "maximum_degree": _scalar_int64(
                        data["maximum_degree"], "maximum_degree"
                    ),
                    "kuramoto_parameter_seed": _scalar_int64(
                        data["kuramoto_parameter_seed"],
                        "kuramoto_parameter_seed",
                    ),
                }
                trajectory_seeds = {
                    dynamics: _scalar_int64(
                        data[f"{dynamics}_trajectory_seed"],
                        f"{dynamics}_trajectory_seed",
                    )
                    for dynamics in DYNAMICS_FIELDS
                }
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
                {
                    **record,
                    **{
                        f"{dynamics}_trajectory_seed": seed
                        for dynamics, seed in trajectory_seeds.items()
                    },
                }
            )
            num_steps_values.add(num_steps)

        if not graph_records:
            raise ValueError(
                f"split {split!r} contains no graphs matching "
                f"source_num_nodes={source_num_nodes_filter}"
            )
        if len(num_steps_values) != 1:
            raise ValueError("all retained graphs must share one num_steps value")

        self.samples: list[dict[str, float | int | str]] = []
        for graph_record in graph_records:
            for dynamics in DYNAMICS_FIELDS:
                self.samples.append(
                    {
                        "sample_index": len(self.samples),
                        **{
                            field: value
                            for field, value in graph_record.items()
                            if not field.endswith("_trajectory_seed")
                        },
                        "dynamics": dynamics,
                        "num_channels": DYNAMICS_CHANNELS[dynamics],
                        "dynamics_trajectory_seed": graph_record[
                            f"{dynamics}_trajectory_seed"
                        ],
                    }
                )
        self.graph_count = len(graph_records)
        self.num_steps_per_rollout = num_steps_values.pop()
        self.selected_support_rollouts = _selected_rollout_count(
            support_observation_budget, self.num_steps_per_rollout
        )
        self.selected_query_rollouts = _selected_rollout_count(
            query_observation_budget, self.num_steps_per_rollout
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _record(self, sample_index: int) -> dict[str, float | int | str]:
        if not isinstance(sample_index, int):
            raise TypeError("sample_index must be an integer")
        if sample_index < 0 or sample_index >= len(self.samples):
            raise IndexError(f"sample_index out of range: {sample_index}")
        return self.samples[sample_index]

    def _load_pool(self, sample_index: int, pool: str) -> torch.Tensor:
        record = self._record(sample_index)
        relative_path = str(record["relative_path"])
        dynamics = str(record["dynamics"])
        expected_num_nodes = int(record["num_nodes"])
        observation_budget = (
            self.support_observation_budget
            if pool == "support"
            else self.query_observation_budget
        )
        with np.load(
            self.data_root / relative_path, allow_pickle=False
        ) as data:
            num_nodes = _scalar_int64(data["num_nodes"], "num_nodes")
            if num_nodes != expected_num_nodes:
                raise ValueError("num_nodes changed after dataset indexing")
            trajectories = _extract_pool_rollouts(
                data,
                dynamics,
                pool,
                num_nodes,
                observation_budget,
            )
        return torch.from_numpy(trajectories)

    def load_support_x(self, sample_index: int) -> torch.Tensor:
        """Load normalized support deltas as [R, N, T, 4]."""
        return self._load_pool(sample_index, "support")

    def load_query_x(self, sample_index: int) -> torch.Tensor:
        """Load normalized query deltas as [R, N, T, 4]."""
        return self._load_pool(sample_index, "query")

    def load_query_dynamics(
        self, sample_index: int
    ) -> dict[str, torch.Tensor]:
        """Load support-normalized query states and next-delta targets."""
        record = self._record(sample_index)
        relative_path = str(record["relative_path"])
        dynamics = str(record["dynamics"])
        expected_num_nodes = int(record["num_nodes"])
        expected_channels = int(record["num_channels"])
        states_key = f"{dynamics}_states"
        support_indices_key = f"{dynamics}_support_indices"
        query_indices_key = f"{dynamics}_query_indices"

        with np.load(
            self.data_root / relative_path, allow_pickle=False
        ) as data:
            num_nodes = _scalar_int64(data["num_nodes"], "num_nodes")
            if num_nodes != expected_num_nodes:
                raise ValueError("num_nodes changed after dataset indexing")
            for key in (states_key, support_indices_key, query_indices_key):
                if key not in data:
                    raise KeyError(f"missing required NPZ field: {key}")

            states = np.asarray(data[states_key])
            support_indices = np.asarray(data[support_indices_key])
            query_indices = np.asarray(data[query_indices_key])
            if states.dtype != np.float32 or states.ndim != 4:
                raise ValueError(
                    f"{dynamics} states must have dtype float32 and shape "
                    "[R, T, N, C]"
                )
            expected_state_shape = (
                self.num_steps_per_rollout + 1,
                num_nodes,
                expected_channels,
            )
            if states.shape[1:] != expected_state_shape:
                raise ValueError(
                    f"{dynamics} states shape is inconsistent with steps, "
                    "nodes, or channels"
                )
            if (
                support_indices.dtype != np.int64
                or query_indices.dtype != np.int64
                or support_indices.ndim != 1
                or query_indices.ndim != 1
            ):
                raise ValueError(
                    "support/query indices must be one-dimensional int64 arrays"
                )
            if np.intersect1d(support_indices, query_indices).size:
                raise ValueError(f"{dynamics} support and query pools overlap")
            if support_indices.size < self.selected_support_rollouts:
                raise ValueError("support pool is smaller than observation budget")
            if query_indices.size < self.selected_query_rollouts:
                raise ValueError("query pool is smaller than observation budget")
            if (
                np.any(support_indices < 0)
                or np.any(support_indices >= states.shape[0])
                or np.any(query_indices < 0)
                or np.any(query_indices >= states.shape[0])
            ):
                raise ValueError("support/query indices are out of range")

            support_raw = states[
                support_indices[: self.selected_support_rollouts]
            ]
            query_raw = states[query_indices[: self.selected_query_rollouts]]

        if not np.all(np.isfinite(support_raw)) or not np.all(
            np.isfinite(query_raw)
        ):
            raise ValueError(f"{dynamics} support/query states must be finite")

        raw_mean = np.mean(support_raw, axis=(0, 1, 2))
        raw_std = np.std(support_raw, axis=(0, 1, 2), ddof=0)
        raw_scale = np.maximum(raw_std, 1.0e-6)
        query_raw_z = (query_raw - raw_mean) / raw_scale

        support_delta = support_raw[:, 1:] - support_raw[:, :-1]
        delta_mean = np.mean(support_delta, axis=(0, 1, 2))
        delta_std = np.std(support_delta, axis=(0, 1, 2), ddof=0)
        delta_scale = np.maximum(delta_std, 1.0e-6)
        query_delta = query_raw[:, 1:] - query_raw[:, :-1]
        query_delta_z = (query_delta - delta_mean) / delta_scale

        current_state = np.zeros(
            (*query_raw_z[:, :-1].shape[:-1], 4), dtype=np.float32
        )
        target_delta = np.zeros(
            (*query_delta_z.shape[:-1], 4), dtype=np.float32
        )
        current_state[..., :expected_channels] = query_raw_z[:, :-1]
        target_delta[..., :expected_channels] = query_delta_z
        return {
            "state": torch.from_numpy(current_state),
            "target": torch.from_numpy(target_delta),
        }

    def load_adjacency(self, sample_index: int) -> torch.Tensor:
        """Load the ground-truth adjacency for reporting only."""
        record = self._record(sample_index)
        relative_path = str(record["relative_path"])
        expected_num_nodes = int(record["num_nodes"])
        with np.load(
            self.data_root / relative_path, allow_pickle=False
        ) as data:
            num_nodes = _scalar_int64(data["num_nodes"], "num_nodes")
            adjacency = np.asarray(data["adjacency"])
        _validate_adjacency(adjacency, num_nodes, expected_num_nodes)
        return torch.from_numpy(adjacency.astype(np.float32))

    def sample_metadata(
        self, sample_index: int
    ) -> dict[str, float | int | str]:
        return dict(self._record(sample_index))
