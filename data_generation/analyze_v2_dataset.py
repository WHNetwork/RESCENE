import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np


V2_ROOT = Path("data/v2")
GRAPH_BANK_DIR = V2_ROOT / "graph_bank"
MANIFEST_DIR = V2_ROOT / "manifests"
OUTPUT_DIR = Path("data/v2_analysis")

EXPECTED_GRAPH_FILES = 1038
EXPECTED_ROLLOUTS_PER_GRAPH = 96
EXPECTED_TOTAL_ROLLOUTS = 99648
EXPECTED_GRAPH_DYNAMICS_ROWS = EXPECTED_GRAPH_FILES * 4
NUM_STEPS = 10
GRAPH_FAMILIES = {"er", "ws", "ba"}
DYNAMICS = ("threshold", "voter", "sis", "ising")

TRAJECTORY_FIELDS = (
    "filepath",
    "graph_family",
    "source_num_nodes",
    "num_nodes",
    "target_mean_degree",
    "actual_mean_degree",
    "edge_density",
    "lcc_node_fraction",
    "dynamics",
    "condition_index",
    "rollout_index",
    "parameter_protocol",
    "parameter_value",
    "sis_beta",
    "sis_rho",
    "sis_beta_c",
    "ising_interaction_scale",
    "ising_coupling_strength",
    "ising_temperature",
    "ising_external_field",
    "initial_active_rate",
    "final_active_rate",
    "mean_active_rate",
    "node_change_rate",
    "changing_transition_fraction",
    "total_node_changes",
    "unique_state_count",
    "static_rollout",
    "final_all_zero",
    "final_all_one",
    "final_consensus",
    "stabilized_within_window",
    "stabilization_step",
    "persistent_consensus_step",
)

GRAPH_DYNAMICS_FIELDS = (
    "filepath",
    "graph_family",
    "source_num_nodes",
    "num_nodes",
    "target_mean_degree",
    "actual_mean_degree",
    "edge_density",
    "lcc_node_fraction",
    "dynamics",
    "rollout_count",
    "mean_node_change_rate",
    "mean_changing_transition_fraction",
    "mean_unique_state_count",
    "static_rollout_fraction",
    "final_zero_fraction",
    "final_one_fraction",
    "final_consensus_fraction",
    "stabilized_fraction",
    "persistent_consensus_fraction",
    "mean_stabilization_step_among_stabilized",
)

GROUP_FIELDS = (
    "graph_family",
    "source_num_nodes",
    "target_mean_degree",
    "dynamics",
    "parameter_protocol",
    "graph_count",
    "rollout_count",
    "mean_final_active_rate",
    "mean_node_change_rate",
    "mean_changing_transition_fraction",
    "mean_unique_state_count",
    "static_rollout_fraction",
    "final_zero_fraction",
    "final_one_fraction",
    "final_consensus_fraction",
    "stabilized_fraction",
    "persistent_consensus_fraction",
)

SOURCE_SIZE_FIELDS = (
    "source_num_nodes",
    "dynamics",
    "graph_count",
    "mean_final_num_nodes",
    "mean_lcc_node_fraction",
    "mean_actual_mean_degree",
    "mean_node_change_rate",
    "mean_changing_transition_fraction",
    "mean_unique_state_count",
    "static_rollout_fraction",
    "final_consensus_fraction",
    "stabilized_fraction",
    "persistent_consensus_fraction",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _scalar_int64(data, key: str) -> int:
    value = np.asarray(data[key])
    _require(value.dtype == np.int64 and value.ndim == 0, f"{key} must be scalar int64")
    return int(value)


def _scalar_float(data, key: str) -> float:
    value = np.asarray(data[key])
    _require(value.ndim == 0, f"{key} must be scalar")
    return float(value)


def _validate_binary_states(states: np.ndarray, shape: tuple[int, ...], key: str) -> None:
    _require(states.dtype == np.uint8, f"{key} must have dtype uint8")
    _require(states.shape == shape, f"{key} has shape {states.shape}, expected {shape}")
    _require(np.all(np.isin(states, [0, 1])), f"{key} must be binary")


def _stabilization_step(states: np.ndarray) -> int:
    for step in range(states.shape[0] - 1):
        if np.all(states[step:] == states[step]):
            return step
    return -1


def _persistent_consensus_step(states: np.ndarray) -> int:
    for step in range(states.shape[0] - 1):
        state = states[step]
        if (np.all(state == 0) or np.all(state == 1)) and np.all(
            states[step:] == state
        ):
            return step
    return -1


def _trajectory_statistics(states: np.ndarray) -> dict:
    changes = states[1:] != states[:-1]
    total_node_changes = int(np.sum(changes))
    final_all_zero = bool(np.all(states[-1] == 0))
    final_all_one = bool(np.all(states[-1] == 1))
    stabilization_step = _stabilization_step(states)
    persistent_consensus_step = _persistent_consensus_step(states)
    return {
        "initial_active_rate": float(np.mean(states[0])),
        "final_active_rate": float(np.mean(states[-1])),
        "mean_active_rate": float(np.mean(states)),
        "node_change_rate": float(np.mean(changes)),
        "changing_transition_fraction": float(np.mean(np.any(changes, axis=1))),
        "total_node_changes": total_node_changes,
        "unique_state_count": int(np.unique(states, axis=0).shape[0]),
        "static_rollout": total_node_changes == 0,
        "final_all_zero": final_all_zero,
        "final_all_one": final_all_one,
        "final_consensus": final_all_zero or final_all_one,
        "stabilized_within_window": stabilization_step >= 0,
        "stabilization_step": stabilization_step,
        "persistent_consensus_step": persistent_consensus_step,
    }


def _new_accumulator() -> dict:
    return {
        "rollout_count": 0,
        "graph_values": {},
        "final_active_rate": 0.0,
        "node_change_rate": 0.0,
        "changing_transition_fraction": 0.0,
        "unique_state_count": 0.0,
        "static_rollout": 0.0,
        "final_all_zero": 0.0,
        "final_all_one": 0.0,
        "final_consensus": 0.0,
        "stabilized": 0.0,
        "persistent_consensus": 0.0,
        "stabilization_step_sum": 0.0,
    }


def _update_accumulator(accumulator: dict, row: dict) -> None:
    accumulator["rollout_count"] += 1
    accumulator["graph_values"][row["filepath"]] = (
        row["num_nodes"],
        row["lcc_node_fraction"],
        row["actual_mean_degree"],
    )
    for key in (
        "final_active_rate",
        "node_change_rate",
        "changing_transition_fraction",
        "unique_state_count",
        "static_rollout",
        "final_all_zero",
        "final_all_one",
        "final_consensus",
    ):
        accumulator[key] += float(row[key])
    stabilized = row["stabilization_step"] >= 0
    persistent = row["persistent_consensus_step"] >= 0
    accumulator["stabilized"] += float(stabilized)
    accumulator["persistent_consensus"] += float(persistent)
    if stabilized:
        accumulator["stabilization_step_sum"] += row["stabilization_step"]


def _accumulator_metrics(accumulator: dict) -> dict:
    count = accumulator["rollout_count"]
    _require(count > 0, "Cannot summarize an empty trajectory group")
    stabilized_count = accumulator["stabilized"]
    return {
        "graph_count": len(accumulator["graph_values"]),
        "rollout_count": count,
        "mean_final_active_rate": accumulator["final_active_rate"] / count,
        "mean_node_change_rate": accumulator["node_change_rate"] / count,
        "mean_changing_transition_fraction": (
            accumulator["changing_transition_fraction"] / count
        ),
        "mean_unique_state_count": accumulator["unique_state_count"] / count,
        "static_rollout_fraction": accumulator["static_rollout"] / count,
        "final_zero_fraction": accumulator["final_all_zero"] / count,
        "final_one_fraction": accumulator["final_all_one"] / count,
        "final_consensus_fraction": accumulator["final_consensus"] / count,
        "stabilized_fraction": stabilized_count / count,
        "persistent_consensus_fraction": (
            accumulator["persistent_consensus"] / count
        ),
        "mean_stabilization_step_among_stabilized": (
            accumulator["stabilization_step_sum"] / stabilized_count
            if stabilized_count > 0
            else float("nan")
        ),
    }


def _graph_values_mean(accumulator: dict, position: int) -> float:
    values = [value[position] for value in accumulator["graph_values"].values()]
    return float(np.mean(values))


def _write_csv(filepath: Path, fieldnames: tuple[str, ...], rows: list[dict]) -> None:
    with open(filepath, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _manifest_counts(graph_paths: set[str]) -> dict:
    manifest_counts = {}
    split_names = (
        "train",
        "validation",
        "test_iid",
        "test_family_ood",
        "test_scale_ood",
        "test_joint_ood",
    )
    manifest_names = (
        "iid_all_families.json",
        "holdout_er.json",
        "holdout_ws.json",
        "holdout_ba.json",
        "observation_protocol.json",
    )
    for manifest_name in manifest_names:
        manifest_path = MANIFEST_DIR / manifest_name
        with open(manifest_path, "r", encoding="utf-8") as stream:
            manifest = json.load(stream)
        if manifest_name == "observation_protocol.json":
            manifest_counts[manifest_name] = {"protocol_fields": len(manifest)}
            continue

        seen_paths = set()
        counts = {}
        for split_name in split_names:
            if split_name not in manifest:
                continue
            paths = manifest[split_name]
            _require(
                len(paths) == len(set(paths)),
                f"{manifest_name}:{split_name} contains duplicate paths",
            )
            unknown_paths = set(paths) - graph_paths
            _require(
                not unknown_paths,
                f"{manifest_name}:{split_name} references unknown graph paths",
            )
            overlap = seen_paths.intersection(paths)
            _require(
                not overlap,
                f"{manifest_name} has overlapping paths across splits",
            )
            seen_paths.update(paths)
            counts[split_name] = len(paths)
        manifest_counts[manifest_name] = counts
    return manifest_counts


def analyze_v2_dataset() -> None:
    graph_files = sorted(GRAPH_BANK_DIR.rglob("*.npz"))
    _require(
        len(graph_files) == EXPECTED_GRAPH_FILES,
        f"Expected {EXPECTED_GRAPH_FILES} graph files, got {len(graph_files)}",
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    trajectory_path = OUTPUT_DIR / "trajectory_metrics.csv"
    graph_dynamics_path = OUTPUT_DIR / "graph_dynamics_summary.csv"
    group_accumulators = defaultdict(_new_accumulator)
    source_accumulators = defaultdict(_new_accumulator)
    dynamics_accumulators = defaultdict(_new_accumulator)
    protocol_accumulators = defaultdict(_new_accumulator)

    graph_family_counts = Counter()
    source_size_counts = Counter()
    trajectory_counts_by_dynamics = Counter()
    final_num_nodes_values = []
    lcc_node_fraction_values = []
    isomorphism_class_ids = set()
    exact_adjacencies = set()
    graph_paths = set()
    total_rollouts = 0
    graph_dynamics_rows_written = 0

    with open(trajectory_path, "w", newline="", encoding="utf-8") as trajectory_stream, open(
        graph_dynamics_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as graph_dynamics_stream:
        trajectory_writer = csv.DictWriter(
            trajectory_stream,
            fieldnames=TRAJECTORY_FIELDS,
        )
        graph_dynamics_writer = csv.DictWriter(
            graph_dynamics_stream,
            fieldnames=GRAPH_DYNAMICS_FIELDS,
        )
        trajectory_writer.writeheader()
        graph_dynamics_writer.writeheader()

        for graph_index, filepath in enumerate(graph_files, start=1):
            relative_filepath = filepath.relative_to(V2_ROOT).as_posix()
            with np.load(filepath, allow_pickle=False) as data:
                for key in data.files:
                    _require(
                        np.asarray(data[key]).dtype != object,
                        f"{relative_filepath}:{key} has object dtype",
                    )

                adjacency = np.asarray(data["adjacency"])
                source_num_nodes = _scalar_int64(data, "source_num_nodes")
                num_nodes = _scalar_int64(data, "num_nodes")
                lcc_num_nodes = _scalar_int64(data, "lcc_num_nodes")
                graph_family = str(np.asarray(data["graph_family"]).item())
                target_mean_degree = int(data["target_mean_degree"])
                lcc_node_fraction = _scalar_float(data, "lcc_node_fraction")
                actual_mean_degree = _scalar_float(data, "actual_mean_degree")
                edge_density = _scalar_float(data, "edge_density")

                _require(adjacency.dtype == np.uint8, "adjacency must be uint8")
                _require(
                    adjacency.shape == (num_nodes, num_nodes),
                    f"{relative_filepath}: invalid adjacency shape",
                )
                _require(np.all(np.isin(adjacency, [0, 1])), "adjacency must be binary")
                _require(np.array_equal(adjacency, adjacency.T), "adjacency must be symmetric")
                _require(np.all(np.diag(adjacency) == 0), "adjacency diagonal must be zero")
                graph = nx.from_numpy_array(adjacency)
                _require(nx.is_connected(graph), "final adjacency must be connected")
                _require(len(list(nx.isolates(graph))) == 0, "final graph has isolates")

                _require(source_num_nodes >= num_nodes >= 2, "invalid source/final node sizes")
                _require(lcc_num_nodes == num_nodes, "lcc_num_nodes must equal num_nodes")
                _require(
                    np.isclose(lcc_node_fraction, num_nodes / source_num_nodes),
                    "invalid lcc_node_fraction",
                )
                lcc_source_nodes = np.asarray(data["lcc_source_nodes"])
                _require(
                    lcc_source_nodes.dtype == np.int64 and lcc_source_nodes.ndim == 1,
                    "lcc_source_nodes must be one-dimensional int64",
                )
                _require(lcc_source_nodes.size == num_nodes, "invalid lcc_source_nodes length")
                _require(np.unique(lcc_source_nodes).size == num_nodes, "duplicate LCC nodes")
                _require(
                    np.all((lcc_source_nodes >= 0) & (lcc_source_nodes < source_num_nodes)),
                    "lcc_source_nodes out of range",
                )
                _require(
                    lcc_source_nodes.size < 2 or np.all(np.diff(lcc_source_nodes) > 0),
                    "lcc_source_nodes must be strictly increasing",
                )

                node_permutation = np.asarray(data["node_permutation"])
                _require(
                    node_permutation.dtype == np.int64 and node_permutation.ndim == 1,
                    "node_permutation must be one-dimensional int64",
                )
                _require(node_permutation.size == num_nodes, "invalid permutation length")
                _require(
                    np.array_equal(np.sort(node_permutation), np.arange(num_nodes)),
                    "node_permutation is not a complete permutation",
                )

                actual_num_edges = graph.number_of_edges()
                degrees = np.asarray([degree for _, degree in graph.degree()], dtype=np.float64)
                recomputed_mean_degree = 2.0 * actual_num_edges / num_nodes
                recomputed_density = 2.0 * actual_num_edges / (
                    num_nodes * (num_nodes - 1)
                )
                _require(int(data["actual_num_edges"]) == actual_num_edges, "edge count mismatch")
                _require(np.isclose(actual_mean_degree, recomputed_mean_degree), "mean degree mismatch")
                _require(np.isclose(edge_density, recomputed_density), "edge density mismatch")
                _require(
                    np.isclose(float(data["degree_variance"]), np.var(degrees)),
                    "degree variance mismatch",
                )
                _require(int(data["maximum_degree"]) == int(np.max(degrees)), "maximum degree mismatch")

                _require(graph_family in GRAPH_FAMILIES, "invalid graph_family")
                _require(
                    target_mean_degree > 0 and target_mean_degree % 2 == 0,
                    "target_mean_degree must be positive and even",
                )
                _require(int(data["num_steps"]) == NUM_STEPS, "num_steps must equal 10")
                isomorphism_class_value = np.asarray(data["isomorphism_class_id"])
                _require(
                    isomorphism_class_value.dtype == np.int64
                    and isomorphism_class_value.ndim == 0
                    and int(isomorphism_class_value) >= 0,
                    "isomorphism_class_id must be non-negative scalar int64",
                )

                threshold_states = np.asarray(data["threshold_states"])
                voter_states = np.asarray(data["voter_states"])
                sis_states = np.asarray(data["sis_states"])
                ising_states = np.asarray(data["ising_states"])
                _validate_binary_states(
                    threshold_states,
                    (3, 8, 11, num_nodes),
                    "threshold_states",
                )
                _validate_binary_states(voter_states, (24, 11, num_nodes), "voter_states")
                _validate_binary_states(sis_states, (6, 4, 11, num_nodes), "sis_states")
                _validate_binary_states(ising_states, (6, 4, 11, num_nodes), "ising_states")

                threshold_values = np.asarray(data["threshold_values"], dtype=np.float64)
                sis_protocols = np.asarray(data["sis_parameter_protocol"])
                sis_betas = np.asarray(data["sis_infection_probabilities"], dtype=np.float64)
                sis_rhos = np.asarray(data["sis_rhos"], dtype=np.float64)
                sis_beta_c = float(data["sis_beta_c"])
                ising_protocols = np.asarray(data["ising_parameter_protocol"])
                ising_scales = np.asarray(data["ising_interaction_scales"], dtype=np.float64)
                ising_couplings = np.asarray(data["ising_coupling_strengths"], dtype=np.float64)
                ising_temperatures = np.asarray(data["ising_temperatures"], dtype=np.float64)
                ising_fields = np.asarray(data["ising_external_fields"], dtype=np.float64)
                _require(threshold_values.shape == (3,), "threshold_values must have shape (3,)")
                for key, values in (
                    ("sis_parameter_protocol", sis_protocols),
                    ("sis_infection_probabilities", sis_betas),
                    ("sis_rhos", sis_rhos),
                    ("ising_parameter_protocol", ising_protocols),
                    ("ising_interaction_scales", ising_scales),
                    ("ising_coupling_strengths", ising_couplings),
                    ("ising_temperatures", ising_temperatures),
                    ("ising_external_fields", ising_fields),
                ):
                    _require(values.shape == (6,), f"{key} must have shape (6,)")

                graph_common = {
                    "filepath": relative_filepath,
                    "graph_family": graph_family,
                    "source_num_nodes": source_num_nodes,
                    "num_nodes": num_nodes,
                    "target_mean_degree": target_mean_degree,
                    "actual_mean_degree": actual_mean_degree,
                    "edge_density": edge_density,
                    "lcc_node_fraction": lcc_node_fraction,
                }
                dynamics_rows = {dynamics: [] for dynamics in DYNAMICS}

                for condition_index in range(3):
                    for rollout_index in range(8):
                        row = {
                            **graph_common,
                            "dynamics": "threshold",
                            "condition_index": condition_index,
                            "rollout_index": rollout_index,
                            "parameter_protocol": "threshold",
                            "parameter_value": float(threshold_values[condition_index]),
                            "sis_beta": float("nan"),
                            "sis_rho": float("nan"),
                            "sis_beta_c": float("nan"),
                            "ising_interaction_scale": float("nan"),
                            "ising_coupling_strength": float("nan"),
                            "ising_temperature": float("nan"),
                            "ising_external_field": float("nan"),
                            **_trajectory_statistics(
                                threshold_states[condition_index, rollout_index]
                            ),
                        }
                        dynamics_rows["threshold"].append(row)

                for rollout_index in range(24):
                    row = {
                        **graph_common,
                        "dynamics": "voter",
                        "condition_index": -1,
                        "rollout_index": rollout_index,
                        "parameter_protocol": "none",
                        "parameter_value": float("nan"),
                        "sis_beta": float("nan"),
                        "sis_rho": float("nan"),
                        "sis_beta_c": float("nan"),
                        "ising_interaction_scale": float("nan"),
                        "ising_coupling_strength": float("nan"),
                        "ising_temperature": float("nan"),
                        "ising_external_field": float("nan"),
                        **_trajectory_statistics(voter_states[rollout_index]),
                    }
                    dynamics_rows["voter"].append(row)

                for condition_index in range(6):
                    protocol = str(sis_protocols[condition_index])
                    _require(protocol in {"normalized", "independent"}, "invalid SIS protocol")
                    for rollout_index in range(4):
                        row = {
                            **graph_common,
                            "dynamics": "sis",
                            "condition_index": condition_index,
                            "rollout_index": rollout_index,
                            "parameter_protocol": protocol,
                            "parameter_value": float("nan"),
                            "sis_beta": float(sis_betas[condition_index]),
                            "sis_rho": float(sis_rhos[condition_index]),
                            "sis_beta_c": sis_beta_c,
                            "ising_interaction_scale": float("nan"),
                            "ising_coupling_strength": float("nan"),
                            "ising_temperature": float("nan"),
                            "ising_external_field": float("nan"),
                            **_trajectory_statistics(
                                sis_states[condition_index, rollout_index]
                            ),
                        }
                        dynamics_rows["sis"].append(row)

                for condition_index in range(6):
                    protocol = str(ising_protocols[condition_index])
                    _require(protocol in {"normalized", "independent"}, "invalid Ising protocol")
                    for rollout_index in range(4):
                        row = {
                            **graph_common,
                            "dynamics": "ising",
                            "condition_index": condition_index,
                            "rollout_index": rollout_index,
                            "parameter_protocol": protocol,
                            "parameter_value": float("nan"),
                            "sis_beta": float("nan"),
                            "sis_rho": float("nan"),
                            "sis_beta_c": float("nan"),
                            "ising_interaction_scale": float(
                                ising_scales[condition_index]
                            ),
                            "ising_coupling_strength": float(
                                ising_couplings[condition_index]
                            ),
                            "ising_temperature": float(
                                ising_temperatures[condition_index]
                            ),
                            "ising_external_field": float(ising_fields[condition_index]),
                            **_trajectory_statistics(
                                ising_states[condition_index, rollout_index]
                            ),
                        }
                        dynamics_rows["ising"].append(row)

                graph_rollout_count = sum(len(rows) for rows in dynamics_rows.values())
                _require(
                    graph_rollout_count == EXPECTED_ROLLOUTS_PER_GRAPH,
                    f"{relative_filepath}: expected 96 rollouts",
                )
                for dynamics, rows in dynamics_rows.items():
                    _require(len(rows) == 24, f"{relative_filepath}:{dynamics} must have 24 rollouts")
                    local_accumulator = _new_accumulator()
                    for row in rows:
                        trajectory_writer.writerow(row)
                        _update_accumulator(local_accumulator, row)
                        _update_accumulator(
                            group_accumulators[
                                (
                                    graph_family,
                                    source_num_nodes,
                                    target_mean_degree,
                                    dynamics,
                                    row["parameter_protocol"],
                                )
                            ],
                            row,
                        )
                        _update_accumulator(
                            source_accumulators[(source_num_nodes, dynamics)],
                            row,
                        )
                        _update_accumulator(dynamics_accumulators[dynamics], row)
                        if dynamics in {"sis", "ising"}:
                            _update_accumulator(
                                protocol_accumulators[
                                    (dynamics, row["parameter_protocol"])
                                ],
                                row,
                            )

                    local_summary = _accumulator_metrics(local_accumulator)
                    graph_dynamics_writer.writerow(
                        {
                            **graph_common,
                            "dynamics": dynamics,
                            "rollout_count": local_summary["rollout_count"],
                            "mean_node_change_rate": local_summary[
                                "mean_node_change_rate"
                            ],
                            "mean_changing_transition_fraction": local_summary[
                                "mean_changing_transition_fraction"
                            ],
                            "mean_unique_state_count": local_summary[
                                "mean_unique_state_count"
                            ],
                            "static_rollout_fraction": local_summary[
                                "static_rollout_fraction"
                            ],
                            "final_zero_fraction": local_summary["final_zero_fraction"],
                            "final_one_fraction": local_summary["final_one_fraction"],
                            "final_consensus_fraction": local_summary[
                                "final_consensus_fraction"
                            ],
                            "stabilized_fraction": local_summary["stabilized_fraction"],
                            "persistent_consensus_fraction": local_summary[
                                "persistent_consensus_fraction"
                            ],
                            "mean_stabilization_step_among_stabilized": local_summary[
                                "mean_stabilization_step_among_stabilized"
                            ],
                        }
                    )
                    graph_dynamics_rows_written += 1

                isomorphism_class_id = int(isomorphism_class_value)
                _require(
                    isomorphism_class_id not in isomorphism_class_ids,
                    "Duplicate isomorphism_class_id detected",
                )
                adjacency_key = (num_nodes, adjacency.tobytes())
                _require(
                    adjacency_key not in exact_adjacencies,
                    "Exact duplicate final adjacency detected",
                )
                isomorphism_class_ids.add(isomorphism_class_id)
                exact_adjacencies.add(adjacency_key)
                graph_paths.add(relative_filepath)
                graph_family_counts[graph_family] += 1
                source_size_counts[source_num_nodes] += 1
                final_num_nodes_values.append(num_nodes)
                lcc_node_fraction_values.append(lcc_node_fraction)
                total_rollouts += graph_rollout_count
                for dynamics in DYNAMICS:
                    trajectory_counts_by_dynamics[dynamics] += len(
                        dynamics_rows[dynamics]
                    )

            if graph_index % 50 == 0 or graph_index == EXPECTED_GRAPH_FILES:
                print(f"Analyzed {graph_index} / {EXPECTED_GRAPH_FILES} graphs")

    _require(total_rollouts == EXPECTED_TOTAL_ROLLOUTS, "Unexpected total rollout count")
    _require(
        graph_dynamics_rows_written == EXPECTED_GRAPH_DYNAMICS_ROWS,
        "Unexpected graph-dynamics summary row count",
    )
    _require(
        len(isomorphism_class_ids) == EXPECTED_GRAPH_FILES,
        "Isomorphism class IDs are not globally unique",
    )
    _require(
        len(exact_adjacencies) == EXPECTED_GRAPH_FILES,
        "Exact duplicate adjacency detected",
    )

    group_rows = []
    for key in sorted(group_accumulators):
        graph_family, source_num_nodes, target_mean_degree, dynamics, protocol = key
        metrics = _accumulator_metrics(group_accumulators[key])
        group_rows.append(
            {
                "graph_family": graph_family,
                "source_num_nodes": source_num_nodes,
                "target_mean_degree": target_mean_degree,
                "dynamics": dynamics,
                "parameter_protocol": protocol,
                **{field: metrics[field] for field in GROUP_FIELDS[5:]},
            }
        )
    _write_csv(OUTPUT_DIR / "group_summary.csv", GROUP_FIELDS, group_rows)

    source_rows = []
    for key in sorted(source_accumulators):
        source_num_nodes, dynamics = key
        accumulator = source_accumulators[key]
        metrics = _accumulator_metrics(accumulator)
        source_rows.append(
            {
                "source_num_nodes": source_num_nodes,
                "dynamics": dynamics,
                "graph_count": metrics["graph_count"],
                "mean_final_num_nodes": _graph_values_mean(accumulator, 0),
                "mean_lcc_node_fraction": _graph_values_mean(accumulator, 1),
                "mean_actual_mean_degree": _graph_values_mean(accumulator, 2),
                "mean_node_change_rate": metrics["mean_node_change_rate"],
                "mean_changing_transition_fraction": metrics[
                    "mean_changing_transition_fraction"
                ],
                "mean_unique_state_count": metrics["mean_unique_state_count"],
                "static_rollout_fraction": metrics["static_rollout_fraction"],
                "final_consensus_fraction": metrics["final_consensus_fraction"],
                "stabilized_fraction": metrics["stabilized_fraction"],
                "persistent_consensus_fraction": metrics[
                    "persistent_consensus_fraction"
                ],
            }
        )
    _write_csv(
        OUTPUT_DIR / "source_size_summary.csv",
        SOURCE_SIZE_FIELDS,
        source_rows,
    )

    manifest_counts = _manifest_counts(graph_paths)
    main_summary_fields = (
        "rollout_count",
        "mean_node_change_rate",
        "mean_changing_transition_fraction",
        "static_rollout_fraction",
        "final_zero_fraction",
        "final_one_fraction",
        "final_consensus_fraction",
        "stabilized_fraction",
        "persistent_consensus_fraction",
        "mean_unique_state_count",
    )
    dynamics_overall_summary = {}
    for dynamics in DYNAMICS:
        metrics = _accumulator_metrics(dynamics_accumulators[dynamics])
        dynamics_overall_summary[dynamics] = {
            field: metrics[field] for field in main_summary_fields
        }

    parameter_protocol_summary = {"sis": {}, "ising": {}}
    for dynamics in ("sis", "ising"):
        for protocol in ("normalized", "independent"):
            metrics = _accumulator_metrics(
                protocol_accumulators[(dynamics, protocol)]
            )
            parameter_protocol_summary[dynamics][protocol] = {
                field: metrics[field] for field in main_summary_fields
            }

    summary = {
        "total_graph_files": len(graph_files),
        "total_rollouts": total_rollouts,
        "graph_family_counts": dict(sorted(graph_family_counts.items())),
        "source_size_counts": {
            str(key): value for key, value in sorted(source_size_counts.items())
        },
        "minimum_final_num_nodes": min(final_num_nodes_values),
        "maximum_final_num_nodes": max(final_num_nodes_values),
        "mean_lcc_node_fraction": float(np.mean(lcc_node_fraction_values)),
        "minimum_lcc_node_fraction": float(np.min(lcc_node_fraction_values)),
        "unique_isomorphism_class_count": len(isomorphism_class_ids),
        "exact_duplicate_adjacencies": 0,
        "trajectory_counts_by_dynamics": dict(
            sorted(trajectory_counts_by_dynamics.items())
        ),
        "dynamics_overall_summary": dynamics_overall_summary,
        "parameter_protocol_summary": parameter_protocol_summary,
        "manifest_counts": manifest_counts,
    }
    summary_path = OUTPUT_DIR / "dataset_analysis_summary.json"
    with open(summary_path, "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)

    print(f"Analysis outputs: {OUTPUT_DIR}")
    print(
        "Created trajectory_metrics.csv, graph_dynamics_summary.csv, "
        "group_summary.csv, source_size_summary.csv, "
        "dataset_analysis_summary.json"
    )


if __name__ == "__main__":
    analyze_v2_dataset()
