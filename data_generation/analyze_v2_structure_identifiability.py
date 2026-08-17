import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


GRAPH_BANK_DIR = Path("data/v2/graph_bank")
OUTPUT_DIR = Path("data/v2_identifiability")

EXPECTED_GRAPH_FILES = 1038
EXPECTED_RECORDS = 8304
DYNAMICS = ("threshold", "voter", "sis", "ising")
OBSERVATION_SETS = ("all", "support")

GRAPH_METRIC_FIELDS = (
    "filepath",
    "graph_family",
    "source_num_nodes",
    "num_nodes",
    "target_mean_degree",
    "actual_mean_degree",
    "edge_density",
    "lcc_node_fraction",
    "dynamics",
    "observation_set",
    "rollout_count",
    "transition_count",
    "pair_count",
    "edge_count",
    "nonedge_count",
    "roc_auc",
    "average_precision",
    "pr_lift",
    "mean_edge_score",
    "mean_nonedge_score",
    "score_gap",
    "zero_score_fraction",
)

GROUP_FIELDS = (
    "graph_family",
    "source_num_nodes",
    "target_mean_degree",
    "dynamics",
    "observation_set",
    "graph_count",
    "mean_final_num_nodes",
    "mean_edge_density",
    "mean_roc_auc",
    "median_roc_auc",
    "mean_average_precision",
    "median_average_precision",
    "mean_pr_lift",
    "mean_score_gap",
    "mean_zero_score_fraction",
    "roc_above_random_fraction",
    "pr_above_density_fraction",
)

SCALE_FIELDS = (
    "source_num_nodes",
    "dynamics",
    "observation_set",
    "graph_count",
    "mean_final_num_nodes",
    "min_final_num_nodes",
    "max_final_num_nodes",
    "mean_edge_density",
    "mean_roc_auc",
    "median_roc_auc",
    "mean_average_precision",
    "median_average_precision",
    "mean_pr_lift",
    "mean_score_gap",
    "roc_above_random_fraction",
    "pr_above_density_fraction",
)

DYNAMICS_FIELDS = (
    "dynamics",
    "observation_set",
    "graph_count",
    "mean_roc_auc",
    "median_roc_auc",
    "mean_average_precision",
    "median_average_precision",
    "mean_pr_lift",
    "mean_score_gap",
    "roc_above_random_fraction",
    "pr_above_density_fraction",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite_values(rows: list[dict], key: str) -> np.ndarray:
    values = np.asarray([row[key] for row in rows], dtype=np.float64)
    return values[np.isfinite(values)]


def _finite_mean(rows: list[dict], key: str) -> float:
    values = _finite_values(rows, key)
    return float(np.mean(values)) if values.size else float("nan")


def _finite_median(rows: list[dict], key: str) -> float:
    values = _finite_values(rows, key)
    return float(np.median(values)) if values.size else float("nan")


def _binary_ranking_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float]:
    labels = np.asarray(labels, dtype=np.uint8)
    scores = np.asarray(scores, dtype=np.float64)
    _require(labels.ndim == 1 and scores.shape == labels.shape, "Invalid label/score arrays")

    positive_count = int(np.sum(labels))
    negative_count = labels.size - positive_count
    if positive_count == 0:
        return float("nan"), float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    boundaries = np.flatnonzero(
        np.concatenate(
            (
                np.asarray([True]),
                sorted_scores[1:] != sorted_scores[:-1],
                np.asarray([True]),
            )
        )
    )
    starts = boundaries[:-1]
    ends = boundaries[1:]
    group_counts = ends - starts
    positive_group_counts = np.add.reduceat(
        sorted_labels.astype(np.int64),
        starts,
    )

    if negative_count == 0:
        roc_auc = float("nan")
    else:
        average_ranks = 0.5 * ((starts + 1) + ends)
        positive_rank_sum = float(
            np.sum(average_ranks * positive_group_counts)
        )
        mann_whitney_u = positive_rank_sum - (
            positive_count * (positive_count + 1) / 2.0
        )
        roc_auc = mann_whitney_u / (positive_count * negative_count)

    descending_positive_counts = positive_group_counts[::-1]
    descending_group_counts = group_counts[::-1]
    cumulative_true_positives = np.cumsum(descending_positive_counts)
    cumulative_predictions = np.cumsum(descending_group_counts)
    precision = cumulative_true_positives / cumulative_predictions
    recall_increments = descending_positive_counts / positive_count
    average_precision = float(np.sum(precision * recall_increments))
    return float(roc_auc), average_precision


def _observation_rollouts(
    data,
    dynamics: str,
    num_nodes: int,
) -> dict[str, np.ndarray]:
    if dynamics == "threshold":
        states = np.asarray(data["threshold_states"])
        expected_shape = (3, 8, 11, num_nodes)
        support_indices = np.asarray(data["threshold_support_indices"])
        support_axis_size = 8
        all_rollouts = states.reshape(24, 11, num_nodes)
        support_rollouts = states[:, support_indices, :, :].reshape(
            -1,
            11,
            num_nodes,
        )
    elif dynamics == "voter":
        states = np.asarray(data["voter_states"])
        expected_shape = (24, 11, num_nodes)
        support_indices = np.asarray(data["voter_support_indices"])
        support_axis_size = 24
        all_rollouts = states
        support_rollouts = states[support_indices]
    elif dynamics == "sis":
        states = np.asarray(data["sis_states"])
        expected_shape = (6, 4, 11, num_nodes)
        support_indices = np.asarray(data["sis_support_indices"])
        support_axis_size = 4
        all_rollouts = states.reshape(24, 11, num_nodes)
        support_rollouts = states[:, support_indices, :, :].reshape(
            -1,
            11,
            num_nodes,
        )
    elif dynamics == "ising":
        states = np.asarray(data["ising_states"])
        expected_shape = (6, 4, 11, num_nodes)
        support_indices = np.asarray(data["ising_support_indices"])
        support_axis_size = 4
        all_rollouts = states.reshape(24, 11, num_nodes)
        support_rollouts = states[:, support_indices, :, :].reshape(
            -1,
            11,
            num_nodes,
        )
    else:
        raise ValueError(f"Unsupported dynamics={dynamics}")

    _require(states.dtype == np.uint8, f"{dynamics} states must be uint8")
    _require(states.shape == expected_shape, f"Invalid {dynamics} states shape")
    _require(np.all(np.isin(states, [0, 1])), f"{dynamics} states must be binary")
    _require(
        support_indices.dtype == np.int64 and support_indices.ndim == 1,
        f"{dynamics} support indices must be one-dimensional int64",
    )
    _require(
        np.all((support_indices >= 0) & (support_indices < support_axis_size)),
        f"{dynamics} support index out of range",
    )
    _require(np.unique(support_indices).size == support_indices.size, "Duplicate support index")
    _require(all_rollouts.shape == (24, 11, num_nodes), "Expected 24 all rollouts")
    _require(support_rollouts.shape == (12, 11, num_nodes), "Expected 12 support rollouts")
    return {"all": all_rollouts, "support": support_rollouts}


def _lag_correlation_scores(rollouts: np.ndarray) -> tuple[np.ndarray, int]:
    num_nodes = rollouts.shape[-1]
    current = rollouts[:, :-1, :].reshape(-1, num_nodes).astype(
        np.float64,
        copy=False,
    )
    next_states = rollouts[:, 1:, :].reshape(-1, num_nodes).astype(
        np.float64,
        copy=False,
    )
    transition_count = current.shape[0]

    centered_current = current - np.mean(current, axis=0)
    centered_next = next_states - np.mean(next_states, axis=0)
    current_norm = np.sqrt(np.sum(centered_current ** 2, axis=0))
    next_norm = np.sqrt(np.sum(centered_next ** 2, axis=0))
    cross = centered_current.T @ centered_next
    denominator = np.outer(current_norm, next_norm)
    valid = denominator > 0.0
    cross[valid] /= denominator[valid]
    cross[~valid] = 0.0
    np.abs(cross, out=cross)
    undirected_scores = 0.5 * (cross + cross.T)
    np.fill_diagonal(undirected_scores, 0.0)
    return undirected_scores, transition_count


def _graph_metric_row(
    adjacency: np.ndarray,
    rollouts: np.ndarray,
    graph_common: dict,
    dynamics: str,
    observation_set: str,
) -> dict:
    num_nodes = adjacency.shape[0]
    undirected_scores, transition_count = _lag_correlation_scores(rollouts)
    upper = np.triu_indices(num_nodes, k=1)
    pair_scores = undirected_scores[upper]
    labels = adjacency[upper].astype(np.uint8, copy=False)
    pair_count = labels.size
    edge_count = int(np.sum(labels))
    nonedge_count = pair_count - edge_count
    edge_mask = labels == 1
    nonedge_mask = ~edge_mask

    roc_auc, average_precision = _binary_ranking_metrics(labels, pair_scores)
    edge_density = edge_count / pair_count
    mean_edge_score = (
        float(np.mean(pair_scores[edge_mask])) if edge_count else float("nan")
    )
    mean_nonedge_score = (
        float(np.mean(pair_scores[nonedge_mask]))
        if nonedge_count
        else float("nan")
    )
    return {
        **graph_common,
        "edge_density": edge_density,
        "dynamics": dynamics,
        "observation_set": observation_set,
        "rollout_count": rollouts.shape[0],
        "transition_count": transition_count,
        "pair_count": pair_count,
        "edge_count": edge_count,
        "nonedge_count": nonedge_count,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "pr_lift": average_precision / edge_density,
        "mean_edge_score": mean_edge_score,
        "mean_nonedge_score": mean_nonedge_score,
        "score_gap": mean_edge_score - mean_nonedge_score,
        "zero_score_fraction": float(np.mean(pair_scores == 0.0)),
    }


def _summary_metrics(rows: list[dict]) -> dict:
    _require(rows, "Cannot summarize an empty metrics group")
    return {
        "graph_count": len({row["filepath"] for row in rows}),
        "mean_roc_auc": _finite_mean(rows, "roc_auc"),
        "median_roc_auc": _finite_median(rows, "roc_auc"),
        "mean_average_precision": _finite_mean(rows, "average_precision"),
        "median_average_precision": _finite_median(rows, "average_precision"),
        "mean_pr_lift": _finite_mean(rows, "pr_lift"),
        "mean_score_gap": _finite_mean(rows, "score_gap"),
        "roc_above_random_fraction": float(
            np.mean([row["roc_auc"] > 0.5 for row in rows])
        ),
        "pr_above_density_fraction": float(
            np.mean(
                [
                    row["average_precision"] > row["edge_density"]
                    for row in rows
                ]
            )
        ),
    }


def _write_csv(filepath: Path, fieldnames: tuple[str, ...], rows: list[dict]) -> None:
    with open(filepath, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def analyze_v2_structure_identifiability() -> None:
    graph_files = sorted(GRAPH_BANK_DIR.rglob("*.npz"))
    _require(
        len(graph_files) == EXPECTED_GRAPH_FILES,
        f"Expected {EXPECTED_GRAPH_FILES} graph files, got {len(graph_files)}",
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    graph_metrics = []
    source_node_sizes = set()
    final_num_nodes_values = []

    for graph_index, filepath in enumerate(graph_files, start=1):
        relative_filepath = filepath.relative_to(GRAPH_BANK_DIR.parent).as_posix()
        with np.load(filepath, allow_pickle=False) as data:
            adjacency = np.asarray(data["adjacency"])
            _require(adjacency.dtype == np.uint8, "adjacency must be uint8")
            _require(adjacency.ndim == 2 and adjacency.shape[0] == adjacency.shape[1], "adjacency must be square")
            num_nodes = int(data["num_nodes"])
            source_num_nodes = int(data["source_num_nodes"])
            _require(adjacency.shape == (num_nodes, num_nodes), "adjacency shape mismatch")
            _require(np.array_equal(adjacency, adjacency.T), "adjacency must be symmetric")
            _require(np.all(np.isin(adjacency, [0, 1])), "adjacency must be binary")
            _require(np.all(np.diag(adjacency) == 0), "adjacency diagonal must be zero")

            pair_count = num_nodes * (num_nodes - 1) // 2
            edge_count = int(np.sum(adjacency) // 2)
            edge_density = edge_count / pair_count
            stored_edge_density = float(data["edge_density"])
            _require(np.isclose(edge_density, stored_edge_density), "edge density mismatch")

            graph_common = {
                "filepath": relative_filepath,
                "graph_family": str(np.asarray(data["graph_family"]).item()),
                "source_num_nodes": source_num_nodes,
                "num_nodes": num_nodes,
                "target_mean_degree": int(data["target_mean_degree"]),
                "actual_mean_degree": float(data["actual_mean_degree"]),
                "edge_density": edge_density,
                "lcc_node_fraction": float(data["lcc_node_fraction"]),
            }

            for dynamics in DYNAMICS:
                observation_rollouts = _observation_rollouts(
                    data,
                    dynamics,
                    num_nodes,
                )
                for observation_set in OBSERVATION_SETS:
                    rollouts = observation_rollouts[observation_set]
                    row = _graph_metric_row(
                        adjacency,
                        rollouts,
                        graph_common,
                        dynamics,
                        observation_set,
                    )
                    expected_transitions = 240 if observation_set == "all" else 120
                    _require(
                        row["transition_count"] == expected_transitions,
                        "Unexpected transition count",
                    )
                    _require(row["pair_count"] == pair_count, "Pair count mismatch")
                    _require(row["edge_count"] == edge_count, "Edge count mismatch")
                    graph_metrics.append(row)

            source_node_sizes.add(source_num_nodes)
            final_num_nodes_values.append(num_nodes)

        if graph_index % 25 == 0 or graph_index == EXPECTED_GRAPH_FILES:
            print(
                f"Identifiability {graph_index} / "
                f"{EXPECTED_GRAPH_FILES} graphs"
            )

    _require(
        len(graph_metrics) == EXPECTED_RECORDS,
        f"Expected {EXPECTED_RECORDS} graph metric rows, got {len(graph_metrics)}",
    )
    _write_csv(
        OUTPUT_DIR / "graph_metrics.csv",
        GRAPH_METRIC_FIELDS,
        graph_metrics,
    )

    group_buckets = defaultdict(list)
    scale_buckets = defaultdict(list)
    dynamics_buckets = defaultdict(list)
    for row in graph_metrics:
        group_buckets[
            (
                row["graph_family"],
                row["source_num_nodes"],
                row["target_mean_degree"],
                row["dynamics"],
                row["observation_set"],
            )
        ].append(row)
        scale_buckets[
            (
                row["source_num_nodes"],
                row["dynamics"],
                row["observation_set"],
            )
        ].append(row)
        dynamics_buckets[(row["dynamics"], row["observation_set"])].append(row)

    group_rows = []
    for key in sorted(group_buckets):
        graph_family, source_num_nodes, target_mean_degree, dynamics, observation_set = key
        rows = group_buckets[key]
        metrics = _summary_metrics(rows)
        group_rows.append(
            {
                "graph_family": graph_family,
                "source_num_nodes": source_num_nodes,
                "target_mean_degree": target_mean_degree,
                "dynamics": dynamics,
                "observation_set": observation_set,
                **metrics,
                "mean_final_num_nodes": float(
                    np.mean([row["num_nodes"] for row in rows])
                ),
                "mean_edge_density": float(
                    np.mean([row["edge_density"] for row in rows])
                ),
                "mean_zero_score_fraction": float(
                    np.mean([row["zero_score_fraction"] for row in rows])
                ),
            }
        )
    _write_csv(OUTPUT_DIR / "group_summary.csv", GROUP_FIELDS, group_rows)

    scale_rows = []
    for key in sorted(scale_buckets):
        source_num_nodes, dynamics, observation_set = key
        rows = scale_buckets[key]
        metrics = _summary_metrics(rows)
        final_sizes = [row["num_nodes"] for row in rows]
        scale_rows.append(
            {
                "source_num_nodes": source_num_nodes,
                "dynamics": dynamics,
                "observation_set": observation_set,
                **metrics,
                "mean_final_num_nodes": float(np.mean(final_sizes)),
                "min_final_num_nodes": min(final_sizes),
                "max_final_num_nodes": max(final_sizes),
                "mean_edge_density": float(
                    np.mean([row["edge_density"] for row in rows])
                ),
            }
        )
    _write_csv(OUTPUT_DIR / "scale_summary.csv", SCALE_FIELDS, scale_rows)

    dynamics_rows = []
    for key in sorted(dynamics_buckets):
        dynamics, observation_set = key
        dynamics_rows.append(
            {
                "dynamics": dynamics,
                "observation_set": observation_set,
                **_summary_metrics(dynamics_buckets[key]),
            }
        )
    _write_csv(
        OUTPUT_DIR / "dynamics_summary.csv",
        DYNAMICS_FIELDS,
        dynamics_rows,
    )

    summary_metric_fields = (
        "mean_roc_auc",
        "median_roc_auc",
        "mean_average_precision",
        "median_average_precision",
        "mean_pr_lift",
        "mean_score_gap",
        "roc_above_random_fraction",
        "pr_above_density_fraction",
    )
    overall_by_dynamics = {}
    for dynamics in DYNAMICS:
        overall_by_dynamics[dynamics] = {}
        for observation_set in OBSERVATION_SETS:
            metrics = _summary_metrics(
                dynamics_buckets[(dynamics, observation_set)]
            )
            overall_by_dynamics[dynamics][observation_set] = {
                field: metrics[field] for field in summary_metric_fields
            }

    scale_results = {}
    for source_num_nodes in sorted(source_node_sizes):
        scale_results[str(source_num_nodes)] = {}
        for dynamics in DYNAMICS:
            scale_results[str(source_num_nodes)][dynamics] = {}
            for observation_set in OBSERVATION_SETS:
                metrics = _summary_metrics(
                    scale_buckets[(source_num_nodes, dynamics, observation_set)]
                )
                scale_results[str(source_num_nodes)][dynamics][observation_set] = {
                    field: metrics[field] for field in summary_metric_fields
                }

    summary = {
        "total_graph_files": len(graph_files),
        "total_graph_dynamics_observation_records": len(graph_metrics),
        "source_node_sizes": sorted(source_node_sizes),
        "minimum_final_num_nodes": min(final_num_nodes_values),
        "maximum_final_num_nodes": max(final_num_nodes_values),
        "overall_by_dynamics": overall_by_dynamics,
        "scale_results": scale_results,
    }
    summary_path = OUTPUT_DIR / "identifiability_summary.json"
    with open(summary_path, "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)

    print(f"Identifiability outputs: {OUTPUT_DIR}")
    print(
        "Created graph_metrics.csv, group_summary.csv, scale_summary.csv, "
        "dynamics_summary.csv, identifiability_summary.json"
    )


if __name__ == "__main__":
    analyze_v2_structure_identifiability()
