"""Generate large source graphs with the canonical v2 dynamics protocol.

This script saves complete graph dynamics.  It does not extract K=10/15/20
patches; patch selection belongs to the future training data loader.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from tqdm import tqdm

# Support both the project's normal ``python -m`` form and the direct command
# shown by this generator's CLI documentation.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_generation.v2_dataset_generator import (  # noqa: E402
    GRAPH_FAMILIES,
    MAX_GRAPH_GENERATION_ATTEMPTS,
    MAX_SEED,
    NUM_STEPS,
    WS_REWIRING_PROBABILITY,
    _extract_largest_connected_component,
    _final_graph_statistics,
    _generate_ba_graph,
    _generate_dynamics_data,
    _generate_er_graph,
    _generate_ws_graph,
    _graph_fingerprint,
    _mean_degrees_for_size,
    _permute_adjacency,
)


DATASET_VERSION = "v3_large_source_patch_kernel"
DATA_GENERATION_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = DATA_GENERATION_ROOT / "data" / "v3_large_source"
DEFAULT_NUM_NODES = 500
DEFAULT_TRAIN_GRAPHS = 100
DEFAULT_VAL_GRAPHS = 20
DEFAULT_TEST_GRAPHS = 20
DEFAULT_SEED = 42

SPLITS = ("train", "validation", "test_iid")
SPLIT_DIRECTORIES = {
    "train": "train",
    "validation": "validation",
    "test_iid": "test",
}
DYNAMICS_FIELDS = ("threshold", "voter", "sis", "ising")


def _generate_source_graph(
    family: str,
    num_nodes: int,
    target_mean_degree: int,
    seed: int,
) -> tuple[np.ndarray, int, float]:
    """Call the same ER/WS/BA generators and parameter conversions as v2."""
    if family == "er":
        return (
            _generate_er_graph(num_nodes, target_mean_degree, seed),
            -1,
            np.nan,
        )
    if family == "ws":
        return (
            _generate_ws_graph(num_nodes, target_mean_degree, seed),
            -1,
            WS_REWIRING_PROBABILITY,
        )
    if family == "ba":
        adjacency, attachment_edges = _generate_ba_graph(
            num_nodes,
            target_mean_degree,
            seed,
        )
        return adjacency, attachment_edges, np.nan
    raise ValueError(f"Unsupported graph family: {family}")


def _is_new_graph(
    adjacency: np.ndarray,
    seen_by_fingerprint: dict[tuple, list[nx.Graph]],
) -> tuple[bool, str]:
    """Use the v2 fingerprint, then exact matching only for collisions."""
    graph = nx.from_numpy_array(adjacency)
    fingerprint = _graph_fingerprint(graph)
    bucket = seen_by_fingerprint.setdefault(fingerprint, [])
    if any(nx.is_isomorphic(graph, seen_graph) for seen_graph in bucket):
        return False, str(fingerprint[-1])
    bucket.append(graph)
    return True, str(fingerprint[-1])


def _generate_unique_graph(
    *,
    family: str,
    source_num_nodes: int,
    target_mean_degree: int,
    rng: np.random.Generator,
    seen_by_fingerprint: dict[tuple, list[nx.Graph]],
) -> dict:
    """Generate a v2-style source graph, take its LCC, and permute it."""
    for _ in range(MAX_GRAPH_GENERATION_ATTEMPTS):
        graph_seed = int(rng.integers(0, MAX_SEED))
        permutation_seed = int(rng.integers(0, MAX_SEED))
        source_adjacency, ba_attachment_edges, ws_probability = (
            _generate_source_graph(
                family,
                source_num_nodes,
                target_mean_degree,
                graph_seed,
            )
        )
        adjacency, lcc_source_nodes = _extract_largest_connected_component(
            source_adjacency
        )
        if adjacency.shape[0] < 2:
            continue

        is_new, wl_hash = _is_new_graph(adjacency, seen_by_fingerprint)
        if not is_new:
            continue

        adjacency, node_permutation = _permute_adjacency(
            adjacency,
            permutation_seed,
        )
        statistics = _final_graph_statistics(adjacency)
        return {
            "adjacency": adjacency,
            "source_num_nodes": np.int64(source_num_nodes),
            "num_nodes": np.int64(adjacency.shape[0]),
            "graph_family": family,
            "target_mean_degree": np.int64(target_mean_degree),
            "actual_num_edges": np.int64(statistics["actual_num_edges"]),
            "actual_mean_degree": np.float64(
                statistics["actual_mean_degree"]
            ),
            "graph_seed": np.int64(graph_seed),
            "permutation_seed": np.int64(permutation_seed),
            "node_permutation": node_permutation,
            "lcc_source_nodes": lcc_source_nodes,
            "ba_attachment_edges": np.int64(ba_attachment_edges),
            "ws_rewiring_probability": np.float64(ws_probability),
            "wl_hash": wl_hash,
        }

    raise RuntimeError(
        "Could not generate a unique graph after "
        f"{MAX_GRAPH_GENERATION_ATTEMPTS} attempts: "
        f"family={family}, source_N={source_num_nodes}, "
        f"target_mean_degree={target_mean_degree}"
    )


def _sanity_check(data: dict) -> None:
    """Check only invariants needed before a generated sample is usable."""
    adjacency = np.asarray(data["adjacency"])
    if adjacency.dtype != np.uint8 or adjacency.ndim != 2:
        raise ValueError("adjacency must be a uint8 matrix")
    if adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square")
    if np.any(np.diag(adjacency)):
        raise ValueError("adjacency diagonal must be zero")
    if not np.array_equal(adjacency, adjacency.T):
        raise ValueError("adjacency must be symmetric")
    if not np.all((adjacency == 0) | (adjacency == 1)):
        raise ValueError("adjacency must be binary")

    num_nodes = adjacency.shape[0]
    for dynamics in DYNAMICS_FIELDS:
        states = np.asarray(data[f"{dynamics}_states"])
        if states.dtype != np.uint8 or states.shape[-1] != num_nodes:
            raise ValueError(
                f"{dynamics}_states must be uint8 and use N={num_nodes}"
            )
        if states.shape[-2] != NUM_STEPS + 1:
            raise ValueError(
                f"{dynamics}_states must contain {NUM_STEPS + 1} states"
            )
        if not np.all((states == 0) | (states == 1)):
            raise ValueError(f"{dynamics}_states must be binary")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)


def generate_dataset(
    *,
    output_dir: Path,
    num_nodes: int,
    train_graphs: int,
    val_graphs: int,
    test_graphs: int,
    mean_degrees: tuple[int, ...],
    seed: int,
) -> None:
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    if num_nodes < 2:
        raise ValueError("num_nodes must be at least 2")
    if any(count < 0 for count in (train_graphs, val_graphs, test_graphs)):
        raise ValueError("split graph counts must be non-negative")
    if train_graphs + val_graphs + test_graphs == 0:
        raise ValueError("At least one graph must be requested")
    if not mean_degrees:
        raise ValueError("At least one target mean degree is required")
    for degree in mean_degrees:
        if degree <= 0 or degree % 2 != 0 or degree >= num_nodes:
            raise ValueError(
                "Mean degrees must be positive even integers smaller than N"
            )

    split_counts = {
        "train": train_graphs,
        "validation": val_graphs,
        "test_iid": test_graphs,
    }
    cells = [
        (family, degree)
        for degree in mean_degrees
        for family in GRAPH_FAMILIES
    ]
    rng = np.random.default_rng(seed)
    seen_by_fingerprint: dict[tuple, list[nx.Graph]] = {}
    manifest = {split: [] for split in SPLITS}
    records = []
    total_graphs = sum(split_counts.values())
    cell_index = 0

    progress = tqdm(
        total=total_graphs,
        desc="Generating v3 large-source data",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
    )
    try:
        for split in SPLITS:
            for split_index in range(split_counts[split]):
                family, target_mean_degree = cells[cell_index % len(cells)]
                cell_index += 1
                graph_data = _generate_unique_graph(
                    family=family,
                    source_num_nodes=num_nodes,
                    target_mean_degree=target_mean_degree,
                    rng=rng,
                    seen_by_fingerprint=seen_by_fingerprint,
                )
                dynamics_seed = int(rng.integers(0, MAX_SEED))
                data = {
                    "dataset_version": DATASET_VERSION,
                    "split": split,
                    "num_steps": np.int64(NUM_STEPS),
                    **graph_data,
                    **_generate_dynamics_data(
                        graph_data["adjacency"],
                        dynamics_seed,
                    ),
                }
                _sanity_check(data)

                filename = (
                    f"{family}_srcn{num_nodes}_k{target_mean_degree}_"
                    f"g{split_index:05d}.npz"
                )
                relative_path = (
                    Path(SPLIT_DIRECTORIES[split]) / family / filename
                )
                path = output_dir / relative_path
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **data)

                manifest[split].append(relative_path.as_posix())
                records.append(
                    {
                        "split": split,
                        "family": family,
                        "target_mean_degree": target_mean_degree,
                        "num_nodes": int(graph_data["num_nodes"]),
                        "actual_mean_degree": float(
                            graph_data["actual_mean_degree"]
                        ),
                    }
                )
                progress.set_postfix(
                    split=split,
                    family=family,
                    N=graph_data["num_nodes"],
                    k=target_mean_degree,
                )
                progress.update(1)
    finally:
        progress.close()

    family_counts = Counter(record["family"] for record in records)
    degree_counts = Counter(record["target_mean_degree"] for record in records)
    actual_nodes = [record["num_nodes"] for record in records]
    actual_degrees = [record["actual_mean_degree"] for record in records]
    summary = {
        "dataset_version": DATASET_VERSION,
        "source_num_nodes": num_nodes,
        "total_graphs": total_graphs,
        "graphs_per_split": split_counts,
        "graphs_per_family": {
            family: family_counts[family] for family in GRAPH_FAMILIES
        },
        "graphs_per_target_mean_degree": {
            str(degree): degree_counts[degree] for degree in mean_degrees
        },
        "actual_num_nodes": {
            "min": min(actual_nodes),
            "max": max(actual_nodes),
        },
        "actual_mean_degree": {
            "mean": float(np.mean(actual_degrees)),
            "min": float(np.min(actual_degrees)),
            "max": float(np.max(actual_degrees)),
        },
        "num_steps_per_rollout": NUM_STEPS,
        "states_per_rollout": NUM_STEPS + 1,
        "rollouts": {
            "threshold": int(
                data["threshold_states"].shape[0]
                * data["threshold_states"].shape[1]
            ),
            "voter": int(data["voter_states"].shape[0]),
            "sis": int(data["sis_states"].shape[0] * data["sis_states"].shape[1]),
            "ising": int(
                data["ising_states"].shape[0] * data["ising_states"].shape[1]
            ),
        },
        "mean_degree_regimes": list(mean_degrees),
        "seed": seed,
    }
    _write_json(output_dir / "manifests" / "iid_all_families.json", manifest)
    _write_json(output_dir / "dataset_summary.json", summary)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate v3 full large-graph dynamics using the v2 protocol."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-nodes", type=int, default=DEFAULT_NUM_NODES)
    parser.add_argument("--train-graphs", type=int, default=DEFAULT_TRAIN_GRAPHS)
    parser.add_argument("--val-graphs", type=int, default=DEFAULT_VAL_GRAPHS)
    parser.add_argument("--test-graphs", type=int, default=DEFAULT_TEST_GRAPHS)
    parser.add_argument(
        "--mean-degrees",
        type=int,
        nargs="+",
        default=None,
        metavar="K",
        help="defaults to the v2 expanded regimes for the requested N",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    mean_degrees = (
        tuple(args.mean_degrees)
        if args.mean_degrees is not None
        else _mean_degrees_for_size(args.num_nodes)
    )
    generate_dataset(
        output_dir=args.output_dir,
        num_nodes=args.num_nodes,
        train_graphs=args.train_graphs,
        val_graphs=args.val_graphs,
        test_graphs=args.test_graphs,
        mean_degrees=mean_degrees,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
