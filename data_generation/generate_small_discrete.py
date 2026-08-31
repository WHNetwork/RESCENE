"""Generate the complete small_discrete_v1 dataset from scratch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.dynamics_generation import (  # noqa: E402
    MAX_SEED,
    NUM_STEPS,
    QUERY_OBSERVATIONS,
    QUERY_ROLLOUTS,
    SUPPORT_OBSERVATIONS,
    SUPPORT_ROLLOUTS,
    generate_dynamics_data,
    validate_dynamics_sample,
)
from data_generation.graph_generation import (  # noqa: E402
    GRAPH_FAMILIES,
    generate_unique_graph,
    validate_graph_sample,
)


DATASET_VERSION = "small_discrete_v1"
DATASET_SEED = 20260831
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "data_generation" / "data" / "small_discrete"
)
SMALL_NODE_DEGREES = {
    10: (2, 4),
    15: (2, 4, 6),
    20: (2, 4, 6, 8),
    30: (2, 4, 6, 8, 12),
    50: (2, 4, 6, 8, 12, 16),
}
SPLIT_GRAPHS_PER_CELL = {
    "train": 80,
    "validation": 10,
    "test": 10,
}


def _draw_unique_seed(
    rng: np.random.Generator,
    used_seeds: set[int],
) -> int:
    while True:
        seed = int(rng.integers(0, MAX_SEED))
        if seed not in used_seeds:
            used_seeds.add(seed)
            return seed


def _dynamics_seeds(
    rng: np.random.Generator,
    used_seeds: set[int],
) -> dict[str, int]:
    return {
        "threshold_parameter_seed": _draw_unique_seed(rng, used_seeds),
        "ising_parameter_seed": _draw_unique_seed(rng, used_seeds),
        "threshold_trajectory_seed": _draw_unique_seed(rng, used_seeds),
        "voter_trajectory_seed": _draw_unique_seed(rng, used_seeds),
        "sis_trajectory_seed": _draw_unique_seed(rng, used_seeds),
        "ising_trajectory_seed": _draw_unique_seed(rng, used_seeds),
    }


def _validate_sample(data: dict[str, Any]) -> None:
    if str(np.asarray(data["dataset_version"]).item()) != DATASET_VERSION:
        raise ValueError("dataset_version is invalid")
    dataset_seed = np.asarray(data["dataset_seed"])
    if dataset_seed.dtype != np.int64 or dataset_seed.shape != ():
        raise ValueError("dataset_seed must be scalar int64")
    if str(np.asarray(data["split"]).item()) not in SPLIT_GRAPHS_PER_CELL:
        raise ValueError("split is invalid")
    validate_graph_sample(data)
    validate_dynamics_sample(data, int(np.asarray(data["num_nodes"])))
    for value in data.values():
        if np.asarray(value).dtype == object:
            raise ValueError("object arrays are not allowed")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)


def generate_dataset(output_dir: Path, dataset_seed: int) -> None:
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"output root already exists: {output_dir}")
    if not isinstance(dataset_seed, int) or dataset_seed < 0:
        raise ValueError("dataset_seed must be a non-negative integer")

    rng = np.random.default_rng(dataset_seed)
    fingerprint_registry: dict = {}
    used_graph_seeds: set[int] = set()
    used_permutation_seeds: set[int] = set()
    used_dynamics_seeds: set[int] = set()
    manifest = {split: [] for split in SPLIT_GRAPHS_PER_CELL}
    actual_num_nodes = {split: [] for split in SPLIT_GRAPHS_PER_CELL}
    cell_count = sum(len(degrees) for degrees in SMALL_NODE_DEGREES.values()) * len(
        GRAPH_FAMILIES
    )
    total_graphs = cell_count * sum(SPLIT_GRAPHS_PER_CELL.values())
    progress = tqdm(
        total=total_graphs,
        desc="Generate small discrete graphs",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    try:
        for split, graphs_per_cell in SPLIT_GRAPHS_PER_CELL.items():
            for source_num_nodes, degrees in SMALL_NODE_DEGREES.items():
                for graph_family in GRAPH_FAMILIES:
                    for target_mean_degree in degrees:
                        for replicate_id in range(graphs_per_cell):
                            graph_data = generate_unique_graph(
                                graph_family=graph_family,
                                source_num_nodes=source_num_nodes,
                                target_mean_degree=target_mean_degree,
                                rng=rng,
                                fingerprint_registry=fingerprint_registry,
                                used_graph_seeds=used_graph_seeds,
                                used_permutation_seeds=used_permutation_seeds,
                            )
                            dynamics_data = generate_dynamics_data(
                                graph_data["adjacency"],
                                **_dynamics_seeds(rng, used_dynamics_seeds),
                            )
                            data = {
                                "dataset_version": DATASET_VERSION,
                                "dataset_seed": np.int64(dataset_seed),
                                "split": split,
                                **graph_data,
                                **dynamics_data,
                            }
                            _validate_sample(data)
                            filename = (
                                f"{graph_family}_n{source_num_nodes}_"
                                f"k{target_mean_degree}_r{replicate_id:03d}.npz"
                            )
                            relative_path = (
                                Path(split)
                                / graph_family
                                / f"n{source_num_nodes}"
                                / filename
                            )
                            relative_posix = relative_path.as_posix()
                            if relative_posix in manifest[split]:
                                raise ValueError("manifest contains a duplicate path")
                            path = output_dir / relative_path
                            path.parent.mkdir(parents=True, exist_ok=True)
                            np.savez_compressed(path, **data)
                            manifest[split].append(relative_posix)
                            actual_num_nodes[split].append(int(graph_data["num_nodes"]))
                            progress.update(1)
                            progress.set_postfix(
                                split=split,
                                family=graph_family,
                                N=source_num_nodes,
                                k=target_mean_degree,
                            )
    finally:
        progress.close()

    for split, paths in manifest.items():
        if len(paths) != len(set(paths)):
            raise ValueError(f"manifest split {split} contains duplicate paths")
        if any("\\" in path or Path(path).is_absolute() for path in paths):
            raise ValueError(f"manifest split {split} contains a non-POSIX path")
    graph_counts = {
        split: cell_count * graphs_per_cell
        for split, graphs_per_cell in SPLIT_GRAPHS_PER_CELL.items()
    }
    summary = {
        "dataset_version": DATASET_VERSION,
        "dataset_seed": dataset_seed,
        "graph_families": list(GRAPH_FAMILIES),
        "node_degree_protocol": {
            str(num_nodes): list(degrees)
            for num_nodes, degrees in SMALL_NODE_DEGREES.items()
        },
        "graphs_per_cell": dict(SPLIT_GRAPHS_PER_CELL),
        "graph_count": graph_counts,
        "sample_count_by_dynamics_expansion": {
            split: count * 4 for split, count in graph_counts.items()
        },
        "num_steps": NUM_STEPS,
        "support_rollouts": SUPPORT_ROLLOUTS,
        "query_rollouts": QUERY_ROLLOUTS,
        "support_observations": SUPPORT_OBSERVATIONS,
        "query_observations": QUERY_OBSERVATIONS,
        "support_query_disjoint": True,
        "actual_num_nodes": {
            split: {
                "min": min(values),
                "mean": float(np.mean(values)),
                "max": max(values),
            }
            for split, values in actual_num_nodes.items()
        },
    }
    _write_json(output_dir / "manifests" / "iid_all_families.json", manifest)
    _write_json(output_dir / "dataset_summary.json", summary)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate small_discrete_v1")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DATASET_SEED)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    generate_dataset(args.output_dir, args.seed)


if __name__ == "__main__":
    main()
