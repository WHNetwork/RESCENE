"""Generate the complete paired-scale large_discrete_v1 dataset."""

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


DATASET_VERSION = "large_discrete_v1"
DATASET_SEED = 2026083102
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "data_generation" / "data" / "large_discrete"
)
MEAN_DEGREE_REGIMES = (2, 4, 6, 8, 12, 16)
TRAIN_SOURCE_NUM_NODES = 500
TRAIN_GRAPHS_PER_CELL = 6
VALIDATION_GRAPHS_PER_CELL = 2
TEST_GRAPHS_PER_CELL = 2
PAIRED_TEST_SCALES = (100, 200, 500, 1000)
TEST_SPLITS = {
    100: "test_n100",
    200: "test_n200",
    500: "test_n500",
    1000: "test_n1000",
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
    used_parameter_seeds: set[int],
    used_trajectory_seeds: set[int],
    *,
    threshold_parameter_seed: int | None = None,
    ising_parameter_seed: int | None = None,
) -> dict[str, int]:
    if threshold_parameter_seed is None:
        threshold_parameter_seed = _draw_unique_seed(rng, used_parameter_seeds)
    if ising_parameter_seed is None:
        ising_parameter_seed = _draw_unique_seed(rng, used_parameter_seeds)
    return {
        "threshold_parameter_seed": threshold_parameter_seed,
        "ising_parameter_seed": ising_parameter_seed,
        "threshold_trajectory_seed": _draw_unique_seed(
            rng,
            used_trajectory_seeds,
        ),
        "voter_trajectory_seed": _draw_unique_seed(rng, used_trajectory_seeds),
        "sis_trajectory_seed": _draw_unique_seed(rng, used_trajectory_seeds),
        "ising_trajectory_seed": _draw_unique_seed(rng, used_trajectory_seeds),
    }


def _validate_sample(data: dict[str, Any]) -> None:
    if str(np.asarray(data["dataset_version"]).item()) != DATASET_VERSION:
        raise ValueError("dataset_version is invalid")
    dataset_seed = np.asarray(data["dataset_seed"])
    if dataset_seed.dtype != np.int64 or dataset_seed.shape != ():
        raise ValueError("dataset_seed must be scalar int64")
    if str(np.asarray(data["split"]).item()) not in {
        "train",
        "validation",
        *TEST_SPLITS.values(),
    }:
        raise ValueError("split is invalid")
    pair_id = np.asarray(data["pair_id"])
    replicate_id = np.asarray(data["replicate_id"])
    if pair_id.dtype != np.int64 or pair_id.shape != ():
        raise ValueError("pair_id must be scalar int64")
    if replicate_id.dtype != np.int64 or replicate_id.shape != ():
        raise ValueError("replicate_id must be scalar int64")
    split = str(np.asarray(data["split"]).item())
    if split in {"train", "validation"} and int(pair_id) != -1:
        raise ValueError("train/validation pair_id must be -1")
    if split in TEST_SPLITS.values() and not 0 <= int(pair_id) < 36:
        raise ValueError("test pair_id must be in [0, 35]")
    validate_graph_sample(data)
    num_nodes = int(np.asarray(data["num_nodes"]))
    if num_nodes < 20:
        raise ValueError("large discrete LCC must contain at least 20 nodes")
    validate_dynamics_sample(data, num_nodes)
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
    used_parameter_seeds: set[int] = set()
    used_trajectory_seeds: set[int] = set()
    split_names = ("train", "validation", *TEST_SPLITS.values())
    manifest = {split: [] for split in split_names}
    actual_num_nodes = {split: [] for split in split_names}
    test_pair_records: dict[int, list[dict[str, Any]]] = {
        pair_id: [] for pair_id in range(36)
    }
    graph_counts = {
        "train": 108,
        "validation": 36,
        "test_n100": 36,
        "test_n200": 36,
        "test_n500": 36,
        "test_n1000": 36,
    }
    progress = tqdm(
        total=sum(graph_counts.values()),
        desc="Generate large discrete graphs",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )

    def save_graph(
        *,
        split: str,
        source_num_nodes: int,
        graph_family: str,
        target_mean_degree: int,
        replicate_id: int,
        pair_id: int,
        threshold_parameter_seed: int | None = None,
        ising_parameter_seed: int | None = None,
    ) -> None:
        graph_data = generate_unique_graph(
            graph_family=graph_family,
            source_num_nodes=source_num_nodes,
            target_mean_degree=target_mean_degree,
            rng=rng,
            fingerprint_registry=fingerprint_registry,
            used_graph_seeds=used_graph_seeds,
            used_permutation_seeds=used_permutation_seeds,
            minimum_num_nodes=20,
        )
        seed_data = _dynamics_seeds(
            rng,
            used_parameter_seeds,
            used_trajectory_seeds,
            threshold_parameter_seed=threshold_parameter_seed,
            ising_parameter_seed=ising_parameter_seed,
        )
        dynamics_data = generate_dynamics_data(
            graph_data["adjacency"],
            **seed_data,
        )
        data = {
            "dataset_version": DATASET_VERSION,
            "dataset_seed": np.int64(dataset_seed),
            "split": split,
            "pair_id": np.int64(pair_id),
            "replicate_id": np.int64(replicate_id),
            **graph_data,
            **dynamics_data,
        }
        _validate_sample(data)
        pair_token = f"p{pair_id:02d}" if pair_id >= 0 else f"r{replicate_id:02d}"
        filename = (
            f"{graph_family}_srcn{source_num_nodes}_k{target_mean_degree}_"
            f"{pair_token}.npz"
        )
        relative_path = Path(split) / graph_family / filename
        relative_posix = relative_path.as_posix()
        if relative_posix in manifest[split]:
            raise ValueError("manifest contains a duplicate path")
        path = output_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **data)
        manifest[split].append(relative_posix)
        actual_num_nodes[split].append(int(graph_data["num_nodes"]))
        if pair_id >= 0:
            test_pair_records[pair_id].append(
                {
                    "split": split,
                    "source_num_nodes": source_num_nodes,
                    "graph_family": graph_family,
                    "target_mean_degree": target_mean_degree,
                    "replicate_id": replicate_id,
                    "graph_seed": int(graph_data["graph_seed"]),
                    "permutation_seed": int(graph_data["permutation_seed"]),
                    **seed_data,
                }
            )
        progress.update(1)
        progress.set_postfix(
            split=split,
            family=graph_family,
            N=source_num_nodes,
            k=target_mean_degree,
        )

    try:
        for split, graphs_per_cell in (
            ("train", TRAIN_GRAPHS_PER_CELL),
            ("validation", VALIDATION_GRAPHS_PER_CELL),
        ):
            for graph_family in GRAPH_FAMILIES:
                for target_mean_degree in MEAN_DEGREE_REGIMES:
                    for replicate_id in range(graphs_per_cell):
                        save_graph(
                            split=split,
                            source_num_nodes=TRAIN_SOURCE_NUM_NODES,
                            graph_family=graph_family,
                            target_mean_degree=target_mean_degree,
                            replicate_id=replicate_id,
                            pair_id=-1,
                        )

        paired_cells = [
            (graph_family, target_mean_degree, replicate_id)
            for graph_family in GRAPH_FAMILIES
            for target_mean_degree in MEAN_DEGREE_REGIMES
            for replicate_id in range(TEST_GRAPHS_PER_CELL)
        ]
        if len(paired_cells) != 36:
            raise ValueError("paired test protocol must contain exactly 36 pairs")
        paired_parameter_seeds = {
            pair_id: (
                _draw_unique_seed(rng, used_parameter_seeds),
                _draw_unique_seed(rng, used_parameter_seeds),
            )
            for pair_id in range(len(paired_cells))
        }
        for source_num_nodes in PAIRED_TEST_SCALES:
            split = TEST_SPLITS[source_num_nodes]
            for pair_id, (
                graph_family,
                target_mean_degree,
                replicate_id,
            ) in enumerate(paired_cells):
                threshold_parameter_seed, ising_parameter_seed = (
                    paired_parameter_seeds[pair_id]
                )
                save_graph(
                    split=split,
                    source_num_nodes=source_num_nodes,
                    graph_family=graph_family,
                    target_mean_degree=target_mean_degree,
                    replicate_id=replicate_id,
                    pair_id=pair_id,
                    threshold_parameter_seed=threshold_parameter_seed,
                    ising_parameter_seed=ising_parameter_seed,
                )
    finally:
        progress.close()

    for split, paths in manifest.items():
        if len(paths) != graph_counts[split] or len(paths) != len(set(paths)):
            raise ValueError(f"manifest split {split} has an invalid graph count")
        if any("\\" in path or Path(path).is_absolute() for path in paths):
            raise ValueError(f"manifest split {split} contains a non-POSIX path")
    for pair_id, records in test_pair_records.items():
        if {record["source_num_nodes"] for record in records} != set(
            PAIRED_TEST_SCALES
        ):
            raise ValueError(f"pair {pair_id} does not cover all four test scales")
        for field in ("graph_family", "target_mean_degree", "replicate_id"):
            if len({record[field] for record in records}) != 1:
                raise ValueError(f"pair {pair_id} does not share {field}")
        for field in ("threshold_parameter_seed", "ising_parameter_seed"):
            if len({record[field] for record in records}) != 1:
                raise ValueError(f"pair {pair_id} does not share {field}")
        for field in (
            "graph_seed",
            "permutation_seed",
            "threshold_trajectory_seed",
            "voter_trajectory_seed",
            "sis_trajectory_seed",
            "ising_trajectory_seed",
        ):
            if len({record[field] for record in records}) != len(
                PAIRED_TEST_SCALES
            ):
                raise ValueError(f"pair {pair_id} reuses {field} across scales")

    summary = {
        "dataset_version": DATASET_VERSION,
        "dataset_seed": dataset_seed,
        "train_source_num_nodes": TRAIN_SOURCE_NUM_NODES,
        "graph_count": graph_counts,
        "sample_count_by_dynamics_expansion": {
            split: count * 4 for split, count in graph_counts.items()
        },
        "mean_degree_regimes": list(MEAN_DEGREE_REGIMES),
        "graph_families": list(GRAPH_FAMILIES),
        "test_pair_count": 36,
        "paired_test_scales": list(PAIRED_TEST_SCALES),
        "paired_fields": [
            "graph_family",
            "target_mean_degree",
            "replicate_id",
            "dynamics parameter conditions",
        ],
        "independent_fields": [
            "graph_seed",
            "permutation_seed",
            "trajectory randomness",
        ],
        "num_steps": NUM_STEPS,
        "support_rollouts": SUPPORT_ROLLOUTS,
        "query_rollouts": QUERY_ROLLOUTS,
        "support_observations": SUPPORT_OBSERVATIONS,
        "query_observations": QUERY_OBSERVATIONS,
        "support_query_disjoint": True,
        "source_num_nodes": {
            "train": 500,
            "validation": 500,
            "test_n100": 100,
            "test_n200": 200,
            "test_n500": 500,
            "test_n1000": 1000,
        },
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
    parser = argparse.ArgumentParser(description="Generate large_discrete_v1")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DATASET_SEED)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    generate_dataset(args.output_dir, args.seed)


if __name__ == "__main__":
    main()
