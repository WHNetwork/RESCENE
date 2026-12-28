"""Generate the paired-scale large_binary dataset (15 binary dynamics, 500 rollouts x 30 steps)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
from pathlib import Path
from typing import Any

# Prevent BLAS thread oversubscription when using multiprocessing workers.
for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.binary_dynamics import (  # noqa: E402
    BINARY_DYNAMICS,
    LARGE_EVALUATION_ROLLOUTS,
    LARGE_INFERENCE_ROLLOUTS,
    NUM_ROLLOUTS,
    NUM_STEPS,
    generate_and_save_binary_graph,
)
from data_generation.graph_generation import GRAPH_FAMILIES  # noqa: E402


DATASET_VERSION = "large_binary_v1"
DATASET_SEED = 20261229
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data_generation" / "data" / "large_binary"

MEAN_DEGREE_REGIMES: tuple[int, ...] = (2, 4, 6, 8, 12, 16)
TRAIN_SOURCE_NUM_NODES = 500
TRAIN_GRAPHS_PER_CELL = 6
VALIDATION_GRAPHS_PER_CELL = 2
TEST_GRAPHS_PER_CELL = 10
PAIRED_TEST_SCALES: tuple[int, ...] = (100, 200, 500, 1000)
LARGE_MINIMUM_NUM_NODES = 20

ALL_SPLITS: tuple[str, ...] = (
    "train",
    "validation",
    "test_n100",
    "test_n200",
    "test_n500",
    "test_n1000",
)

SPLIT_SPECS: dict[str, tuple[int, int, bool]] = {
    "train": (1, TRAIN_SOURCE_NUM_NODES, False),
    "validation": (2, TRAIN_SOURCE_NUM_NODES, False),
    "test_n100": (3, 100, True),
    "test_n200": (4, 200, True),
    "test_n500": (5, 500, True),
    "test_n1000": (6, 1000, True),
}

PAIRED_PARAM_DOMAIN_CODE = 1000


def _build_split_tasks(
    *,
    output_dir: Path,
    split: str,
    dataset_seed: int,
    train_graphs_per_cell: int,
    validation_graphs_per_cell: int,
    test_graphs_per_cell: int,
    num_rollouts: int,
    num_steps: int,
    inference_rollouts: int,
    evaluation_rollouts: int,
) -> list[dict[str, Any]]:
    split_code, source_num_nodes, is_paired_test = SPLIT_SPECS[split]
    if split == "train":
        graphs_per_cell = train_graphs_per_cell
    elif split == "validation":
        graphs_per_cell = validation_graphs_per_cell
    else:
        graphs_per_cell = test_graphs_per_cell

    tasks: list[dict[str, Any]] = []
    pair_counter = 0
    for family_idx, graph_family in enumerate(GRAPH_FAMILIES):
        for degree_idx, target_mean_degree in enumerate(MEAN_DEGREE_REGIMES):
            cell_idx = family_idx * len(MEAN_DEGREE_REGIMES) + degree_idx
            for replicate_id in range(graphs_per_cell):
                if is_paired_test:
                    pair_id = pair_counter
                    pair_counter += 1
                    graph_id = (
                        f"{graph_family}_srcn{source_num_nodes}_"
                        f"k{target_mean_degree}_p{pair_id:03d}"
                    )
                    topology_entropy = [dataset_seed, split_code, pair_id, 1]
                    # Scale-independent dynamics parameter draws are shared across test scales
                    # for the same pair_id; degree-dependent terms are recomputed per graph.
                    param_entropies = [
                        [dataset_seed, PAIRED_PARAM_DOMAIN_CODE, pair_id, dyn_idx]
                        for dyn_idx in range(len(BINARY_DYNAMICS))
                    ]
                    traj_entropies = [
                        [dataset_seed, split_code, pair_id, 3, dyn_idx]
                        for dyn_idx in range(len(BINARY_DYNAMICS))
                    ]
                else:
                    pair_id = -1
                    graph_id = (
                        f"{graph_family}_srcn{source_num_nodes}_"
                        f"k{target_mean_degree}_r{replicate_id:02d}"
                    )
                    topology_entropy = [dataset_seed, split_code, cell_idx, replicate_id, 1]
                    param_entropies = [
                        [dataset_seed, split_code, cell_idx, replicate_id, 2, dyn_idx]
                        for dyn_idx in range(len(BINARY_DYNAMICS))
                    ]
                    traj_entropies = [
                        [dataset_seed, split_code, cell_idx, replicate_id, 3, dyn_idx]
                        for dyn_idx in range(len(BINARY_DYNAMICS))
                    ]

                tasks.append(
                    {
                        "output_dir": str(output_dir),
                        "split": split,
                        "graph_id": graph_id,
                        "graph_family": graph_family,
                        "source_num_nodes": source_num_nodes,
                        "target_mean_degree": target_mean_degree,
                        "replicate_id": replicate_id,
                        "pair_id": pair_id,
                        "topology_entropy": topology_entropy,
                        "dynamics_param_entropies": param_entropies,
                        "dynamics_traj_entropies": traj_entropies,
                        "minimum_num_nodes": LARGE_MINIMUM_NUM_NODES,
                        "num_rollouts": num_rollouts,
                        "num_steps": num_steps,
                        "inference_rollouts": inference_rollouts,
                        "evaluation_rollouts": evaluation_rollouts,
                    }
                )
    return tasks


def _run_task(task: dict[str, Any]) -> dict[str, Any]:
    return generate_and_save_binary_graph(
        output_dir=Path(task["output_dir"]),
        split=task["split"],
        graph_id=task["graph_id"],
        graph_family=task["graph_family"],
        source_num_nodes=task["source_num_nodes"],
        target_mean_degree=task["target_mean_degree"],
        replicate_id=task["replicate_id"],
        pair_id=task["pair_id"],
        topology_entropy=task["topology_entropy"],
        dynamics_param_entropies=task["dynamics_param_entropies"],
        dynamics_traj_entropies=task["dynamics_traj_entropies"],
        minimum_num_nodes=task["minimum_num_nodes"],
        num_rollouts=task["num_rollouts"],
        num_steps=task["num_steps"],
        inference_rollouts=task["inference_rollouts"],
        evaluation_rollouts=task["evaluation_rollouts"],
    )


def _write_manifest(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def _update_dataset_summary(
    output_dir: Path,
    dataset_seed: int,
    test_graphs_per_cell: int,
    num_rollouts: int,
    num_steps: int,
    inference_rollouts: int,
    evaluation_rollouts: int,
    split_records: dict[str, list[dict[str, Any]]],
) -> None:
    summary_path = output_dir / "dataset_summary.json"
    if summary_path.is_file():
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
    else:
        summary = {}

    graph_count = dict(summary.get("graph_count", {}))
    sample_count = dict(summary.get("sample_count", {}))
    actual_num_nodes = dict(summary.get("actual_num_nodes", {}))

    for split, records in split_records.items():
        node_values = [int(record["num_nodes"]) for record in records]
        graph_count[split] = len(records)
        sample_count[split] = len(records) * len(BINARY_DYNAMICS)
        actual_num_nodes[split] = {
            "min": min(node_values) if node_values else 0,
            "mean": float(np.mean(node_values)) if node_values else 0.0,
            "max": max(node_values) if node_values else 0,
        }

    test_pair_count = len(GRAPH_FAMILIES) * len(MEAN_DEGREE_REGIMES) * test_graphs_per_cell
    summary.update(
        {
            "dataset_version": DATASET_VERSION,
            "dataset_seed": int(dataset_seed),
            "graph_families": list(GRAPH_FAMILIES),
            "mean_degree_regimes": list(MEAN_DEGREE_REGIMES),
            "paired_test_scales": list(PAIRED_TEST_SCALES),
            "test_pair_count": int(test_pair_count),
            "minimum_num_nodes": LARGE_MINIMUM_NUM_NODES,
            "dynamics": list(BINARY_DYNAMICS),
            "num_dynamics": len(BINARY_DYNAMICS),
            "num_rollouts": int(num_rollouts),
            "num_steps": int(num_steps),
            "inference_rollouts": int(inference_rollouts),
            "evaluation_rollouts": int(evaluation_rollouts),
            "state_shape": [int(num_rollouts), int(num_steps) + 1, "N"],
            "state_dtype": "uint8",
            "source_num_nodes": {
                split: spec[1] for split, spec in SPLIT_SPECS.items()
            },
            "graph_count": graph_count,
            "sample_count": sample_count,
            "actual_num_nodes": actual_num_nodes,
        }
    )
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)


def generate_large_binary_dataset(
    *,
    output_dir: Path,
    dataset_seed: int,
    splits: tuple[str, ...],
    train_graphs_per_cell: int = TRAIN_GRAPHS_PER_CELL,
    validation_graphs_per_cell: int = VALIDATION_GRAPHS_PER_CELL,
    test_graphs_per_cell: int = TEST_GRAPHS_PER_CELL,
    num_rollouts: int = NUM_ROLLOUTS,
    num_steps: int = NUM_STEPS,
    inference_rollouts: int = LARGE_INFERENCE_ROLLOUTS,
    evaluation_rollouts: int = LARGE_EVALUATION_ROLLOUTS,
    workers: int = 1,
) -> None:
    if dataset_seed < 0:
        raise ValueError("dataset_seed must be non-negative")
    if workers <= 0:
        raise ValueError("workers must be a positive integer")
    if inference_rollouts + evaluation_rollouts != num_rollouts:
        raise ValueError("inference_rollouts + evaluation_rollouts must equal num_rollouts")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    split_records: dict[str, list[dict[str, Any]]] = {}

    for split in splits:
        if split not in SPLIT_SPECS:
            raise ValueError(f"unsupported large split: {split!r}")
        tasks = _build_split_tasks(
            output_dir=output_dir,
            split=split,
            dataset_seed=dataset_seed,
            train_graphs_per_cell=train_graphs_per_cell,
            validation_graphs_per_cell=validation_graphs_per_cell,
            test_graphs_per_cell=test_graphs_per_cell,
            num_rollouts=num_rollouts,
            num_steps=num_steps,
            inference_rollouts=inference_rollouts,
            evaluation_rollouts=evaluation_rollouts,
        )
        records: list[dict[str, Any]] = []
        progress = tqdm(
            total=len(tasks),
            desc=f"Generate large_binary/{split}",
            ncols=120,
            dynamic_ncols=False,
            ascii=True,
            leave=True,
        )
        try:
            if workers == 1:
                for task in tasks:
                    records.append(_run_task(task))
                    progress.update(1)
            else:
                with ProcessPoolExecutor(max_workers=workers) as executor:
                    for record in executor.map(_run_task, tasks, chunksize=1):
                        records.append(record)
                        progress.update(1)
        finally:
            progress.close()

        _write_manifest(output_dir / split / "manifest.jsonl", records)
        split_records[split] = records

    _update_dataset_summary(
        output_dir=output_dir,
        dataset_seed=dataset_seed,
        test_graphs_per_cell=test_graphs_per_cell,
        num_rollouts=num_rollouts,
        num_steps=num_steps,
        inference_rollouts=inference_rollouts,
        evaluation_rollouts=evaluation_rollouts,
        split_records=split_records,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the paired-scale large_binary dataset with 15 binary dynamics."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DATASET_SEED)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=ALL_SPLITS,
        default=list(ALL_SPLITS),
    )
    parser.add_argument("--train-graphs-per-cell", type=int, default=TRAIN_GRAPHS_PER_CELL)
    parser.add_argument(
        "--validation-graphs-per-cell",
        type=int,
        default=VALIDATION_GRAPHS_PER_CELL,
    )
    parser.add_argument("--test-graphs-per-cell", type=int, default=TEST_GRAPHS_PER_CELL)
    parser.add_argument("--num-rollouts", type=int, default=NUM_ROLLOUTS)
    parser.add_argument("--num-steps", type=int, default=NUM_STEPS)
    parser.add_argument(
        "--inference-rollouts",
        type=int,
        default=LARGE_INFERENCE_ROLLOUTS,
    )
    parser.add_argument(
        "--evaluation-rollouts",
        type=int,
        default=LARGE_EVALUATION_ROLLOUTS,
    )
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    generate_large_binary_dataset(
        output_dir=args.output_dir,
        dataset_seed=args.seed,
        splits=tuple(dict.fromkeys(args.splits)),
        train_graphs_per_cell=args.train_graphs_per_cell,
        validation_graphs_per_cell=args.validation_graphs_per_cell,
        test_graphs_per_cell=args.test_graphs_per_cell,
        num_rollouts=args.num_rollouts,
        num_steps=args.num_steps,
        inference_rollouts=args.inference_rollouts,
        evaluation_rollouts=args.evaluation_rollouts,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
