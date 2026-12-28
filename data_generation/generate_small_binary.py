"""Generate the small_binary dataset (15 binary dynamics, 500 rollouts x 30 steps)."""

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
    NUM_ROLLOUTS,
    NUM_STEPS,
    generate_and_save_binary_graph,
)
from data_generation.graph_generation import GRAPH_FAMILIES  # noqa: E402


DATASET_VERSION = "small_binary_v1"
DATASET_SEED = 20261228
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data_generation" / "data" / "small_binary"

SMALL_NODE_DEGREES: dict[int, tuple[int, ...]] = {
    10: (2, 4),
    15: (2, 4, 6),
    20: (2, 4, 6, 8),
    30: (2, 4, 6, 8, 12),
    50: (2, 4, 6, 8, 12, 16),
}

DEFAULT_SPLIT_GRAPH_COUNTS: dict[str, int] = {
    "train": 10_000,
    "validation": 1_000,
    "test": 1_000,
}

SPLIT_CODES: dict[str, int] = {
    "train": 1,
    "validation": 2,
    "test": 3,
}


def _small_cells() -> list[tuple[int, str, int]]:
    """Return the 60 (source_num_nodes, graph_family, target_mean_degree) cells."""
    return [
        (source_num_nodes, graph_family, target_mean_degree)
        for source_num_nodes, degrees in SMALL_NODE_DEGREES.items()
        for graph_family in GRAPH_FAMILIES
        for target_mean_degree in degrees
    ]


def allocate_graphs_across_cells(
    total_graphs: int,
    num_cells: int,
    dataset_seed: int,
    split: str,
) -> list[int]:
    """Allocate total_graphs evenly across cells using quotient + seeded remainder."""
    if total_graphs < 0:
        raise ValueError("total_graphs must be non-negative")
    base, remainder = divmod(total_graphs, num_cells)
    counts = [base] * num_cells
    if remainder > 0:
        rng = np.random.default_rng(
            np.random.SeedSequence([dataset_seed, SPLIT_CODES[split], 0])
        )
        extra_cells = rng.permutation(num_cells)[:remainder]
        for cell_idx in extra_cells:
            counts[int(cell_idx)] += 1
    return counts


def _build_split_tasks(
    *,
    output_dir: Path,
    split: str,
    total_graphs: int,
    dataset_seed: int,
    num_rollouts: int,
    num_steps: int,
) -> list[dict[str, Any]]:
    cells = _small_cells()
    counts = allocate_graphs_across_cells(
        total_graphs=total_graphs,
        num_cells=len(cells),
        dataset_seed=dataset_seed,
        split=split,
    )
    split_code = SPLIT_CODES[split]
    tasks: list[dict[str, Any]] = []
    for cell_idx, ((source_num_nodes, graph_family, target_mean_degree), count) in enumerate(
        zip(cells, counts)
    ):
        for replicate_id in range(count):
            graph_id = (
                f"{graph_family}_n{source_num_nodes}_"
                f"k{target_mean_degree}_r{replicate_id:04d}"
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
                    "pair_id": -1,
                    "topology_entropy": topology_entropy,
                    "dynamics_param_entropies": param_entropies,
                    "dynamics_traj_entropies": traj_entropies,
                    "minimum_num_nodes": 2,
                    "num_rollouts": num_rollouts,
                    "num_steps": num_steps,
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
    )


def _write_manifest(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def _update_dataset_summary(
    output_dir: Path,
    dataset_seed: int,
    num_rollouts: int,
    num_steps: int,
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

    summary.update(
        {
            "dataset_version": DATASET_VERSION,
            "dataset_seed": int(dataset_seed),
            "graph_families": list(GRAPH_FAMILIES),
            "node_degree_protocol": {
                str(num_nodes): list(degrees)
                for num_nodes, degrees in SMALL_NODE_DEGREES.items()
            },
            "dynamics": list(BINARY_DYNAMICS),
            "num_dynamics": len(BINARY_DYNAMICS),
            "num_rollouts": int(num_rollouts),
            "num_steps": int(num_steps),
            "state_shape": [int(num_rollouts), int(num_steps) + 1, "N"],
            "state_dtype": "uint8",
            "graph_count": graph_count,
            "sample_count": sample_count,
            "actual_num_nodes": actual_num_nodes,
        }
    )
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)


def generate_small_binary_dataset(
    *,
    output_dir: Path,
    dataset_seed: int,
    splits: tuple[str, ...],
    split_graph_counts: dict[str, int],
    num_rollouts: int = NUM_ROLLOUTS,
    num_steps: int = NUM_STEPS,
    workers: int = 1,
) -> None:
    if dataset_seed < 0:
        raise ValueError("dataset_seed must be non-negative")
    if workers <= 0:
        raise ValueError("workers must be a positive integer")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    split_records: dict[str, list[dict[str, Any]]] = {}

    for split in splits:
        if split not in SPLIT_CODES:
            raise ValueError(f"unsupported small split: {split!r}")
        tasks = _build_split_tasks(
            output_dir=output_dir,
            split=split,
            total_graphs=split_graph_counts[split],
            dataset_seed=dataset_seed,
            num_rollouts=num_rollouts,
            num_steps=num_steps,
        )
        records: list[dict[str, Any]] = []
        progress = tqdm(
            total=len(tasks),
            desc=f"Generate small_binary/{split}",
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
                    for record in executor.map(_run_task, tasks, chunksize=4):
                        records.append(record)
                        progress.update(1)
        finally:
            progress.close()

        _write_manifest(output_dir / split / "manifest.jsonl", records)
        split_records[split] = records

    _update_dataset_summary(
        output_dir=output_dir,
        dataset_seed=dataset_seed,
        num_rollouts=num_rollouts,
        num_steps=num_steps,
        split_records=split_records,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the small_binary dataset with 15 binary dynamics."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DATASET_SEED)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "validation", "test"),
        default=["train", "validation", "test"],
    )
    parser.add_argument(
        "--train-graphs",
        type=int,
        default=DEFAULT_SPLIT_GRAPH_COUNTS["train"],
    )
    parser.add_argument(
        "--validation-graphs",
        type=int,
        default=DEFAULT_SPLIT_GRAPH_COUNTS["validation"],
    )
    parser.add_argument(
        "--test-graphs",
        type=int,
        default=DEFAULT_SPLIT_GRAPH_COUNTS["test"],
    )
    parser.add_argument("--num-rollouts", type=int, default=NUM_ROLLOUTS)
    parser.add_argument("--num-steps", type=int, default=NUM_STEPS)
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    split_graph_counts = {
        "train": args.train_graphs,
        "validation": args.validation_graphs,
        "test": args.test_graphs,
    }
    generate_small_binary_dataset(
        output_dir=args.output_dir,
        dataset_seed=args.seed,
        splits=tuple(dict.fromkeys(args.splits)),
        split_graph_counts=split_graph_counts,
        num_rollouts=args.num_rollouts,
        num_steps=args.num_steps,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
