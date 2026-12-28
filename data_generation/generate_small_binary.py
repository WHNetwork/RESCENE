"""Generate the small_binary dataset (14 binary dynamics, 500 rollouts x 30 steps)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Prevent BLAS thread oversubscription when using multiprocessing workers.
for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.binary_common import (  # noqa: E402
    BinaryGraphTask,
    build_split_summary,
    execute_split_tasks,
    update_dataset_summary,
)
from data_generation.binary_dynamics import (  # noqa: E402
    NUM_ROLLOUTS,
    NUM_STEPS,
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
    base, remainder = divmod(total_graphs, num_cells)
    counts = [base] * num_cells
    if remainder > 0:
        rng = np.random.default_rng(
            np.random.SeedSequence([dataset_seed, SPLIT_CODES[split], 0])
        )
        for cell_idx in rng.permutation(num_cells)[:remainder]:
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
) -> list[BinaryGraphTask]:
    cells = _small_cells()
    counts = allocate_graphs_across_cells(total_graphs, len(cells), dataset_seed, split)
    split_code = SPLIT_CODES[split]
    output_str = str(output_dir)

    tasks: list[BinaryGraphTask] = []
    for cell_idx, ((source_num_nodes, graph_family, target_mean_degree), count) in enumerate(
        zip(cells, counts)
    ):
        for replicate_id in range(count):
            tasks.append(
                BinaryGraphTask(
                    output_dir=output_str,
                    split=split,
                    graph_id=f"{graph_family}_n{source_num_nodes}_k{target_mean_degree}_r{replicate_id:04d}",
                    graph_family=graph_family,
                    source_num_nodes=source_num_nodes,
                    target_mean_degree=target_mean_degree,
                    replicate_id=replicate_id,
                    pair_id=-1,
                    dataset_seed=dataset_seed,
                    split_code=split_code,
                    cell_idx=cell_idx,
                    minimum_num_nodes=2,
                    num_rollouts=num_rollouts,
                    num_steps=num_steps,
                )
            )
    return tasks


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
    if dataset_seed < 0 or workers <= 0:
        raise ValueError("dataset_seed must be non-negative and workers positive")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    split_summaries: dict[str, dict] = {}

    for split in splits:
        tasks = _build_split_tasks(
            output_dir=output_dir,
            split=split,
            total_graphs=split_graph_counts[split],
            dataset_seed=dataset_seed,
            num_rollouts=num_rollouts,
            num_steps=num_steps,
        )
        records = execute_split_tasks(
            tasks,
            output_dir=output_dir,
            split=split,
            desc=f"Generate small_binary/{split}",
            workers=workers,
            chunksize=4,
        )
        split_summaries[split] = build_split_summary(
            records,
            dataset_seed=dataset_seed,
            num_rollouts=num_rollouts,
            num_steps=num_steps,
        )

    update_dataset_summary(
        output_dir,
        static_fields={
            "dataset_version": DATASET_VERSION,
            "graph_families": list(GRAPH_FAMILIES),
            "node_degree_protocol": {
                str(num_nodes): list(degrees)
                for num_nodes, degrees in SMALL_NODE_DEGREES.items()
            },
        },
        split_summaries=split_summaries,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the small_binary dataset with 14 binary dynamics."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DATASET_SEED)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "validation", "test"),
        default=["train", "validation", "test"],
    )
    parser.add_argument("--train-graphs", type=int, default=DEFAULT_SPLIT_GRAPH_COUNTS["train"])
    parser.add_argument(
        "--validation-graphs",
        type=int,
        default=DEFAULT_SPLIT_GRAPH_COUNTS["validation"],
    )
    parser.add_argument("--test-graphs", type=int, default=DEFAULT_SPLIT_GRAPH_COUNTS["test"])
    parser.add_argument("--num-rollouts", type=int, default=NUM_ROLLOUTS)
    parser.add_argument("--num-steps", type=int, default=NUM_STEPS)
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    generate_small_binary_dataset(
        output_dir=args.output_dir,
        dataset_seed=args.seed,
        splits=tuple(dict.fromkeys(args.splits)),
        split_graph_counts={
            "train": args.train_graphs,
            "validation": args.validation_graphs,
            "test": args.test_graphs,
        },
        num_rollouts=args.num_rollouts,
        num_steps=args.num_steps,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
