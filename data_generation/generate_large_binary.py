"""Generate the paired-scale large_binary dataset (14 binary dynamics, 500 rollouts x 30 steps)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Prevent BLAS thread oversubscription when using multiprocessing workers.
for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")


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
    LARGE_EVALUATION_ROLLOUTS,
    LARGE_INFERENCE_ROLLOUTS,
    NUM_ROLLOUTS,
    NUM_STEPS,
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
PAIRED_PARAM_DOMAIN_CODE = 1000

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
) -> list[BinaryGraphTask]:
    split_code, source_num_nodes, is_paired_test = SPLIT_SPECS[split]
    if split == "train":
        graphs_per_cell = train_graphs_per_cell
    elif split == "validation":
        graphs_per_cell = validation_graphs_per_cell
    else:
        graphs_per_cell = test_graphs_per_cell

    output_str = str(output_dir)
    tasks: list[BinaryGraphTask] = []
    pair_counter = 0
    for family_idx, graph_family in enumerate(GRAPH_FAMILIES):
        for degree_idx, target_mean_degree in enumerate(MEAN_DEGREE_REGIMES):
            cell_idx = family_idx * len(MEAN_DEGREE_REGIMES) + degree_idx
            for replicate_id in range(graphs_per_cell):
                if is_paired_test:
                    pair_id = pair_counter
                    pair_counter += 1
                    graph_id = f"{graph_family}_srcn{source_num_nodes}_k{target_mean_degree}_p{pair_id:03d}"
                    paired_domain = PAIRED_PARAM_DOMAIN_CODE
                else:
                    pair_id = -1
                    graph_id = f"{graph_family}_srcn{source_num_nodes}_k{target_mean_degree}_r{replicate_id:02d}"
                    paired_domain = None

                tasks.append(
                    BinaryGraphTask(
                        output_dir=output_str,
                        split=split,
                        graph_id=graph_id,
                        graph_family=graph_family,
                        source_num_nodes=source_num_nodes,
                        target_mean_degree=target_mean_degree,
                        replicate_id=replicate_id,
                        pair_id=pair_id,
                        dataset_seed=dataset_seed,
                        split_code=split_code,
                        cell_idx=cell_idx,
                        paired_param_domain_code=paired_domain,
                        minimum_num_nodes=LARGE_MINIMUM_NUM_NODES,
                        num_rollouts=num_rollouts,
                        num_steps=num_steps,
                        inference_rollouts=inference_rollouts,
                        evaluation_rollouts=evaluation_rollouts,
                    )
                )
    return tasks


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
    if dataset_seed < 0 or workers <= 0:
        raise ValueError("dataset_seed must be non-negative and workers positive")
    if inference_rollouts + evaluation_rollouts != num_rollouts:
        raise ValueError("inference_rollouts + evaluation_rollouts must equal num_rollouts")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    split_summaries: dict[str, dict] = {}

    for split in splits:
        _, source_num_nodes, is_paired_test = SPLIT_SPECS[split]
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
        records = execute_split_tasks(
            tasks,
            output_dir=output_dir,
            split=split,
            desc=f"Generate large_binary/{split}",
            workers=workers,
            chunksize=1,
        )
        pair_ids = [int(rec["pair_id"]) for rec in records if int(rec["pair_id"]) >= 0]
        split_summaries[split] = build_split_summary(
            records,
            dataset_seed=dataset_seed,
            num_rollouts=num_rollouts,
            num_steps=num_steps,
            extra={
                "source_num_nodes": int(source_num_nodes),
                "inference_rollouts": int(inference_rollouts),
                "evaluation_rollouts": int(evaluation_rollouts),
                "paired_test": bool(is_paired_test),
                "pair_id_count": len(pair_ids),
                "pair_id_range": [min(pair_ids), max(pair_ids)] if pair_ids else None,
            },
        )

    update_dataset_summary(
        output_dir,
        static_fields={
            "dataset_version": DATASET_VERSION,
            "graph_families": list(GRAPH_FAMILIES),
            "mean_degree_regimes": list(MEAN_DEGREE_REGIMES),
            "paired_test_scales": list(PAIRED_TEST_SCALES),
            "minimum_num_nodes": LARGE_MINIMUM_NUM_NODES,
        },
        split_summaries=split_summaries,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the paired-scale large_binary dataset with 14 binary dynamics."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DATASET_SEED)
    parser.add_argument("--splits", nargs="+", choices=ALL_SPLITS, default=list(ALL_SPLITS))
    parser.add_argument("--train-graphs-per-cell", type=int, default=TRAIN_GRAPHS_PER_CELL)
    parser.add_argument(
        "--validation-graphs-per-cell",
        type=int,
        default=VALIDATION_GRAPHS_PER_CELL,
    )
    parser.add_argument("--test-graphs-per-cell", type=int, default=TEST_GRAPHS_PER_CELL)
    parser.add_argument("--num-rollouts", type=int, default=NUM_ROLLOUTS)
    parser.add_argument("--num-steps", type=int, default=NUM_STEPS)
    parser.add_argument("--inference-rollouts", type=int, default=LARGE_INFERENCE_ROLLOUTS)
    parser.add_argument("--evaluation-rollouts", type=int, default=LARGE_EVALUATION_ROLLOUTS)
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
