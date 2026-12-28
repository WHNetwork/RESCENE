"""Shared task execution, seed derivation, manifest, and summary helpers for binary datasets."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from data_generation.binary_dynamics import (
    BINARY_DYNAMICS,
    BINARY_DYNAMICS_STREAM_IDS,
    NODE_LEVEL_PARAMETER_DYNAMICS,
    NUM_ROLLOUTS,
    NUM_STEPS,
    generate_and_save_binary_graph,
)


@dataclass(frozen=True)
class BinaryGraphTask:
    """Compact specification for generating one base graph and all 14 binary dynamics."""

    output_dir: str
    split: str
    graph_id: str
    graph_family: str
    source_num_nodes: int
    target_mean_degree: int
    replicate_id: int
    pair_id: int
    dataset_seed: int
    split_code: int
    cell_idx: int
    paired_param_domain_code: int | None = None
    minimum_num_nodes: int = 2
    num_rollouts: int = NUM_ROLLOUTS
    num_steps: int = NUM_STEPS
    inference_rollouts: int | None = None
    evaluation_rollouts: int | None = None


def _derive_task_entropies(
    task: BinaryGraphTask,
) -> tuple[
    list[int],
    list[int],
    dict[str, list[int]],
    dict[str, list[int]],
    dict[str, list[int]],
]:
    """Derive the five independent SeedSequence entropy streams lazily at task execution time."""
    if task.paired_param_domain_code is not None:
        base = [task.dataset_seed, task.split_code, task.pair_id]
        topology_entropy = [*base, 1]
        permutation_entropy = [*base, 2]
        param_entropies = {
            dyn: (
                [*base, 3, BINARY_DYNAMICS_STREAM_IDS[dyn]]
                if dyn in NODE_LEVEL_PARAMETER_DYNAMICS
                else [
                    task.dataset_seed,
                    task.paired_param_domain_code,
                    task.pair_id,
                    BINARY_DYNAMICS_STREAM_IDS[dyn],
                ]
            )
            for dyn in BINARY_DYNAMICS
        }
    else:
        base = [task.dataset_seed, task.split_code, task.cell_idx, task.replicate_id]
        topology_entropy = [*base, 1]
        permutation_entropy = [*base, 2]
        param_entropies = {
            dyn: [*base, 3, BINARY_DYNAMICS_STREAM_IDS[dyn]]
            for dyn in BINARY_DYNAMICS
        }

    init_entropies = {
        dyn: [*base, 4, BINARY_DYNAMICS_STREAM_IDS[dyn]]
        for dyn in BINARY_DYNAMICS
    }
    evol_entropies = {
        dyn: [*base, 5, BINARY_DYNAMICS_STREAM_IDS[dyn]]
        for dyn in BINARY_DYNAMICS
    }
    return (
        topology_entropy,
        permutation_entropy,
        param_entropies,
        init_entropies,
        evol_entropies,
    )


def run_binary_graph_task(task: BinaryGraphTask) -> dict[str, Any]:
    """Execute one base-graph generation task."""
    (
        topology_entropy,
        permutation_entropy,
        param_entropies,
        init_entropies,
        evol_entropies,
    ) = _derive_task_entropies(task)
    return generate_and_save_binary_graph(
        output_dir=Path(task.output_dir),
        split=task.split,
        graph_id=task.graph_id,
        graph_family=task.graph_family,
        source_num_nodes=task.source_num_nodes,
        target_mean_degree=task.target_mean_degree,
        replicate_id=task.replicate_id,
        pair_id=task.pair_id,
        topology_entropy=topology_entropy,
        permutation_entropy=permutation_entropy,
        dynamics_param_entropies=param_entropies,
        dynamics_init_entropies=init_entropies,
        dynamics_evol_entropies=evol_entropies,
        minimum_num_nodes=task.minimum_num_nodes,
        num_rollouts=task.num_rollouts,
        num_steps=task.num_steps,
        inference_rollouts=task.inference_rollouts,
        evaluation_rollouts=task.evaluation_rollouts,
    )


def execute_split_tasks(
    tasks: list[BinaryGraphTask],
    *,
    output_dir: Path,
    split: str,
    desc: str,
    workers: int,
    chunksize: int = 1,
) -> list[dict[str, Any]]:
    """Run all tasks for one split and write <output_dir>/<split>/manifest.jsonl."""
    records: list[dict[str, Any]] = []
    progress = tqdm(
        total=len(tasks),
        desc=desc,
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    try:
        if workers == 1:
            for task in tasks:
                records.append(run_binary_graph_task(task))
                progress.update(1)
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                for record in executor.map(run_binary_graph_task, tasks, chunksize=chunksize):
                    records.append(record)
                    progress.update(1)
    finally:
        progress.close()

    manifest_path = output_dir / split / "manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    return records


def build_split_summary(
    records: list[dict[str, Any]],
    *,
    dataset_seed: int,
    num_rollouts: int,
    num_steps: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build per-split summary metadata from manifest records."""
    node_values = [int(record["num_nodes"]) for record in records]
    entry: dict[str, Any] = {
        "dataset_seed": int(dataset_seed),
        "graph_count": len(records),
        "sample_count": len(records) * len(BINARY_DYNAMICS),
        "num_rollouts": int(num_rollouts),
        "num_steps": int(num_steps),
        "state_shape": [int(num_rollouts), int(num_steps) + 1, "N"],
        "state_dtype": "uint8",
        "dynamics": list(BINARY_DYNAMICS),
        "num_dynamics": len(BINARY_DYNAMICS),
        "actual_num_nodes": {
            "min": min(node_values) if node_values else 0,
            "mean": float(np.mean(node_values)) if node_values else 0.0,
            "max": max(node_values) if node_values else 0,
        },
    }
    if extra:
        entry.update(extra)
    return entry


def update_dataset_summary(
    output_dir: Path,
    *,
    static_fields: dict[str, Any],
    split_summaries: dict[str, dict[str, Any]],
) -> None:
    """Merge updated per-split summaries into dataset_summary.json, keeping untouched splits."""
    summary_path = output_dir / "dataset_summary.json"
    if summary_path.is_file():
        with summary_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
    else:
        existing = {}

    splits = dict(existing.get("splits", {}))
    splits.update(split_summaries)
    summary = {**static_fields, "splits": splits}
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)
