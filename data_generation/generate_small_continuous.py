"""Generate small_continuous_v1 from the existing small discrete graphs."""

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

from data_generation.continuous_dynamics_generation import (  # noqa: E402
    MAX_SEED,
    NUM_STEPS,
    QUERY_OBSERVATIONS,
    QUERY_ROLLOUTS,
    SUPPORT_OBSERVATIONS,
    SUPPORT_ROLLOUTS,
    generate_continuous_dynamics_data,
    validate_continuous_dynamics_sample,
)
from data_generation.graph_generation import validate_graph_sample  # noqa: E402


DATASET_VERSION = "small_continuous_v1"
SOURCE_GRAPH_DATASET = "small_discrete_v1"
DATASET_SEED = 20260903
DEFAULT_SOURCE_DIR = (
    PROJECT_ROOT / "data_generation" / "data" / "small_discrete"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "data_generation" / "data" / "small_continuous"
)
DYNAMICS = ("spring", "mmk", "kuramoto", "cml")
GRAPH_METADATA_FIELDS = (
    "adjacency",
    "source_num_nodes",
    "num_nodes",
    "graph_family",
    "target_mean_degree",
    "graph_seed",
    "permutation_seed",
    "node_permutation",
    "lcc_source_nodes",
    "actual_num_edges",
    "actual_mean_degree",
    "edge_density",
    "degree_variance",
    "maximum_degree",
    "ba_attachment_edges",
    "ws_rewiring_probability",
    "wl_hash",
    "graph_generation_attempt",
)


def _draw_unique_seed(
    rng: np.random.Generator,
    used_seeds: set[int],
) -> int:
    while True:
        seed = int(rng.integers(0, MAX_SEED))
        if seed not in used_seeds:
            used_seeds.add(seed)
            return seed


def _continuous_seeds(
    rng: np.random.Generator,
    used_seeds: set[int],
) -> dict[str, int]:
    return {
        "spring_trajectory_seed": _draw_unique_seed(rng, used_seeds),
        "mmk_trajectory_seed": _draw_unique_seed(rng, used_seeds),
        "kuramoto_parameter_seed": _draw_unique_seed(rng, used_seeds),
        "kuramoto_trajectory_seed": _draw_unique_seed(rng, used_seeds),
        "cml_trajectory_seed": _draw_unique_seed(rng, used_seeds),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)


def _validate_sample(data: dict[str, Any], split: str) -> None:
    if str(np.asarray(data["dataset_version"]).item()) != DATASET_VERSION:
        raise ValueError("dataset_version is invalid")
    dataset_seed = np.asarray(data["dataset_seed"])
    if dataset_seed.dtype != np.int64 or dataset_seed.shape != ():
        raise ValueError("dataset_seed must be scalar int64")
    if str(np.asarray(data["split"]).item()) != split:
        raise ValueError("source NPZ split does not match its manifest split")
    validate_graph_sample(data)
    validate_continuous_dynamics_sample(data, np.asarray(data["adjacency"]))
    for value in data.values():
        if np.asarray(value).dtype == object:
            raise ValueError("object arrays are not allowed")


def generate_dataset(
    source_dir: Path,
    output_dir: Path,
    dataset_seed: int,
) -> None:
    source_dir = Path(source_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"output root already exists: {output_dir}")
    if not isinstance(dataset_seed, int) or dataset_seed < 0:
        raise ValueError("dataset_seed must be a non-negative integer")
    manifest_path = source_dir / "manifests" / "iid_all_families.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        source_manifest = json.load(handle)

    rng = np.random.default_rng(dataset_seed)
    used_seeds: set[int] = set()
    manifest = {split: [] for split in source_manifest}
    actual_num_nodes = {split: [] for split in source_manifest}
    total_graphs = sum(len(paths) for paths in source_manifest.values())
    progress = tqdm(
        total=total_graphs,
        desc="Generate small continuous dynamics",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    try:
        for split, relative_paths in source_manifest.items():
            for relative_posix in relative_paths:
                source_path = source_dir / Path(relative_posix)
                with np.load(source_path, allow_pickle=False) as source:
                    graph_data = {
                        field: np.asarray(source[field]).copy()
                        for field in GRAPH_METADATA_FIELDS
                    }
                    source_split = np.asarray(source["split"]).copy()
                adjacency = np.asarray(graph_data["adjacency"])
                dynamics_data = generate_continuous_dynamics_data(
                    adjacency,
                    **_continuous_seeds(rng, used_seeds),
                )
                data = {
                    "dataset_version": DATASET_VERSION,
                    "dataset_seed": np.int64(dataset_seed),
                    "split": source_split,
                    **graph_data,
                    **dynamics_data,
                }
                _validate_sample(data, split)
                output_path = output_dir / Path(relative_posix)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(output_path, **data)
                manifest[split].append(relative_posix)
                actual_num_nodes[split].append(int(graph_data["num_nodes"]))
                progress.update(1)
                progress.set_postfix(split=split)
    finally:
        progress.close()

    if manifest != source_manifest:
        raise ValueError("continuous manifest does not match small_discrete")
    graph_counts = {split: len(paths) for split, paths in manifest.items()}
    summary = {
        "dataset_version": DATASET_VERSION,
        "dataset_seed": dataset_seed,
        "source_graph_dataset": SOURCE_GRAPH_DATASET,
        "dynamics": list(DYNAMICS),
        "graph_count": graph_counts,
        "sample_count_by_dynamics_expansion": {
            split: count * len(DYNAMICS)
            for split, count in graph_counts.items()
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
    parser = argparse.ArgumentParser(description="Generate small_continuous_v1")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DATASET_SEED)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    generate_dataset(args.source_dir, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
