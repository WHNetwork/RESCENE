"""Generate the fixed source-100 blind-test split for the current experiment."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.v2_dataset_generator import (  # noqa: E402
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
    _permute_adjacency,
)
from data_generation.v3_dataset_generator import _sanity_check  # noqa: E402


SOURCE_NUM_NODES = 100
TEST_GRAPH_COUNT = 20
GRAPH_FAMILIES = ("er", "ws", "ba")
SPLIT = "test_n100"
SEED = 20260827

DATASET_VERSION = "v3_large_source_patch_kernel"
DATA_ROOT = Path(__file__).resolve().parent / "data/v3_large_source"
TEST_DIR = DATA_ROOT / SPLIT
MANIFEST_PATH = DATA_ROOT / "manifests/iid_all_families.json"


def _source_graph(
    family: str,
    target_mean_degree: int,
    graph_seed: int,
) -> tuple[np.ndarray, int, float]:
    if family == "er":
        return _generate_er_graph(SOURCE_NUM_NODES, target_mean_degree, graph_seed), -1, np.nan
    if family == "ws":
        return (
            _generate_ws_graph(SOURCE_NUM_NODES, target_mean_degree, graph_seed),
            -1,
            WS_REWIRING_PROBABILITY,
        )
    adjacency, attachment_edges = _generate_ba_graph(
        SOURCE_NUM_NODES,
        target_mean_degree,
        graph_seed,
    )
    return adjacency, attachment_edges, np.nan


def _new_graph(
    family: str,
    target_mean_degree: int,
    rng: np.random.Generator,
    seen: dict[tuple, list[nx.Graph]],
) -> dict:
    for _ in range(MAX_GRAPH_GENERATION_ATTEMPTS):
        graph_seed = int(rng.integers(0, MAX_SEED))
        permutation_seed = int(rng.integers(0, MAX_SEED))
        source_adjacency, ba_attachment_edges, ws_probability = _source_graph(
            family,
            target_mean_degree,
            graph_seed,
        )
        adjacency, lcc_source_nodes = _extract_largest_connected_component(source_adjacency)
        if adjacency.shape[0] < 20:
            continue

        graph = nx.from_numpy_array(adjacency)
        fingerprint = _graph_fingerprint(graph)
        bucket = seen.setdefault(fingerprint, [])
        if any(nx.is_isomorphic(graph, previous) for previous in bucket):
            continue
        bucket.append(graph)

        adjacency, node_permutation = _permute_adjacency(adjacency, permutation_seed)
        statistics = _final_graph_statistics(adjacency)
        return {
            "adjacency": adjacency,
            "source_num_nodes": np.int64(SOURCE_NUM_NODES),
            "num_nodes": np.int64(adjacency.shape[0]),
            "graph_family": family,
            "target_mean_degree": np.int64(target_mean_degree),
            "actual_num_edges": np.int64(statistics["actual_num_edges"]),
            "actual_mean_degree": np.float64(statistics["actual_mean_degree"]),
            "graph_seed": np.int64(graph_seed),
            "permutation_seed": np.int64(permutation_seed),
            "node_permutation": node_permutation,
            "lcc_source_nodes": lcc_source_nodes,
            "ba_attachment_edges": np.int64(ba_attachment_edges),
            "ws_rewiring_probability": np.float64(ws_probability),
            "wl_hash": str(fingerprint[-1]),
        }

    raise RuntimeError(
        f"Could not generate a unique {family} source-100 graph with "
        f"target_mean_degree={target_mean_degree}"
    )


def main() -> None:
    with MANIFEST_PATH.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get(SPLIT):
        raise RuntimeError("manifest already contains a non-empty test_n100 split")
    if TEST_DIR.exists() and any(TEST_DIR.rglob("*.npz")):
        raise RuntimeError("test_n100 already contains NPZ files; refusing to overwrite them")

    test_iid_paths = manifest["test_iid"]
    if len(test_iid_paths) != TEST_GRAPH_COUNT:
        raise RuntimeError("manifest test_iid must contain exactly 20 graph files")
    cells = []
    for relative_path in test_iid_paths:
        with np.load(DATA_ROOT / relative_path, allow_pickle=False) as source:
            cells.append(
                (
                    str(source["graph_family"].item()),
                    int(source["target_mean_degree"].item()),
                )
            )

    rng = np.random.default_rng(SEED)
    seen: dict[tuple, list[nx.Graph]] = {}
    relative_paths: list[str] = []
    family_counts: Counter[str] = Counter()

    for graph_index in range(TEST_GRAPH_COUNT):
        family, target_mean_degree = cells[graph_index]
        graph_data = _new_graph(family, target_mean_degree, rng, seen)
        dynamics_seed = int(rng.integers(0, MAX_SEED))
        data = {
            "dataset_version": DATASET_VERSION,
            "split": SPLIT,
            "num_steps": np.int64(NUM_STEPS),
            **graph_data,
            **_generate_dynamics_data(graph_data["adjacency"], dynamics_seed),
        }
        _sanity_check(data)

        filename = (
            f"{family}_srcn{SOURCE_NUM_NODES}_k{target_mean_degree}_"
            f"g{graph_index:05d}.npz"
        )
        relative_path = Path(SPLIT) / family / filename
        path = DATA_ROOT / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **data)
        relative_paths.append(relative_path.as_posix())
        family_counts[family] += 1

    manifest[SPLIT] = relative_paths
    with MANIFEST_PATH.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    print("test_n100 generation completed")
    print(f"graphs = {TEST_GRAPH_COUNT}")
    print(f"source_num_nodes = {SOURCE_NUM_NODES}")
    for family in GRAPH_FAMILIES:
        print(f"{family.upper()} = {family_counts[family]}")


if __name__ == "__main__":
    main()
