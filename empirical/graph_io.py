"""Read unweighted empirical edge lists and preserve canonical LCC node IDs."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from scipy.io import mmread

from data_generation.graph_generation import final_graph_statistics
from data_generation.generate_large_continuous import GRAPH_METADATA_FIELDS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NETWORKS = (
    "moreno", "Celegans", "email", "Erdos972", "soc-hamsterster",
    "jazz", "NS_GC", "road-minnesota", "USAir97", "yeast",
)
# Temporarily skip Erdos972 during precompute/Eval because of GPU memory cost.
# Comment out the entry below to restore all ten networks; keep NETWORKS unchanged
# so generation seed schedules remain stable.
SKIPPED_INFERENCE_NETWORKS = (
    "Erdos972",
)
FORMATS = {".csv", ".txt", ".tsv", ".edges", ".edgelist", ".mtx"}
DEFAULT_GRAPH_DIR = PROJECT_ROOT / "empirical" / "data" / "graphs"
DEFAULT_RAW_DIR = DEFAULT_GRAPH_DIR
EMPIRICAL_GRAPH_FIELDS = (
    "network_name", "raw_path", "source_node_ids", "original_node_ids",
    "source_num_edges", "connected_component_count", "clustering_coefficient",
)


def _maybe_cast_node_token(token: str) -> Any:
    """NMIXXRank conversion: integral numeric tokens become Python integers."""
    token = token.strip()
    try:
        value = float(token)
    except ValueError:
        return token
    return int(value) if value.is_integer() else token


def node_sort_key(node: Any) -> tuple[int, Any]:
    if isinstance(node, (int, np.integer)):
        return (0, int(node))
    if isinstance(node, float) and node.is_integer():
        return (0, int(node))
    return (1, str(node))


def canonical_node_index(graph: nx.Graph) -> dict[Any, int]:
    return {node: index for index, node in enumerate(sorted(graph, key=node_sort_key))}


def find_edge_list(raw_dir: Path, network: str) -> Path:
    if network not in NETWORKS:
        raise ValueError(f"unknown empirical network: {network}")
    paths = sorted(
        path for path in Path(raw_dir).rglob("*")
        if path.is_file() and path.suffix.lower() in FORMATS
        and not path.stem.lower().endswith(("_node_mapping", "_statistics", "_node_index"))
        and (path.stem.casefold() == network.casefold()
             or path.parent.name.casefold() == network.casefold())
    )
    exact = [path for path in paths if path.stem.casefold() == network.casefold()]
    candidates = exact or paths
    if len(candidates) != 1:
        raise ValueError(
            f"{network}: expected one edge list under {raw_dir}; found {candidates}"
        )
    return candidates[0]


def load_graph(path: Path) -> nx.Graph:
    """Use NMIXXRank's text conversion, header detection and MTX edge rules."""
    graph = nx.Graph()
    if Path(path).suffix.lower() == ".mtx":
        matrix = mmread(path)
        if hasattr(matrix, "tocoo"):
            matrix = matrix.tocoo()
            for row, col, value in zip(matrix.row, matrix.col, matrix.data):
                if row != col and value != 0:
                    graph.add_edge(int(row), int(col))
        else:
            matrix = np.asarray(matrix)
            if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
                raise ValueError(f"{path}: MTX must be a square adjacency matrix")
            for row, col in zip(*np.nonzero(matrix)):
                if row != col:
                    graph.add_edge(int(row), int(col))
    else:
        def lines():
            with Path(path).open("r", encoding="utf-8-sig", errors="ignore") as handle:
                for raw_line in handle:
                    line = raw_line.strip()
                    if line and not line.startswith(("#", "%")):
                        yield line

        sample = []
        for line in lines():
            sample.append(line)
            if len(sample) == 8:
                break
        if not sample:
            raise ValueError(f"{path}: no non-empty edge rows")
        suffix = Path(path).suffix.lower()
        if suffix == ".csv":
            delimiter = ","
        elif suffix == ".tsv":
            delimiter = "\t"
        else:
            tabs = sum("\t" in line for line in sample)
            commas = sum("," in line for line in sample)
            delimiter = "\t" if tabs and tabs >= commas else "," if commas else None

        def split_row(line):
            tokens = line.split(delimiter) if delimiter else line.split()
            return [token.strip() for token in tokens if token.strip()]

        rows = [split_row(line) for line in sample]
        header_tokens = {"source", "target", "from", "to", "node1", "node2",
                         "node_1", "node_2", "src", "dst", "weight"}
        header = any(token.lower() in header_tokens for token in rows[0][:3])
        if len(rows) > 1 and len(rows[0]) >= 2 and len(rows[1]) >= 2:
            def numeric_pair(row):
                try:
                    float(row[0]), float(row[1])
                    return True
                except ValueError:
                    return False
            header = header or (not numeric_pair(rows[0]) and numeric_pair(rows[1]))
        first_data_seen = False
        for line in lines():
            row = split_row(line)
            if len(row) < 2:
                continue
            if not first_data_seen and header:
                first_data_seen = True
                continue
            first_data_seen = True
            source, target = map(_maybe_cast_node_token, row[:2])
            if source != target:
                graph.add_edge(source, target)
    if not graph.number_of_nodes():
        raise ValueError(f"{path}: edge list contains no observed nodes")
    return graph


def validate_empirical_graph(data: dict[str, Any]) -> None:
    adjacency = np.asarray(data["adjacency"])
    # This statistics helper validates uint8, binary, symmetry, diagonal and LCC.
    statistics = final_graph_statistics(adjacency)
    n = adjacency.shape[0]
    source_n = int(data["source_num_nodes"])
    if int(data["num_nodes"]) != n or source_n < n:
        raise ValueError("source_num_nodes must be >= num_nodes == adjacency size")
    if str(np.asarray(data["graph_family"]).item()) != "empirical":
        raise ValueError("graph_family must be empirical")
    for field, expected in statistics.items():
        dtype = np.int64 if isinstance(expected, int) else np.float64
        value = np.asarray(data[field])
        if value.shape != () or value.dtype != dtype or not np.isclose(value, expected):
            raise ValueError(f"invalid empirical graph statistic: {field}")
    source_ids = np.asarray(data["source_node_ids"])
    original_ids = np.asarray(data["original_node_ids"])
    source_indices = np.asarray(data["lcc_source_nodes"])
    if (source_ids.shape != (source_n,) or original_ids.shape != (n,)
            or source_ids.dtype.kind != "U" or original_ids.dtype.kind != "U"
            or np.unique(source_ids).size != source_n):
        raise ValueError("invalid original node IDs")
    if (source_indices.dtype != np.int64 or source_indices.shape != (n,)
            or np.unique(source_indices).size != n
            or np.any(source_indices < 0) or np.any(source_indices >= source_n)):
        raise ValueError("invalid LCC source indices")
    if not np.array_equal(source_ids[source_indices], original_ids):
        raise ValueError("LCC mapping does not match original node IDs")
    permutation = np.asarray(data["node_permutation"])
    if (permutation.dtype != np.int64 or permutation.shape != (n,)
            or not np.array_equal(permutation, np.arange(n, dtype=np.int64))):
        raise ValueError("empirical node order must remain canonical")
    for field in ("source_num_nodes", "num_nodes", "target_mean_degree", "graph_seed",
                  "permutation_seed", "source_num_edges", "connected_component_count"):
        if np.asarray(data[field]).dtype != np.int64 or np.asarray(data[field]).shape != ():
            raise ValueError(f"{field} must be scalar int64")


def preprocess_graph(path: Path, network: str) -> dict[str, Any]:
    graph = load_graph(path)
    source_index = canonical_node_index(graph)
    components = list(nx.connected_components(graph))
    # Match NMIXXRank: equal-size components retain graph insertion order.
    lcc_nodes = max(components, key=len)
    original_ids = sorted(lcc_nodes, key=node_sort_key)
    lcc = graph.subgraph(original_ids)
    adjacency = nx.to_numpy_array(lcc, nodelist=original_ids, dtype=np.uint8, weight=None)
    statistics = final_graph_statistics(adjacency)
    data = {
        "adjacency": adjacency,
        "network_name": network,
        "raw_path": str(Path(path).resolve()),
        "source_num_nodes": np.int64(graph.number_of_nodes()),
        "num_nodes": np.int64(len(original_ids)),
        "graph_family": "empirical",
        # Non-applicable synthetic generation fields. No random permutation.
        "target_mean_degree": np.int64(-1),
        "graph_seed": np.int64(-1),
        "permutation_seed": np.int64(-1),
        "node_permutation": np.arange(len(original_ids), dtype=np.int64),
        "lcc_source_nodes": np.asarray([source_index[node] for node in original_ids], dtype=np.int64),
        "source_node_ids": np.asarray(list(source_index), dtype=np.str_),
        "original_node_ids": np.asarray(original_ids, dtype=np.str_),
        **{key: np.int64(value) if isinstance(value, int) else np.float64(value)
           for key, value in statistics.items()},
        "source_num_edges": np.int64(graph.number_of_edges()),
        "connected_component_count": np.int64(len(components)),
        "clustering_coefficient": np.float64(nx.average_clustering(lcc)),
        "ba_attachment_edges": np.int64(-1),
        "ws_rewiring_probability": np.float64(np.nan),
        "wl_hash": "not_applicable",
        "graph_generation_attempt": np.int64(-1),
    }
    validate_empirical_graph(data)
    return data


def graph_summary(data: dict[str, Any]) -> dict[str, Any]:
    fields = ("network_name", "raw_path", "source_num_nodes", "num_nodes",
              "source_num_edges", "actual_num_edges", "actual_mean_degree",
              "maximum_degree", "edge_density", "degree_variance",
              "clustering_coefficient", "connected_component_count")
    return {field: np.asarray(data[field]).item() for field in fields}


def write_json(path: Path, value: Any, *, replace: bool = False) -> None:
    if path.exists() and not replace:
        raise FileExistsError(f"JSON already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def save_npz(path: Path, data: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"NPZ already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                     suffix=".tmp", delete=False) as handle:
        np.savez_compressed(handle, **data)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def read_npz(path: Path) -> dict[str, np.ndarray]:
    """Read every member, including ZIP CRC checks, before reusing a sample."""
    try:
        with np.load(path, allow_pickle=False) as source:
            return {field: source[field].copy() for field in source.files}
    except Exception as error:
        raise ValueError(f"cannot read complete NPZ {path}: {error}") from error


def read_json(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read JSON {path}: {error}") from error


def check_same_graph(data: dict, expected: dict) -> None:
    for field in (*GRAPH_METADATA_FIELDS, *EMPIRICAL_GRAPH_FIELDS):
        if field == "raw_path":
            continue  # Relocating an unchanged raw file does not change topology.
        actual, reference = np.asarray(data[field]), np.asarray(expected[field])
        equal = np.array_equal(actual, reference, equal_nan=True) if actual.dtype.kind == "f" else np.array_equal(actual, reference)
        if actual.dtype != reference.dtype or not equal:
            raise ValueError(f"{expected['network_name']}: existing graph differs in {field}")


def validate_sample_identity(data: dict, name: str, version: str,
                             dataset_seed: int, seeds: dict[str, int]) -> None:
    validate_empirical_graph(data)
    for field, expected in {"network_name": name, "dataset_version": version,
                            "split": "test_empirical"}.items():
        value = np.asarray(data[field])
        if value.shape != () or value.dtype.kind != "U" or value.item() != expected:
            raise ValueError(f"{name}: incompatible {field}")
    for field, expected in {"dataset_seed": dataset_seed, "pair_id": -1,
                            "replicate_id": 0, **seeds}.items():
        value = np.asarray(data[field])
        if value.shape != () or value.dtype != np.int64 or value.item() != expected:
            raise ValueError(f"{name}: incompatible {field}, expected {expected}")
    for field in (*GRAPH_METADATA_FIELDS, *EMPIRICAL_GRAPH_FIELDS):
        if field not in data:
            raise ValueError(f"{name}: missing graph field {field}")
    if any(np.asarray(value).dtype == object for value in data.values()):
        raise ValueError(f"{name}: object arrays are not allowed")


def load_generation_index(output_dir: Path, version: str, dataset_seed: int,
                          resume: bool) -> tuple[dict[str, Path], dict]:
    """Discover formal samples, including ones written just before interruption."""
    existing = {}
    sample_dir = output_dir / "test_empirical" / "empirical"
    for path in sample_dir.glob("*.npz"):
        if path.stem not in NETWORKS:
            raise ValueError(f"unrecognized empirical sample: {path}")
        existing[path.stem] = path
    manifest_path = output_dir / "manifests" / "iid_all_families.json"
    summary_path = output_dir / "dataset_summary.json"
    if not resume and (existing or manifest_path.exists() or summary_path.exists()):
        raise FileExistsError(f"dataset exists in {output_dir}; use --resume to validate and continue")
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if not isinstance(manifest, dict) or set(manifest) != {"test_empirical"}:
            raise ValueError(f"invalid empirical manifest: {manifest_path}")
        paths = manifest["test_empirical"]
        if (not isinstance(paths, list) or any(not isinstance(path, str) for path in paths)
                or len(paths) != len(set(paths))):
            raise ValueError(f"invalid empirical manifest paths: {manifest_path}")
        valid_paths = {f"test_empirical/empirical/{name}.npz" for name in existing}
        if not set(paths) <= valid_paths:
            raise ValueError(f"manifest references missing or noncanonical samples: {manifest_path}")
    summary = {}
    if summary_path.exists():
        summary = read_json(summary_path)
        if (not isinstance(summary, dict) or summary.get("dataset_version") != version
                or type(summary.get("dataset_seed")) is not int
                or summary.get("dataset_seed") != dataset_seed
                or not isinstance(summary.get("networks"), dict)
                or not set(summary["networks"]) <= set(existing)
                or summary.get("graph_count") != len(summary["networks"])):
            raise ValueError(f"incompatible dataset summary: {summary_path}")
    return existing, summary


def save_generation_index(output_dir: Path, version: str, dataset_seed: int,
                          statistics: dict, **extra: Any) -> None:
    names = [name for name in NETWORKS if name in statistics]
    write_json(output_dir / "manifests" / "iid_all_families.json", {
        "test_empirical": [f"test_empirical/empirical/{name}.npz" for name in names],
    }, replace=True)
    write_json(output_dir / "dataset_summary.json", {
        "dataset_version": version, "dataset_seed": dataset_seed,
        "graph_count": len(names), "sample_count_by_dynamics_expansion": len(names) * 4,
        "num_steps": 10, "support_rollouts": 100, "query_rollouts": 100,
        "support_observations": 1000, "query_observations": 1000,
        "support_query_disjoint": True,
        "networks": {name: statistics[name] for name in names}, **extra,
    }, replace=True)


def save_graph(graph_dir: Path, data: dict[str, Any], *, resume: bool = False) -> None:
    network = str(data["network_name"])
    path = graph_dir / f"{network}.npz"
    mapping_path = graph_dir / f"{network}_node_mapping.json"
    statistics_path = graph_dir / f"{network}_statistics.json"
    if not resume and any(item.exists() for item in (path, mapping_path, statistics_path)):
        raise FileExistsError(f"{network}: graph artifacts already exist in {graph_dir}")
    mapping = {
        "network_name": network,
        "source_node_ids": data["source_node_ids"].tolist(),
        "index_to_original_id": data["original_node_ids"].tolist(),
        "original_id_to_index": {node: index for index, node in enumerate(data["original_node_ids"].tolist())},
        "lcc_source_nodes": data["lcc_source_nodes"].tolist(),
    }
    if path.exists():
        existing = read_npz(path)
        validate_empirical_graph(existing)
        check_same_graph(existing, data)
    for sidecar, expected in ((mapping_path, mapping), (statistics_path, graph_summary(data))):
        if sidecar.exists():
            actual = read_json(sidecar)
            if not isinstance(actual, dict):
                raise ValueError(f"{network}: graph metadata must be an object: {sidecar}")
            if sidecar == statistics_path:
                actual.pop("raw_path", None)
                expected = {key: value for key, value in expected.items() if key != "raw_path"}
            if actual != expected:
                raise ValueError(f"{network}: incompatible graph metadata: {sidecar}")
    # A crash between graph/sidecar writes is repaired only after validation.
    if not path.exists():
        save_npz(path, data)
    if not mapping_path.exists():
        write_json(mapping_path, mapping)
    if not statistics_path.exists():
        write_json(statistics_path, graph_summary(data))


def attach_network_metadata(dataset: Any, network: str | None = None,
                            skip_networks: tuple[str, ...] = ()) -> None:
    """Enrich existing loader records without altering trajectory loading."""
    extras = {}
    for record in dataset.samples:
        relative = str(record["relative_path"])
        if relative not in extras:
            with np.load(dataset.data_root / relative, allow_pickle=False) as data:
                extras[relative] = graph_summary(data)
        record.update(extras[relative])
    if network is not None:
        dataset.samples = [record for record in dataset.samples if record["network_name"] == network]
    if skip_networks:
        dataset.samples = [record for record in dataset.samples if record["network_name"] not in skip_networks]
    if not dataset.samples:
        raise ValueError(f"no empirical samples for network={network!r}; skipped networks={skip_networks}")
    for index, record in enumerate(dataset.samples):
        record["sample_index"] = index
    dataset.graph_count = len({record["relative_path"] for record in dataset.samples})
