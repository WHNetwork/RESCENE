"""Graph generation shared by the new small and large discrete datasets."""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np


GRAPH_FAMILIES = ("er", "ws", "ba")
WS_REWIRING_PROBABILITY = 0.1
MAX_GRAPH_GENERATION_ATTEMPTS = 10_000
MAX_SEED = np.iinfo(np.int32).max


def _validate_degree_protocol(
    num_nodes: int,
    target_mean_degree: int,
) -> None:
    if not isinstance(num_nodes, int) or num_nodes < 2:
        raise ValueError("num_nodes must be an integer of at least 2")
    if (
        not isinstance(target_mean_degree, int)
        or target_mean_degree <= 0
        or target_mean_degree % 2 != 0
        or target_mean_degree >= num_nodes
    ):
        raise ValueError(
            "target_mean_degree must be a positive even integer smaller than N"
        )


def choose_ba_attachment_edges(
    num_nodes: int,
    target_mean_degree: int,
) -> int:
    """Choose the standard BA m whose nominal mean degree is closest."""
    _validate_degree_protocol(num_nodes, target_mean_degree)
    candidates = tuple(range(1, num_nodes // 2 + 1))
    attainable = {
        m: 2.0 * m * (num_nodes - m) / num_nodes
        for m in candidates
    }
    maximum_attainable = max(attainable.values())
    if target_mean_degree > maximum_attainable:
        raise ValueError(
            f"target mean degree {target_mean_degree} exceeds the standard BA "
            f"maximum {maximum_attainable:.6f} for N={num_nodes}"
        )
    return min(
        candidates,
        key=lambda m: (
            abs(attainable[m] - target_mean_degree),
            m,
        ),
    )


def generate_source_adjacency(
    graph_family: str,
    source_num_nodes: int,
    target_mean_degree: int,
    graph_seed: int,
) -> tuple[np.ndarray, int, float]:
    """Generate one unconditioned ER, WS, or standard BA source graph."""
    if graph_family not in GRAPH_FAMILIES:
        raise ValueError(f"unsupported graph_family={graph_family!r}")
    _validate_degree_protocol(source_num_nodes, target_mean_degree)
    if not isinstance(graph_seed, int) or graph_seed < 0:
        raise ValueError("graph_seed must be a non-negative integer")

    if graph_family == "er":
        num_edges = source_num_nodes * target_mean_degree // 2
        graph = nx.gnm_random_graph(
            source_num_nodes,
            num_edges,
            seed=graph_seed,
            directed=False,
        )
        ba_attachment_edges = -1
        ws_rewiring_probability = np.nan
    elif graph_family == "ws":
        graph = nx.watts_strogatz_graph(
            source_num_nodes,
            target_mean_degree,
            WS_REWIRING_PROBABILITY,
            seed=graph_seed,
        )
        ba_attachment_edges = -1
        ws_rewiring_probability = WS_REWIRING_PROBABILITY
    else:
        ba_attachment_edges = choose_ba_attachment_edges(
            source_num_nodes,
            target_mean_degree,
        )
        graph = nx.barabasi_albert_graph(
            source_num_nodes,
            ba_attachment_edges,
            seed=graph_seed,
        )
        ws_rewiring_probability = np.nan

    adjacency = nx.to_numpy_array(
        graph,
        nodelist=range(source_num_nodes),
        dtype=np.uint8,
    )
    return adjacency, ba_attachment_edges, ws_rewiring_probability


def extract_largest_connected_component(
    adjacency: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the deterministically selected LCC and its source-node indices."""
    _validate_binary_adjacency(adjacency, require_connected=False)
    graph = nx.from_numpy_array(adjacency)
    components = [
        np.asarray(sorted(component), dtype=np.int64)
        for component in nx.connected_components(graph)
    ]
    lcc_source_nodes = min(
        components,
        key=lambda component: (-component.size, int(component[0])),
    )
    lcc_graph = graph.subgraph(lcc_source_nodes.tolist()).copy()
    relabeling = {
        int(source_node): lcc_node
        for lcc_node, source_node in enumerate(lcc_source_nodes)
    }
    lcc_graph = nx.relabel_nodes(lcc_graph, relabeling, copy=True)
    lcc_adjacency = nx.to_numpy_array(
        lcc_graph,
        nodelist=range(lcc_source_nodes.size),
        dtype=np.uint8,
    )
    return lcc_adjacency, lcc_source_nodes


def permute_adjacency(
    adjacency: np.ndarray,
    permutation_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one seeded node permutation as P A P^T."""
    _validate_binary_adjacency(adjacency, require_connected=True)
    if not isinstance(permutation_seed, int) or permutation_seed < 0:
        raise ValueError("permutation_seed must be a non-negative integer")
    rng = np.random.default_rng(permutation_seed)
    node_permutation = rng.permutation(adjacency.shape[0]).astype(np.int64)
    permuted = adjacency[np.ix_(node_permutation, node_permutation)].astype(
        np.uint8,
        copy=False,
    )
    return permuted, node_permutation


def graph_fingerprint(graph: nx.Graph) -> tuple[Any, ...]:
    """Fingerprint before exact collision-only isomorphism comparison."""
    return (
        graph.number_of_nodes(),
        graph.number_of_edges(),
        tuple(sorted(degree for _, degree in graph.degree())),
        nx.weisfeiler_lehman_graph_hash(graph),
    )


def register_nonisomorphic_graph(
    adjacency: np.ndarray,
    fingerprint_registry: dict[tuple[Any, ...], list[nx.Graph]],
) -> tuple[bool, str]:
    """Register an LCC unless an exact isomorphic graph is already present."""
    _validate_binary_adjacency(adjacency, require_connected=True)
    graph = nx.from_numpy_array(adjacency)
    fingerprint = graph_fingerprint(graph)
    bucket = fingerprint_registry.setdefault(fingerprint, [])
    if any(nx.is_isomorphic(graph, existing) for existing in bucket):
        return False, str(fingerprint[-1])
    bucket.append(graph.copy())
    return True, str(fingerprint[-1])


def final_graph_statistics(adjacency: np.ndarray) -> dict[str, float | int]:
    """Compute statistics of the final permuted LCC adjacency."""
    _validate_binary_adjacency(adjacency, require_connected=True)
    graph = nx.from_numpy_array(adjacency)
    num_nodes = graph.number_of_nodes()
    num_edges = graph.number_of_edges()
    degrees = np.asarray(
        [degree for _, degree in graph.degree()],
        dtype=np.float64,
    )
    return {
        "actual_num_edges": num_edges,
        "actual_mean_degree": 2.0 * num_edges / num_nodes,
        "edge_density": 2.0 * num_edges / (num_nodes * (num_nodes - 1)),
        "degree_variance": float(np.var(degrees)),
        "maximum_degree": int(np.max(degrees)),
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


def generate_unique_graph(
    *,
    graph_family: str,
    source_num_nodes: int,
    target_mean_degree: int,
    rng: np.random.Generator,
    fingerprint_registry: dict[tuple[Any, ...], list[nx.Graph]],
    used_graph_seeds: set[int],
    used_permutation_seeds: set[int],
    minimum_num_nodes: int = 2,
) -> dict[str, Any]:
    """Generate, LCC-filter, exclude isomorphs, and permute one graph."""
    if minimum_num_nodes < 2 or minimum_num_nodes > source_num_nodes:
        raise ValueError("minimum_num_nodes must satisfy 2 <= minimum <= source N")
    for generation_attempt in range(1, MAX_GRAPH_GENERATION_ATTEMPTS + 1):
        graph_seed = _draw_unique_seed(rng, used_graph_seeds)
        source_adjacency, ba_attachment_edges, ws_probability = (
            generate_source_adjacency(
                graph_family,
                source_num_nodes,
                target_mean_degree,
                graph_seed,
            )
        )
        adjacency, lcc_source_nodes = extract_largest_connected_component(
            source_adjacency
        )
        if adjacency.shape[0] < minimum_num_nodes:
            continue
        is_new, wl_hash = register_nonisomorphic_graph(
            adjacency,
            fingerprint_registry,
        )
        if not is_new:
            continue
        permutation_seed = _draw_unique_seed(rng, used_permutation_seeds)
        adjacency, node_permutation = permute_adjacency(
            adjacency,
            permutation_seed,
        )
        statistics = final_graph_statistics(adjacency)
        return {
            "adjacency": adjacency,
            "source_num_nodes": np.int64(source_num_nodes),
            "num_nodes": np.int64(adjacency.shape[0]),
            "graph_family": graph_family,
            "target_mean_degree": np.int64(target_mean_degree),
            "graph_seed": np.int64(graph_seed),
            "permutation_seed": np.int64(permutation_seed),
            "node_permutation": node_permutation,
            "lcc_source_nodes": lcc_source_nodes,
            "actual_num_edges": np.int64(statistics["actual_num_edges"]),
            "actual_mean_degree": np.float64(statistics["actual_mean_degree"]),
            "edge_density": np.float64(statistics["edge_density"]),
            "degree_variance": np.float64(statistics["degree_variance"]),
            "maximum_degree": np.int64(statistics["maximum_degree"]),
            "ba_attachment_edges": np.int64(ba_attachment_edges),
            "ws_rewiring_probability": np.float64(ws_probability),
            "wl_hash": wl_hash,
            "graph_generation_attempt": np.int64(generation_attempt),
        }
    raise RuntimeError(
        f"could not generate a unique {graph_family} graph for "
        f"N={source_num_nodes}, k={target_mean_degree}"
    )


def _validate_binary_adjacency(
    adjacency: np.ndarray,
    *,
    require_connected: bool,
) -> None:
    if not isinstance(adjacency, np.ndarray) or adjacency.dtype != np.uint8:
        raise ValueError("adjacency must be a uint8 numpy array")
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square")
    if adjacency.shape[0] < 2:
        raise ValueError("adjacency must contain at least two nodes")
    if not np.all((adjacency == 0) | (adjacency == 1)):
        raise ValueError("adjacency must be binary")
    if not np.array_equal(adjacency, adjacency.T):
        raise ValueError("adjacency must be symmetric")
    if np.any(np.diag(adjacency) != 0):
        raise ValueError("adjacency diagonal must be zero")
    if require_connected:
        graph = nx.from_numpy_array(adjacency)
        if not nx.is_connected(graph):
            raise ValueError("final LCC adjacency must be connected")
        if any(True for _ in nx.isolates(graph)):
            raise ValueError("final LCC adjacency must not contain isolated nodes")


def validate_graph_sample(data: dict[str, Any]) -> None:
    """Validate graph fields before a new discrete NPZ is saved."""
    adjacency = np.asarray(data["adjacency"])
    _validate_binary_adjacency(adjacency, require_connected=True)
    source_num_nodes = int(np.asarray(data["source_num_nodes"]))
    num_nodes = int(np.asarray(data["num_nodes"]))
    if source_num_nodes < num_nodes or num_nodes != adjacency.shape[0]:
        raise ValueError("source_num_nodes and num_nodes do not match adjacency")

    node_permutation = np.asarray(data["node_permutation"])
    if node_permutation.dtype != np.int64 or node_permutation.ndim != 1:
        raise ValueError("node_permutation must be one-dimensional int64")
    if not np.array_equal(np.sort(node_permutation), np.arange(num_nodes)):
        raise ValueError("node_permutation must be a permutation of 0..N-1")
    lcc_source_nodes = np.asarray(data["lcc_source_nodes"])
    if lcc_source_nodes.dtype != np.int64 or lcc_source_nodes.shape != (num_nodes,):
        raise ValueError("lcc_source_nodes must be one-dimensional int64 of length N")
    if np.unique(lcc_source_nodes).size != num_nodes:
        raise ValueError("lcc_source_nodes must contain unique source nodes")
    if np.any(lcc_source_nodes < 0) or np.any(lcc_source_nodes >= source_num_nodes):
        raise ValueError("lcc_source_nodes contains an out-of-range source node")

    statistics = final_graph_statistics(adjacency)
    for field in ("actual_num_edges", "maximum_degree"):
        value = np.asarray(data[field])
        if value.dtype != np.int64 or value.shape != ():
            raise ValueError(f"{field} must be scalar int64")
        if int(value) != statistics[field]:
            raise ValueError(f"{field} does not match adjacency")
    for field in ("actual_mean_degree", "edge_density", "degree_variance"):
        value = np.asarray(data[field])
        if value.dtype != np.float64 or value.shape != ():
            raise ValueError(f"{field} must be scalar float64")
        if not np.isclose(float(value), statistics[field]):
            raise ValueError(f"{field} does not match adjacency")

    for field in ("graph_seed", "permutation_seed"):
        value = np.asarray(data[field])
        if value.dtype != np.int64 or value.shape != () or int(value) < 0:
            raise ValueError(f"{field} must be a non-negative scalar int64")
    graph_family = str(np.asarray(data["graph_family"]).item())
    if graph_family not in GRAPH_FAMILIES:
        raise ValueError("graph_family is invalid")
    target_mean_degree = int(np.asarray(data["target_mean_degree"]))
    _validate_degree_protocol(source_num_nodes, target_mean_degree)
    ba_attachment_edges = int(np.asarray(data["ba_attachment_edges"]))
    ws_probability = float(np.asarray(data["ws_rewiring_probability"]))
    if graph_family == "ba":
        if ba_attachment_edges != choose_ba_attachment_edges(
            source_num_nodes,
            target_mean_degree,
        ):
            raise ValueError("ba_attachment_edges does not match the BA protocol")
        if not np.isnan(ws_probability):
            raise ValueError("BA ws_rewiring_probability must be NaN")
    elif graph_family == "ws":
        if ba_attachment_edges != -1:
            raise ValueError("WS ba_attachment_edges must be -1")
        if not np.isclose(ws_probability, WS_REWIRING_PROBABILITY):
            raise ValueError("WS rewiring probability is invalid")
    elif ba_attachment_edges != -1 or not np.isnan(ws_probability):
        raise ValueError("ER family-specific fields are invalid")

    expected_wl_hash = graph_fingerprint(nx.from_numpy_array(adjacency))[-1]
    if str(np.asarray(data["wl_hash"]).item()) != expected_wl_hash:
        raise ValueError("wl_hash does not match adjacency")
