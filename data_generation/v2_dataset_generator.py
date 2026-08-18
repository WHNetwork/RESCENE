import argparse
import json
import math
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from tqdm import tqdm

from data_generation.ising import simulate_ising
from data_generation.sis import simulate_sis
from data_generation.threshold import simulate_threshold
from data_generation.voter import simulate_voter


DATA_GENERATION_ROOT = Path(__file__).resolve().parent
LEGACY_V2_ROOT = DATA_GENERATION_ROOT / "data" / "v2"
V2_ROOT = DATA_GENERATION_ROOT / "data" / "v2_expanded_5k"
OBS1000_EVAL_ROOT = DATA_GENERATION_ROOT / "data" / "v2_obs1000"
OBS1000_TRAIN_ROOT = DATA_GENERATION_ROOT / "data" / "v2_expanded_5k_obs1000"
GRAPH_BANK_DIR = V2_ROOT / "graph_bank" / "expanded_train"
MANIFEST_DIR = V2_ROOT / "manifests"
SUMMARY_PATH = V2_ROOT / "dataset_summary.json"
LEGACY_IID_MANIFEST_PATH = (
    LEGACY_V2_ROOT / "manifests" / "iid_all_families.json"
)

V2_BASE_SEED = 20260807
MAX_GRAPH_GENERATION_ATTEMPTS = 10000
MAX_SEED = np.iinfo(np.int32).max

GRAPH_FAMILIES = ("er", "ws", "ba")
WS_REWIRING_PROBABILITY = 0.1

TRAIN_NODE_SIZES = (10, 15, 20, 30, 50)
TRAIN_GRAPHS_PER_CELL = 75

NUM_STEPS = 10
MAX_SUPPORT_OBSERVATION_BUDGET = 1000
MAX_QUERY_OBSERVATION_BUDGET = 1000
if NUM_STEPS != 10:
    raise ValueError("NUM_STEPS must remain equal to 10")
if MAX_SUPPORT_OBSERVATION_BUDGET % NUM_STEPS != 0:
    raise ValueError("MAX_SUPPORT_OBSERVATION_BUDGET must be divisible by NUM_STEPS")
if MAX_QUERY_OBSERVATION_BUDGET % NUM_STEPS != 0:
    raise ValueError("MAX_QUERY_OBSERVATION_BUDGET must be divisible by NUM_STEPS")
MAX_SUPPORT_ROLLOUTS = MAX_SUPPORT_OBSERVATION_BUDGET // NUM_STEPS
MAX_QUERY_ROLLOUTS = MAX_QUERY_OBSERVATION_BUDGET // NUM_STEPS

NUM_THRESHOLD_CONDITIONS = 3
THRESHOLD_SUPPORT_ROLLOUTS_PER_CONDITION = math.ceil(
    MAX_SUPPORT_ROLLOUTS / NUM_THRESHOLD_CONDITIONS
)
THRESHOLD_QUERY_ROLLOUTS_PER_CONDITION = math.ceil(
    MAX_QUERY_ROLLOUTS / NUM_THRESHOLD_CONDITIONS
)
THRESHOLD_ROLLOUTS_PER_CONDITION = (
    THRESHOLD_SUPPORT_ROLLOUTS_PER_CONDITION
    + THRESHOLD_QUERY_ROLLOUTS_PER_CONDITION
)
THRESHOLD_MIN = 0.3
THRESHOLD_MAX = 0.7

VOTER_SUPPORT_ROLLOUTS = MAX_SUPPORT_ROLLOUTS
VOTER_QUERY_ROLLOUTS = MAX_QUERY_ROLLOUTS
VOTER_ROLLOUTS = VOTER_SUPPORT_ROLLOUTS + VOTER_QUERY_ROLLOUTS

SIS_RECOVERY_PROBABILITY = 0.5
SIS_NUM_CONDITIONS = 6
SIS_SUPPORT_ROLLOUTS_PER_CONDITION = math.ceil(
    MAX_SUPPORT_ROLLOUTS / SIS_NUM_CONDITIONS
)
SIS_QUERY_ROLLOUTS_PER_CONDITION = math.ceil(
    MAX_QUERY_ROLLOUTS / SIS_NUM_CONDITIONS
)
SIS_ROLLOUTS_PER_CONDITION = (
    SIS_SUPPORT_ROLLOUTS_PER_CONDITION
    + SIS_QUERY_ROLLOUTS_PER_CONDITION
)
SIS_NORMALIZED_RHOS = (0.8, 1.0, 1.3)
SIS_INDEPENDENT_BETAS = (0.05, 0.15, 0.30)

ISING_NUM_CONDITIONS = 6
ISING_SUPPORT_ROLLOUTS_PER_CONDITION = math.ceil(
    MAX_SUPPORT_ROLLOUTS / ISING_NUM_CONDITIONS
)
ISING_QUERY_ROLLOUTS_PER_CONDITION = math.ceil(
    MAX_QUERY_ROLLOUTS / ISING_NUM_CONDITIONS
)
ISING_ROLLOUTS_PER_CONDITION = (
    ISING_SUPPORT_ROLLOUTS_PER_CONDITION
    + ISING_QUERY_ROLLOUTS_PER_CONDITION
)
ISING_INTERACTION_SCALE_MIN = 0.5
ISING_INTERACTION_SCALE_MAX = 2.0
ISING_INDEPENDENT_COUPLING_MIN = 0.02
ISING_INDEPENDENT_COUPLING_MAX = 0.30
ISING_TEMPERATURE_MIN = 0.5
ISING_TEMPERATURE_MAX = 2.0
ISING_EXTERNAL_FIELD_MIN = -0.5
ISING_EXTERNAL_FIELD_MAX = 0.5

EXPECTED_TRAIN_CELL_COUNT = 69
EXPECTED_TRAIN_GRAPH_FILES = 5175


def _observation_metadata() -> dict[str, int]:
    return {
        "num_steps_per_rollout": NUM_STEPS,
        "max_support_observation_budget": MAX_SUPPORT_OBSERVATION_BUDGET,
        "max_query_observation_budget": MAX_QUERY_OBSERVATION_BUDGET,
        "voter_support_rollouts": VOTER_SUPPORT_ROLLOUTS,
        "voter_query_rollouts": VOTER_QUERY_ROLLOUTS,
        "threshold_support_rollouts_total": (
            NUM_THRESHOLD_CONDITIONS
            * THRESHOLD_SUPPORT_ROLLOUTS_PER_CONDITION
        ),
        "threshold_query_rollouts_total": (
            NUM_THRESHOLD_CONDITIONS
            * THRESHOLD_QUERY_ROLLOUTS_PER_CONDITION
        ),
        "sis_support_rollouts_total": (
            SIS_NUM_CONDITIONS * SIS_SUPPORT_ROLLOUTS_PER_CONDITION
        ),
        "sis_query_rollouts_total": (
            SIS_NUM_CONDITIONS * SIS_QUERY_ROLLOUTS_PER_CONDITION
        ),
        "ising_support_rollouts_total": (
            ISING_NUM_CONDITIONS * ISING_SUPPORT_ROLLOUTS_PER_CONDITION
        ),
        "ising_query_rollouts_total": (
            ISING_NUM_CONDITIONS * ISING_QUERY_ROLLOUTS_PER_CONDITION
        ),
    }


def _mean_degrees_for_size(num_nodes: int) -> tuple[int, ...]:
    """Return nominal source-graph generation degree settings for a size."""
    if num_nodes == 10:
        degrees = (2, 4, 6)
    elif num_nodes in (15, 20):
        degrees = (2, 4, 6, 8)
    elif num_nodes >= 30:
        degrees = (2, 4, 6, 8, 12, 16)
    else:
        raise ValueError(f"Unsupported num_nodes={num_nodes}")

    if any(k <= 0 or k % 2 != 0 or k >= num_nodes for k in degrees):
        raise ValueError(f"Invalid mean-degree protocol for num_nodes={num_nodes}: {degrees}")
    return degrees


def _target_num_edges(num_nodes: int, target_mean_degree: int) -> int:
    if num_nodes <= 0:
        raise ValueError(f"num_nodes must be positive, got {num_nodes}")
    if target_mean_degree <= 0 or target_mean_degree % 2 != 0:
        raise ValueError(
            f"target_mean_degree must be a positive even integer, got {target_mean_degree}"
        )
    if target_mean_degree >= num_nodes:
        raise ValueError(
            f"target_mean_degree must be smaller than num_nodes, got "
            f"num_nodes={num_nodes}, target_mean_degree={target_mean_degree}"
        )
    return num_nodes * target_mean_degree // 2


def _generate_er_graph(
    source_num_nodes: int,
    target_mean_degree: int,
    seed: int,
) -> np.ndarray:
    """Generate one standard fixed-edge G(n, m) sample without conditioning."""
    num_edges = _target_num_edges(source_num_nodes, target_mean_degree)
    graph = nx.gnm_random_graph(
        source_num_nodes,
        num_edges,
        seed=seed,
        directed=False,
    )
    return nx.to_numpy_array(
        graph,
        nodelist=range(source_num_nodes),
        dtype=np.uint8,
    )


def _generate_ws_graph(
    source_num_nodes: int,
    target_mean_degree: int,
    seed: int,
) -> np.ndarray:
    """Generate one standard Watts-Strogatz sample without conditioning."""
    graph = nx.watts_strogatz_graph(
        source_num_nodes,
        target_mean_degree,
        WS_REWIRING_PROBABILITY,
        seed=seed,
    )
    return nx.to_numpy_array(
        graph,
        nodelist=range(source_num_nodes),
        dtype=np.uint8,
    )


def _generate_ba_graph(
    source_num_nodes: int,
    target_mean_degree: int,
    seed: int,
) -> tuple[np.ndarray, int]:
    """Generate one standard Barabasi-Albert sample without edge adjustment."""
    attachment_edges = target_mean_degree // 2
    graph = nx.barabasi_albert_graph(
        source_num_nodes,
        attachment_edges,
        seed=seed,
    )
    adjacency = nx.to_numpy_array(
        graph,
        nodelist=range(source_num_nodes),
        dtype=np.uint8,
    )
    return adjacency, attachment_edges


def _extract_largest_connected_component(
    adjacency: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(adjacency, np.ndarray):
        raise TypeError(f"adjacency must be numpy.ndarray, got {type(adjacency)}")
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(f"adjacency must be square, got shape={adjacency.shape}")
    if adjacency.shape[0] == 0:
        raise ValueError("adjacency must contain at least one node")
    if not np.all(np.isin(adjacency, [0, 1])):
        raise ValueError("adjacency must be binary")
    if not np.array_equal(adjacency, adjacency.T):
        raise ValueError("adjacency must be symmetric")
    if np.any(np.diag(adjacency) != 0):
        raise ValueError("adjacency diagonal must be zero")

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


def _graph_fingerprint(graph: nx.Graph) -> tuple:
    degree_sequence = tuple(sorted(degree for _, degree in graph.degree()))
    wl_hash = nx.weisfeiler_lehman_graph_hash(graph)
    return (
        graph.number_of_nodes(),
        graph.number_of_edges(),
        degree_sequence,
        wl_hash,
    )


def _register_nonisomorphic_graph(
    graph: nx.Graph,
    fingerprint_buckets: dict,
) -> tuple[str, int]:
    fingerprint = _graph_fingerprint(graph)
    wl_hash = fingerprint[-1]
    bucket = fingerprint_buckets.setdefault(fingerprint, [])

    for existing_graph, _ in bucket:
        if nx.is_isomorphic(graph, existing_graph):
            return wl_hash, -1

    class_id = int(fingerprint_buckets.get("__next_class_id__", 0))
    fingerprint_buckets["__next_class_id__"] = class_id + 1
    bucket.append((graph.copy(), class_id))
    return wl_hash, class_id


def _permute_adjacency(
    adjacency: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(f"adjacency must be square, got shape={adjacency.shape}")
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(adjacency.shape[0]).astype(np.int64)
    permuted_adjacency = adjacency[np.ix_(permutation, permutation)].astype(
        np.uint8,
        copy=False,
    )
    return permuted_adjacency, permutation


def _sample_initial_state(num_nodes: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    num_active = int(rng.integers(1, num_nodes))
    active_nodes = rng.choice(num_nodes, size=num_active, replace=False)
    state = np.zeros(num_nodes, dtype=np.uint8)
    state[active_nodes] = 1
    return state


def _generate_dynamics_data(
    adjacency: np.ndarray,
    seed: int,
) -> dict:
    num_nodes = adjacency.shape[0]
    degrees = adjacency.sum(axis=1).astype(np.float64)
    mean_degree = float(np.mean(degrees))
    second_degree_moment = float(np.mean(degrees ** 2))
    master_rng = np.random.default_rng(seed)

    threshold_parameter_seed = int(master_rng.integers(0, MAX_SEED))
    threshold_rng = np.random.default_rng(threshold_parameter_seed)
    threshold_values = threshold_rng.uniform(
        THRESHOLD_MIN,
        THRESHOLD_MAX,
        size=NUM_THRESHOLD_CONDITIONS,
    ).astype(np.float64)
    threshold_states = np.empty(
        (
            NUM_THRESHOLD_CONDITIONS,
            THRESHOLD_ROLLOUTS_PER_CONDITION,
            NUM_STEPS + 1,
            num_nodes,
        ),
        dtype=np.uint8,
    )
    threshold_initial_state_seeds = np.empty(
        (NUM_THRESHOLD_CONDITIONS, THRESHOLD_ROLLOUTS_PER_CONDITION),
        dtype=np.int64,
    )
    for condition_index in range(NUM_THRESHOLD_CONDITIONS):
        for rollout_index in range(THRESHOLD_ROLLOUTS_PER_CONDITION):
            initial_seed = int(master_rng.integers(0, MAX_SEED))
            threshold_initial_state_seeds[condition_index, rollout_index] = initial_seed
            initial_state = _sample_initial_state(num_nodes, initial_seed)
            threshold_states[condition_index, rollout_index] = simulate_threshold(
                adjacency,
                initial_state,
                NUM_STEPS,
                float(threshold_values[condition_index]),
            )

    voter_states = np.empty(
        (VOTER_ROLLOUTS, NUM_STEPS + 1, num_nodes),
        dtype=np.uint8,
    )
    voter_initial_state_seeds = np.empty(VOTER_ROLLOUTS, dtype=np.int64)
    voter_dynamics_seeds = np.empty(VOTER_ROLLOUTS, dtype=np.int64)
    for rollout_index in range(VOTER_ROLLOUTS):
        initial_seed = int(master_rng.integers(0, MAX_SEED))
        dynamics_seed = int(master_rng.integers(0, MAX_SEED))
        voter_initial_state_seeds[rollout_index] = initial_seed
        voter_dynamics_seeds[rollout_index] = dynamics_seed
        initial_state = _sample_initial_state(num_nodes, initial_seed)
        voter_states[rollout_index] = simulate_voter(
            adjacency,
            initial_state,
            NUM_STEPS,
            dynamics_seed,
        )

    sis_parameter_seed = int(master_rng.integers(0, MAX_SEED))
    beta_c = SIS_RECOVERY_PROBABILITY * mean_degree / second_degree_moment
    sis_rhos = np.asarray(
        (*SIS_NORMALIZED_RHOS, np.nan, np.nan, np.nan),
        dtype=np.float64,
    )
    sis_infection_probabilities = np.asarray(
        (
            *(rho * beta_c for rho in SIS_NORMALIZED_RHOS),
            *SIS_INDEPENDENT_BETAS,
        ),
        dtype=np.float64,
    )
    if not np.all(
        (sis_infection_probabilities >= 0.0)
        & (sis_infection_probabilities <= 1.0)
    ):
        raise ValueError("SIS infection probabilities must be in [0, 1]")
    sis_parameter_protocol = np.asarray(
        ("normalized", "normalized", "normalized", "independent", "independent", "independent"),
        dtype="<U11",
    )
    sis_states = np.empty(
        (
            SIS_NUM_CONDITIONS,
            SIS_ROLLOUTS_PER_CONDITION,
            NUM_STEPS + 1,
            num_nodes,
        ),
        dtype=np.uint8,
    )
    sis_initial_state_seeds = np.empty(
        (SIS_NUM_CONDITIONS, SIS_ROLLOUTS_PER_CONDITION),
        dtype=np.int64,
    )
    sis_dynamics_seeds = np.empty(
        (SIS_NUM_CONDITIONS, SIS_ROLLOUTS_PER_CONDITION),
        dtype=np.int64,
    )
    for condition_index in range(SIS_NUM_CONDITIONS):
        for rollout_index in range(SIS_ROLLOUTS_PER_CONDITION):
            initial_seed = int(master_rng.integers(0, MAX_SEED))
            dynamics_seed = int(master_rng.integers(0, MAX_SEED))
            sis_initial_state_seeds[condition_index, rollout_index] = initial_seed
            sis_dynamics_seeds[condition_index, rollout_index] = dynamics_seed
            initial_state = _sample_initial_state(num_nodes, initial_seed)
            sis_states[condition_index, rollout_index] = simulate_sis(
                adjacency,
                initial_state,
                NUM_STEPS,
                float(sis_infection_probabilities[condition_index]),
                SIS_RECOVERY_PROBABILITY,
                dynamics_seed,
            )

    ising_parameter_seed = int(master_rng.integers(0, MAX_SEED))
    ising_rng = np.random.default_rng(ising_parameter_seed)
    ising_interaction_scales = np.full(
        ISING_NUM_CONDITIONS,
        np.nan,
        dtype=np.float64,
    )
    ising_interaction_scales[:3] = ising_rng.uniform(
        ISING_INTERACTION_SCALE_MIN,
        ISING_INTERACTION_SCALE_MAX,
        size=3,
    )
    ising_coupling_strengths = np.empty(ISING_NUM_CONDITIONS, dtype=np.float64)
    ising_coupling_strengths[:3] = ising_interaction_scales[:3] / mean_degree
    ising_coupling_strengths[3:] = ising_rng.uniform(
        ISING_INDEPENDENT_COUPLING_MIN,
        ISING_INDEPENDENT_COUPLING_MAX,
        size=3,
    )
    ising_temperatures = ising_rng.uniform(
        ISING_TEMPERATURE_MIN,
        ISING_TEMPERATURE_MAX,
        size=ISING_NUM_CONDITIONS,
    ).astype(np.float64)
    ising_external_fields = ising_rng.uniform(
        ISING_EXTERNAL_FIELD_MIN,
        ISING_EXTERNAL_FIELD_MAX,
        size=ISING_NUM_CONDITIONS,
    ).astype(np.float64)
    ising_parameter_protocol = np.asarray(
        ("normalized", "normalized", "normalized", "independent", "independent", "independent"),
        dtype="<U11",
    )
    ising_states = np.empty(
        (
            ISING_NUM_CONDITIONS,
            ISING_ROLLOUTS_PER_CONDITION,
            NUM_STEPS + 1,
            num_nodes,
        ),
        dtype=np.uint8,
    )
    ising_initial_state_seeds = np.empty(
        (ISING_NUM_CONDITIONS, ISING_ROLLOUTS_PER_CONDITION),
        dtype=np.int64,
    )
    ising_dynamics_seeds = np.empty(
        (ISING_NUM_CONDITIONS, ISING_ROLLOUTS_PER_CONDITION),
        dtype=np.int64,
    )
    for condition_index in range(ISING_NUM_CONDITIONS):
        for rollout_index in range(ISING_ROLLOUTS_PER_CONDITION):
            initial_seed = int(master_rng.integers(0, MAX_SEED))
            dynamics_seed = int(master_rng.integers(0, MAX_SEED))
            ising_initial_state_seeds[condition_index, rollout_index] = initial_seed
            ising_dynamics_seeds[condition_index, rollout_index] = dynamics_seed
            initial_state = _sample_initial_state(num_nodes, initial_seed)
            ising_states[condition_index, rollout_index] = simulate_ising(
                adjacency,
                initial_state,
                NUM_STEPS,
                float(ising_coupling_strengths[condition_index]),
                float(ising_temperatures[condition_index]),
                float(ising_external_fields[condition_index]),
                dynamics_seed,
            )

    return {
        "dynamics_master_seed": np.int64(seed),
        "threshold_parameter_seed": np.int64(threshold_parameter_seed),
        "threshold_values": threshold_values,
        "threshold_states": threshold_states,
        "threshold_initial_state_seeds": threshold_initial_state_seeds,
        "threshold_support_indices": np.arange(
            0,
            THRESHOLD_SUPPORT_ROLLOUTS_PER_CONDITION,
            dtype=np.int64,
        ),
        "threshold_query_indices": np.arange(
            THRESHOLD_SUPPORT_ROLLOUTS_PER_CONDITION,
            THRESHOLD_ROLLOUTS_PER_CONDITION,
            dtype=np.int64,
        ),
        "voter_states": voter_states,
        "voter_initial_state_seeds": voter_initial_state_seeds,
        "voter_dynamics_seeds": voter_dynamics_seeds,
        "voter_support_indices": np.arange(
            0,
            VOTER_SUPPORT_ROLLOUTS,
            dtype=np.int64,
        ),
        "voter_query_indices": np.arange(
            VOTER_SUPPORT_ROLLOUTS,
            VOTER_ROLLOUTS,
            dtype=np.int64,
        ),
        "sis_parameter_seed": np.int64(sis_parameter_seed),
        "sis_parameter_protocol": sis_parameter_protocol,
        "sis_rhos": sis_rhos,
        "sis_infection_probabilities": sis_infection_probabilities,
        "sis_recovery_probability": np.float64(SIS_RECOVERY_PROBABILITY),
        "sis_beta_c": np.float64(beta_c),
        "sis_states": sis_states,
        "sis_initial_state_seeds": sis_initial_state_seeds,
        "sis_dynamics_seeds": sis_dynamics_seeds,
        "sis_support_indices": np.arange(
            0,
            SIS_SUPPORT_ROLLOUTS_PER_CONDITION,
            dtype=np.int64,
        ),
        "sis_query_indices": np.arange(
            SIS_SUPPORT_ROLLOUTS_PER_CONDITION,
            SIS_ROLLOUTS_PER_CONDITION,
            dtype=np.int64,
        ),
        "ising_parameter_seed": np.int64(ising_parameter_seed),
        "ising_parameter_protocol": ising_parameter_protocol,
        "ising_interaction_scales": ising_interaction_scales,
        "ising_coupling_strengths": ising_coupling_strengths,
        "ising_temperatures": ising_temperatures,
        "ising_external_fields": ising_external_fields,
        "ising_states": ising_states,
        "ising_initial_state_seeds": ising_initial_state_seeds,
        "ising_dynamics_seeds": ising_dynamics_seeds,
        "ising_support_indices": np.arange(
            0,
            ISING_SUPPORT_ROLLOUTS_PER_CONDITION,
            dtype=np.int64,
        ),
        "ising_query_indices": np.arange(
            ISING_SUPPORT_ROLLOUTS_PER_CONDITION,
            ISING_ROLLOUTS_PER_CONDITION,
            dtype=np.int64,
        ),
    }


def _final_graph_statistics(adjacency: np.ndarray) -> dict:
    graph = nx.from_numpy_array(adjacency)
    num_nodes = graph.number_of_nodes()
    actual_num_edges = graph.number_of_edges()
    degrees = np.asarray(
        [degree for _, degree in graph.degree()],
        dtype=np.float64,
    )
    return {
        "actual_num_edges": actual_num_edges,
        "actual_mean_degree": 2.0 * actual_num_edges / num_nodes,
        "edge_density": (
            2.0 * actual_num_edges / (num_nodes * (num_nodes - 1))
        ),
        "degree_variance": float(np.var(degrees)),
        "maximum_degree": int(np.max(degrees)),
    }


def _validate_reference_graph_data(data) -> None:
    if "adjacency" not in data or "num_nodes" not in data:
        raise KeyError("reference graph must contain adjacency and num_nodes")

    num_nodes_value = np.asarray(data["num_nodes"])
    if num_nodes_value.dtype != np.int64 or num_nodes_value.ndim != 0:
        raise ValueError("num_nodes must be a scalar int64")
    num_nodes = int(num_nodes_value)
    if num_nodes < 2:
        raise ValueError("num_nodes must be at least 2")

    adjacency = np.asarray(data["adjacency"])
    if adjacency.dtype != np.uint8:
        raise ValueError("adjacency must have dtype uint8")
    if adjacency.shape != (num_nodes, num_nodes):
        raise ValueError("adjacency shape is inconsistent with num_nodes")
    if not np.all((adjacency == 0) | (adjacency == 1)):
        raise ValueError("adjacency must be binary")
    if not np.array_equal(adjacency, adjacency.T):
        raise ValueError("adjacency must be symmetric")
    if np.any(np.diag(adjacency) != 0):
        raise ValueError("adjacency diagonal must be zero")

    graph = nx.from_numpy_array(adjacency)
    if not nx.is_connected(graph):
        raise ValueError("reference adjacency must be connected")
    if len(list(nx.isolates(graph))) != 0:
        raise ValueError("reference adjacency must not contain isolated nodes")


def _validate_graph_data(data) -> None:
    adjacency = np.asarray(data["adjacency"])
    source_num_nodes_value = np.asarray(data["source_num_nodes"])
    num_nodes_value = np.asarray(data["num_nodes"])
    lcc_num_nodes_value = np.asarray(data["lcc_num_nodes"])
    source_num_edges_value = np.asarray(data["source_num_edges"])
    source_num_connected_components_value = np.asarray(
        data["source_num_connected_components"]
    )
    source_num_isolated_nodes_value = np.asarray(data["source_num_isolated_nodes"])

    for key, value in (
        ("source_num_nodes", source_num_nodes_value),
        ("num_nodes", num_nodes_value),
        ("lcc_num_nodes", lcc_num_nodes_value),
        ("source_num_edges", source_num_edges_value),
        (
            "source_num_connected_components",
            source_num_connected_components_value,
        ),
        ("source_num_isolated_nodes", source_num_isolated_nodes_value),
    ):
        if value.dtype != np.int64 or value.ndim != 0:
            raise ValueError(f"{key} must be a scalar int64")

    source_num_nodes = int(source_num_nodes_value)
    num_nodes = int(num_nodes_value)
    lcc_num_nodes = int(lcc_num_nodes_value)
    source_num_edges = int(source_num_edges_value)
    source_num_connected_components = int(source_num_connected_components_value)
    source_num_isolated_nodes = int(source_num_isolated_nodes_value)
    target_mean_degree = int(data["target_mean_degree"])
    graph_family = str(np.asarray(data["graph_family"]).item())

    if source_num_nodes < num_nodes or num_nodes < 2:
        raise ValueError("source_num_nodes must be >= num_nodes >= 2")
    if lcc_num_nodes != num_nodes:
        raise ValueError("lcc_num_nodes must equal num_nodes")
    maximum_source_edges = source_num_nodes * (source_num_nodes - 1) // 2
    if not 0 <= source_num_edges <= maximum_source_edges:
        raise ValueError("source_num_edges is outside the simple-graph range")
    if not 1 <= source_num_connected_components <= source_num_nodes:
        raise ValueError("source_num_connected_components is invalid")
    if not 0 <= source_num_isolated_nodes <= source_num_nodes:
        raise ValueError("source_num_isolated_nodes is invalid")
    if source_num_isolated_nodes > source_num_connected_components:
        raise ValueError("source isolate count cannot exceed source component count")

    if (
        target_mean_degree <= 0
        or target_mean_degree % 2 != 0
        or target_mean_degree >= source_num_nodes
    ):
        raise ValueError(
            "target_mean_degree must be a positive even nominal degree smaller "
            "than source_num_nodes"
        )

    lcc_node_fraction_value = np.asarray(data["lcc_node_fraction"])
    if lcc_node_fraction_value.dtype != np.float64 or lcc_node_fraction_value.ndim != 0:
        raise ValueError("lcc_node_fraction must be a scalar float64")
    lcc_node_fraction = float(lcc_node_fraction_value)
    expected_lcc_node_fraction = num_nodes / source_num_nodes
    if not 0.0 < lcc_node_fraction <= 1.0:
        raise ValueError("lcc_node_fraction must be in (0, 1]")
    if not np.isclose(lcc_node_fraction, expected_lcc_node_fraction):
        raise ValueError("lcc_node_fraction does not match source and LCC sizes")

    lcc_source_nodes = np.asarray(data["lcc_source_nodes"])
    if lcc_source_nodes.dtype != np.int64 or lcc_source_nodes.ndim != 1:
        raise ValueError("lcc_source_nodes must be a one-dimensional int64 array")
    if lcc_source_nodes.size != num_nodes:
        raise ValueError("lcc_source_nodes length must equal num_nodes")
    if np.unique(lcc_source_nodes).size != num_nodes:
        raise ValueError("lcc_source_nodes must not contain duplicates")
    if np.any(lcc_source_nodes < 0) or np.any(lcc_source_nodes >= source_num_nodes):
        raise ValueError("lcc_source_nodes contains an out-of-range source node")
    if lcc_source_nodes.size > 1 and np.any(np.diff(lcc_source_nodes) <= 0):
        raise ValueError("lcc_source_nodes must be strictly increasing")

    if adjacency.dtype != np.uint8:
        raise ValueError(f"adjacency must be uint8, got {adjacency.dtype}")
    if adjacency.shape != (num_nodes, num_nodes):
        raise ValueError(f"Invalid adjacency shape: {adjacency.shape}")
    if not np.all(np.isin(adjacency, [0, 1])):
        raise ValueError("adjacency must be binary")
    if not np.array_equal(adjacency, adjacency.T):
        raise ValueError("adjacency must be symmetric")
    if np.any(np.diag(adjacency) != 0):
        raise ValueError("adjacency diagonal must be zero")

    graph = nx.from_numpy_array(adjacency)
    if graph.number_of_nodes() != num_nodes:
        raise ValueError("Graph node count does not match num_nodes")
    if not nx.is_connected(graph):
        raise ValueError("Final adjacency must be connected")
    if len(list(nx.isolates(graph))) != 0:
        raise ValueError("Final adjacency must not contain isolated nodes")

    final_statistics = _final_graph_statistics(adjacency)
    for key in ("actual_num_edges", "maximum_degree"):
        stored_value = np.asarray(data[key])
        if stored_value.dtype != np.int64 or stored_value.ndim != 0:
            raise ValueError(f"{key} must be a scalar int64")
        if int(stored_value) != final_statistics[key]:
            raise ValueError(f"Stored {key} does not match final adjacency")
    for key in ("actual_mean_degree", "edge_density", "degree_variance"):
        stored_value = np.asarray(data[key])
        if stored_value.dtype != np.float64 or stored_value.ndim != 0:
            raise ValueError(f"{key} must be a scalar float64")
        if not np.isclose(float(stored_value), final_statistics[key]):
            raise ValueError(f"Stored {key} does not match final adjacency")

    if graph_family not in GRAPH_FAMILIES:
        raise ValueError(f"Invalid graph_family={graph_family}")
    ba_attachment_edges = int(data["ba_attachment_edges"])
    ws_rewiring_probability = float(data["ws_rewiring_probability"])
    if graph_family == "er":
        expected_edges = _target_num_edges(source_num_nodes, target_mean_degree)
        if source_num_edges != expected_edges:
            raise ValueError("ER source edge count does not match its protocol")
        if ba_attachment_edges != -1 or not np.isnan(ws_rewiring_probability):
            raise ValueError("ER contains graph-family-specific fields with invalid values")
    elif graph_family == "ws":
        expected_edges = _target_num_edges(source_num_nodes, target_mean_degree)
        if source_num_edges != expected_edges:
            raise ValueError("WS source edge count does not match its protocol")
        if not np.isclose(ws_rewiring_probability, WS_REWIRING_PROBABILITY):
            raise ValueError("WS rewiring probability is incorrect")
        if ba_attachment_edges != -1:
            raise ValueError("WS ba_attachment_edges must be -1")
    else:
        expected_attachment_edges = target_mean_degree // 2
        if ba_attachment_edges != expected_attachment_edges:
            raise ValueError("BA attachment parameter does not match target_mean_degree")
        expected_edges = ba_attachment_edges * (
            source_num_nodes - ba_attachment_edges
        )
        if source_num_edges != expected_edges:
            raise ValueError("BA source edge count does not match its protocol")
        if not np.isnan(ws_rewiring_probability):
            raise ValueError("BA ws_rewiring_probability must be NaN")

    permutation = np.asarray(data["node_permutation"])
    if permutation.dtype != np.int64 or permutation.ndim != 1:
        raise ValueError("node_permutation must be a one-dimensional int64 array")
    if permutation.size != num_nodes:
        raise ValueError("node_permutation length must equal num_nodes")
    if not np.array_equal(np.sort(permutation), np.arange(num_nodes)):
        raise ValueError("node_permutation must be a permutation of 0..N-1")

    num_steps_value = np.asarray(data["num_steps"])
    if num_steps_value.dtype != np.int64 or num_steps_value.ndim != 0:
        raise ValueError("num_steps must be a scalar int64")
    if int(num_steps_value) != 10 or int(num_steps_value) != NUM_STEPS:
        raise ValueError("num_steps must remain equal to 10")

    support_query_specs = (
        (
            "threshold_support_indices",
            "threshold_query_indices",
            THRESHOLD_ROLLOUTS_PER_CONDITION,
            NUM_THRESHOLD_CONDITIONS,
        ),
        (
            "voter_support_indices",
            "voter_query_indices",
            VOTER_ROLLOUTS,
            1,
        ),
        (
            "sis_support_indices",
            "sis_query_indices",
            SIS_ROLLOUTS_PER_CONDITION,
            SIS_NUM_CONDITIONS,
        ),
        (
            "ising_support_indices",
            "ising_query_indices",
            ISING_ROLLOUTS_PER_CONDITION,
            ISING_NUM_CONDITIONS,
        ),
    )
    for (
        support_key,
        query_key,
        rollouts_per_condition,
        condition_count,
    ) in support_query_specs:
        support = np.asarray(data[support_key])
        query = np.asarray(data[query_key])
        if support.dtype != np.int64 or query.dtype != np.int64:
            raise ValueError(f"{support_key} and {query_key} must be int64")
        if support.ndim != 1 or query.ndim != 1:
            raise ValueError(f"{support_key} and {query_key} must be one-dimensional")
        if np.intersect1d(support, query).size != 0:
            raise ValueError(f"{support_key} and {query_key} must be disjoint")
        combined = np.sort(np.concatenate((support, query)))
        if not np.array_equal(combined, np.arange(rollouts_per_condition)):
            raise ValueError(f"{support_key} and {query_key} do not cover all rollouts")
        if support.size * condition_count < MAX_SUPPORT_ROLLOUTS:
            raise ValueError(f"{support_key} does not provide enough support rollouts")
        if query.size * condition_count < MAX_QUERY_ROLLOUTS:
            raise ValueError(f"{query_key} does not provide enough query rollouts")

    expected_state_shapes = {
        "threshold_states": (
            NUM_THRESHOLD_CONDITIONS,
            THRESHOLD_ROLLOUTS_PER_CONDITION,
            NUM_STEPS + 1,
            num_nodes,
        ),
        "voter_states": (VOTER_ROLLOUTS, NUM_STEPS + 1, num_nodes),
        "sis_states": (
            SIS_NUM_CONDITIONS,
            SIS_ROLLOUTS_PER_CONDITION,
            NUM_STEPS + 1,
            num_nodes,
        ),
        "ising_states": (
            ISING_NUM_CONDITIONS,
            ISING_ROLLOUTS_PER_CONDITION,
            NUM_STEPS + 1,
            num_nodes,
        ),
    }
    for states_key, expected_shape in expected_state_shapes.items():
        states = np.asarray(data[states_key])
        if states.dtype != np.uint8 or states.shape != expected_shape:
            raise ValueError(
                f"{states_key} must have dtype=uint8 and shape={expected_shape}, "
                f"got dtype={states.dtype}, shape={states.shape}"
            )
        if not np.all(np.isin(states, [0, 1])):
            raise ValueError(f"{states_key} must be binary")

    seed_keys = (
        "graph_seed",
        "permutation_seed",
        "split_shuffle_seed",
        "dynamics_master_seed",
        "threshold_parameter_seed",
        "threshold_initial_state_seeds",
        "voter_initial_state_seeds",
        "voter_dynamics_seeds",
        "sis_parameter_seed",
        "sis_initial_state_seeds",
        "sis_dynamics_seeds",
        "ising_parameter_seed",
        "ising_initial_state_seeds",
        "ising_dynamics_seeds",
    )
    for seed_key in seed_keys:
        values = np.asarray(data[seed_key])
        if values.dtype != np.int64 or np.any(values < 0):
            raise ValueError(f"{seed_key} must be non-negative int64")

    expected_seed_shapes = {
        "threshold_initial_state_seeds": (
            NUM_THRESHOLD_CONDITIONS,
            THRESHOLD_ROLLOUTS_PER_CONDITION,
        ),
        "voter_initial_state_seeds": (VOTER_ROLLOUTS,),
        "voter_dynamics_seeds": (VOTER_ROLLOUTS,),
        "sis_initial_state_seeds": (
            SIS_NUM_CONDITIONS,
            SIS_ROLLOUTS_PER_CONDITION,
        ),
        "sis_dynamics_seeds": (
            SIS_NUM_CONDITIONS,
            SIS_ROLLOUTS_PER_CONDITION,
        ),
        "ising_initial_state_seeds": (
            ISING_NUM_CONDITIONS,
            ISING_ROLLOUTS_PER_CONDITION,
        ),
        "ising_dynamics_seeds": (
            ISING_NUM_CONDITIONS,
            ISING_ROLLOUTS_PER_CONDITION,
        ),
    }
    for seed_key, expected_shape in expected_seed_shapes.items():
        if np.asarray(data[seed_key]).shape != expected_shape:
            raise ValueError(f"{seed_key} must have shape={expected_shape}")

    generation_attempt = np.asarray(data["graph_generation_attempt"])
    if generation_attempt.dtype != np.int64 or int(generation_attempt) < 1:
        raise ValueError("graph_generation_attempt must be a positive int64")
    for value in data.values() if isinstance(data, dict) else (data[key] for key in data.files):
        if np.asarray(value).dtype == object:
            raise ValueError("Object arrays are not allowed in v2 npz files")


def _save_npz(filepath: Path, data: dict) -> None:
    if filepath.exists():
        raise FileExistsError(f"Target file already exists: {filepath}")
    _validate_graph_data(data)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(filepath, **data)
    with np.load(filepath, allow_pickle=False) as loaded:
        _validate_graph_data(loaded)


def _validate_manifest(manifest: dict, graph_records: list[dict]) -> None:
    if set(manifest) != {"train"} or not isinstance(manifest["train"], list):
        raise ValueError("Expanded manifest must contain only a train list")
    record_by_path = {record["path"]: record for record in graph_records}
    paths = manifest["train"]
    if len(paths) != len(set(paths)):
        raise ValueError("Manifest train contains duplicate paths")
    for path in paths:
        if path not in record_by_path:
            raise ValueError(f"Unknown manifest path: {path}")
        if "\\" in path or Path(path).is_absolute():
            raise ValueError(f"Manifest path must be relative POSIX: {path}")

    class_ids = [record_by_path[path]["isomorphism_class_id"] for path in paths]
    if len(class_ids) != len(set(class_ids)):
        raise ValueError("Manifest train contains repeated isomorphism classes")

def _write_json(filepath: Path, payload: dict) -> None:
    if filepath.exists():
        raise FileExistsError(f"Target file already exists: {filepath}")
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)


def regenerate_dynamics(source_root: Path, output_root: Path) -> None:
    source_root = Path(source_root).resolve()
    output_root = Path(output_root).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Source root does not exist: {source_root}")
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    if output_root == source_root or source_root in output_root.parents:
        raise ValueError("output_root must be separate from source_root")

    manifest_relative_path = Path("manifests") / "iid_all_families.json"
    source_manifest_path = source_root / manifest_relative_path
    with source_manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict):
        raise TypeError("manifest must be a JSON object")

    relative_paths = []
    seen_paths = set()
    for split, split_paths in manifest.items():
        if not isinstance(split, str) or not isinstance(split_paths, list):
            raise TypeError("manifest splits must map string names to path lists")
        for relative_path in split_paths:
            if not isinstance(relative_path, str):
                raise TypeError("manifest graph paths must be strings")
            path_value = Path(relative_path)
            if path_value.is_absolute() or ".." in path_value.parts:
                raise ValueError(
                    f"manifest graph path must stay within its root: {relative_path}"
                )
            if relative_path not in seen_paths:
                seen_paths.add(relative_path)
                relative_paths.append(relative_path)

    for relative_path in tqdm(
        relative_paths,
        desc="Regenerating dynamics",
        total=len(relative_paths),
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
    ):
        source_path = source_root / relative_path
        with np.load(source_path, allow_pickle=False) as loaded:
            graph_data = {
                key: np.asarray(loaded[key]).copy()
                for key in loaded.files
            }
        adjacency = np.asarray(graph_data["adjacency"])
        dynamics_master_seed_value = np.asarray(
            graph_data["dynamics_master_seed"]
        )
        if (
            dynamics_master_seed_value.dtype != np.int64
            or dynamics_master_seed_value.ndim != 0
            or int(dynamics_master_seed_value) < 0
        ):
            raise ValueError(
                f"Invalid dynamics_master_seed in source graph: {relative_path}"
            )

        graph_data["num_steps"] = np.int64(NUM_STEPS)
        graph_data.update(
            _generate_dynamics_data(
                adjacency,
                int(dynamics_master_seed_value),
            )
        )
        _save_npz(output_root / relative_path, graph_data)

    _write_json(output_root / manifest_relative_path, manifest)
    source_summary_path = source_root / "dataset_summary.json"
    if source_summary_path.is_file():
        with source_summary_path.open("r", encoding="utf-8") as stream:
            summary = json.load(stream)
        if not isinstance(summary, dict):
            raise TypeError("dataset_summary.json must contain a JSON object")
        summary.update(_observation_metadata())
        _write_json(output_root / "dataset_summary.json", summary)


def _register_evaluation_reference_graphs(
    fingerprint_buckets: dict,
    exact_adjacencies: set[bytes],
) -> dict[str, int]:
    with LEGACY_IID_MANIFEST_PATH.open("r", encoding="utf-8") as stream:
        legacy_manifest = json.load(stream)
    registered_counts = {"validation": 0, "test_iid": 0}
    for manifest_key in registered_counts:
        for relative_path in legacy_manifest[manifest_key]:
            source_path = LEGACY_V2_ROOT / relative_path
            with np.load(source_path, allow_pickle=False) as data:
                _validate_reference_graph_data(data)
                if int(data["num_nodes"]) > 50:
                    continue
                adjacency = np.asarray(data["adjacency"], dtype=np.uint8)
                _, class_id = _register_nonisomorphic_graph(
                    nx.from_numpy_array(adjacency),
                    fingerprint_buckets,
                )
                if class_id < 0:
                    raise RuntimeError(
                        "Evaluation reference graphs are isomorphic: "
                        f"{relative_path}"
                    )
                exact_adjacencies.add(adjacency.tobytes())
                registered_counts[manifest_key] += 1
    return registered_counts


def _write_expanded_manifest(
    train_records: list[dict],
) -> None:
    manifest = {"train": sorted(record["path"] for record in train_records)}
    _validate_manifest(manifest, train_records)
    _write_json(MANIFEST_DIR / "iid_all_families.json", manifest)


def generate_v2_dataset() -> None:
    if V2_ROOT.exists():
        raise FileExistsError(
            f"Expanded output already exists; remove it manually first: {V2_ROOT}"
        )

    global_rng = np.random.default_rng(V2_BASE_SEED)
    fingerprint_buckets = {"__next_class_id__": 0}
    exact_adjacencies: set[bytes] = set()
    registered_reference_counts = _register_evaluation_reference_graphs(
        fingerprint_buckets,
        exact_adjacencies,
    )
    train_records = []
    rejected_isomorphic_graphs = 0
    cell_count = sum(
        len(_mean_degrees_for_size(num_nodes))
        for num_nodes in TRAIN_NODE_SIZES
    ) * len(GRAPH_FAMILIES)
    if cell_count != EXPECTED_TRAIN_CELL_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_TRAIN_CELL_COUNT} train cells, got {cell_count}"
        )

    progress = tqdm(
        total=EXPECTED_TRAIN_GRAPH_FILES,
        desc="Generating expanded dataset",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
    )
    try:
        for source_num_nodes in TRAIN_NODE_SIZES:
            for graph_family in GRAPH_FAMILIES:
                for target_mean_degree in _mean_degrees_for_size(source_num_nodes):
                    split_shuffle_seed = int(global_rng.integers(0, MAX_SEED))
                    for cell_index in range(TRAIN_GRAPHS_PER_CELL):
                        for generation_attempt in range(
                            1, MAX_GRAPH_GENERATION_ATTEMPTS + 1
                        ):
                            graph_seed = int(global_rng.integers(0, MAX_SEED))
                            permutation_seed = int(global_rng.integers(0, MAX_SEED))
                            dynamics_master_seed = int(
                                global_rng.integers(0, MAX_SEED)
                            )
                            if graph_family == "er":
                                source_adjacency = _generate_er_graph(
                                    source_num_nodes, target_mean_degree, graph_seed
                                )
                                ba_attachment_edges = -1
                                ws_rewiring_probability = np.nan
                            elif graph_family == "ws":
                                source_adjacency = _generate_ws_graph(
                                    source_num_nodes, target_mean_degree, graph_seed
                                )
                                ba_attachment_edges = -1
                                ws_rewiring_probability = WS_REWIRING_PROBABILITY
                            else:
                                source_adjacency, ba_attachment_edges = (
                                    _generate_ba_graph(
                                        source_num_nodes,
                                        target_mean_degree,
                                        graph_seed,
                                    )
                                )
                                ws_rewiring_probability = np.nan

                            source_graph = nx.from_numpy_array(source_adjacency)
                            lcc_adjacency, lcc_source_nodes = (
                                _extract_largest_connected_component(source_adjacency)
                            )
                            num_nodes = lcc_adjacency.shape[0]
                            if num_nodes < 2:
                                continue
                            wl_hash, class_id = _register_nonisomorphic_graph(
                                nx.from_numpy_array(lcc_adjacency),
                                fingerprint_buckets,
                            )
                            if class_id < 0:
                                rejected_isomorphic_graphs += 1
                                continue

                            permuted_adjacency, node_permutation = _permute_adjacency(
                                lcc_adjacency, permutation_seed
                            )
                            adjacency_key = permuted_adjacency.tobytes()
                            if adjacency_key in exact_adjacencies:
                                raise RuntimeError(
                                    "Exact duplicate adjacency entered graph bank"
                                )
                            exact_adjacencies.add(adjacency_key)
                            final_statistics = _final_graph_statistics(
                                permuted_adjacency
                            )
                            filename = (
                                f"{graph_family}_srcn{source_num_nodes}_"
                                f"k{target_mean_degree}_g{cell_index:03d}.npz"
                            )
                            filepath = (
                                GRAPH_BANK_DIR
                                / graph_family
                                / f"srcn{source_num_nodes}"
                                / filename
                            )
                            relative_path = filepath.relative_to(V2_ROOT).as_posix()
                            data = {
                                "adjacency": permuted_adjacency,
                                "graph_family": graph_family,
                                "source_num_nodes": np.int64(source_num_nodes),
                                "num_nodes": np.int64(num_nodes),
                                "lcc_num_nodes": np.int64(num_nodes),
                                "target_mean_degree": np.int64(target_mean_degree),
                                "source_num_edges": np.int64(
                                    source_graph.number_of_edges()
                                ),
                                "source_num_connected_components": np.int64(
                                    nx.number_connected_components(source_graph)
                                ),
                                "source_num_isolated_nodes": np.int64(
                                    len(list(nx.isolates(source_graph)))
                                ),
                                "lcc_node_fraction": np.float64(
                                    num_nodes / source_num_nodes
                                ),
                                "lcc_source_nodes": lcc_source_nodes,
                                "actual_num_edges": np.int64(
                                    final_statistics["actual_num_edges"]
                                ),
                                "actual_mean_degree": np.float64(
                                    final_statistics["actual_mean_degree"]
                                ),
                                "edge_density": np.float64(
                                    final_statistics["edge_density"]
                                ),
                                "degree_variance": np.float64(
                                    final_statistics["degree_variance"]
                                ),
                                "maximum_degree": np.int64(
                                    final_statistics["maximum_degree"]
                                ),
                                "graph_seed": np.int64(graph_seed),
                                "graph_generation_attempt": np.int64(
                                    generation_attempt
                                ),
                                "ba_attachment_edges": np.int64(
                                    ba_attachment_edges
                                ),
                                "ws_rewiring_probability": np.float64(
                                    ws_rewiring_probability
                                ),
                                "permutation_seed": np.int64(permutation_seed),
                                "node_permutation": node_permutation,
                                "wl_hash": wl_hash,
                                "isomorphism_class_id": np.int64(class_id),
                                "split_shuffle_seed": np.int64(split_shuffle_seed),
                                "num_steps": np.int64(NUM_STEPS),
                            }
                            data.update(
                                _generate_dynamics_data(
                                    permuted_adjacency, dynamics_master_seed
                                )
                            )
                            _save_npz(filepath, data)
                            train_records.append(
                                {
                                    "path": relative_path,
                                    "graph_family": graph_family,
                                    "source_num_nodes": source_num_nodes,
                                    "num_nodes": num_nodes,
                                    "target_mean_degree": target_mean_degree,
                                    "isomorphism_class_id": class_id,
                                    "role": "base_train",
                                }
                            )
                            progress.set_postfix(
                                family=graph_family,
                                N=source_num_nodes,
                                k=target_mean_degree,
                            )
                            progress.update(1)
                            break
                        else:
                            raise RuntimeError(
                                "Failed to generate a unique train graph for "
                                f"({graph_family}, {source_num_nodes}, "
                                f"{target_mean_degree}, {cell_index})"
                            )
    finally:
        progress.close()

    if len(train_records) != EXPECTED_TRAIN_GRAPH_FILES:
        raise RuntimeError(
            f"Expected {EXPECTED_TRAIN_GRAPH_FILES} train graphs, "
            f"got {len(train_records)}"
        )
    _write_expanded_manifest(train_records)

    family_counts = Counter(record["graph_family"] for record in train_records)
    node_counts = Counter(record["source_num_nodes"] for record in train_records)
    cell_counts = Counter(
        (
            record["graph_family"],
            record["source_num_nodes"],
            record["target_mean_degree"],
        )
        for record in train_records
    )
    summary = {
        "train_graph_count": len(train_records),
        "train_graphs_per_cell": TRAIN_GRAPHS_PER_CELL,
        "train_cell_count": cell_count,
        "train_graph_count_by_family": dict(sorted(family_counts.items())),
        "train_graph_count_by_num_nodes": {
            str(key): value for key, value in sorted(node_counts.items())
        },
        "train_graph_count_by_cell": {
            f"{family}|srcn{num_nodes}|k{degree}": count
            for (family, num_nodes, degree), count in sorted(cell_counts.items())
        },
        "train_record_count_if_expanded_by_dynamics": len(train_records) * 4,
        "isomorphism_exclusion_reference_root": str(LEGACY_V2_ROOT),
        "registered_validation_reference_graph_count": (
            registered_reference_counts["validation"]
        ),
        "registered_test_iid_reference_graph_count": (
            registered_reference_counts["test_iid"]
        ),
        "train_source_node_sizes": list(TRAIN_NODE_SIZES),
        "training_bank_policy": "fully_regenerated_75_per_cell",
        "rejected_isomorphic_graphs": rejected_isomorphic_graphs,
        "manifest_files": ["manifests/iid_all_families.json"],
        **_observation_metadata(),
    }
    _write_json(SUMMARY_PATH, summary)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate RESCENE v2 graph/dynamics datasets."
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("generate-expanded",),
        help=(
            "Optional: generate the complete expanded graph bank. Without a "
            "command, regenerate both fixed obs1000 dynamics datasets."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.command == "generate-expanded":
        generate_v2_dataset()
        return

    print("[1/2] Regenerating validation/test dynamics")
    print(f"Source: {LEGACY_V2_ROOT}")
    print(f"Output: {OBS1000_EVAL_ROOT}")
    regenerate_dynamics(
        source_root=LEGACY_V2_ROOT,
        output_root=OBS1000_EVAL_ROOT,
    )
    print("[1/2] Validation/test dynamics completed.")

    print("[2/2] Regenerating expanded training dynamics")
    print(f"Source: {V2_ROOT}")
    print(f"Output: {OBS1000_TRAIN_ROOT}")
    regenerate_dynamics(
        source_root=V2_ROOT,
        output_root=OBS1000_TRAIN_ROOT,
    )

    print("Obs1000 dataset generation completed.")
    print(f"Evaluation root: {OBS1000_EVAL_ROOT}")
    print(f"Training root: {OBS1000_TRAIN_ROOT}")


if __name__ == "__main__":
    main()
