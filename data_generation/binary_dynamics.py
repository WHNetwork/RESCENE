"""Unified 15 binary network dynamics simulators shared by small and large datasets."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from data_generation.graph_generation import (
    MAX_GRAPH_GENERATION_ATTEMPTS,
    MAX_SEED,
    extract_largest_connected_component,
    final_graph_statistics,
    generate_source_adjacency,
    permute_adjacency,
)


BINARY_DYNAMICS: tuple[str, ...] = (
    "threshold",
    "voter",
    "sis",
    "ising",
    "majority_vote",
    "kirman",
    "language",
    "watts_threshold",
    "limited_imitation",
    "threshold_contagion",
    "aging_voter",
    "anti_voter",
    "prisoners_dilemma",
    "llna",
    "simple_exclusion",
)

NUM_ROLLOUTS = 500
NUM_STEPS = 30
NUM_STATES = NUM_STEPS + 1
LARGE_INFERENCE_ROLLOUTS = 400
LARGE_EVALUATION_ROLLOUTS = 100

DENSE_MATMUL_MAX_NODES = 64
LARGE_GRAPH_CHUNK_THRESHOLD = 100
LARGE_GRAPH_ROLLOUT_CHUNK_SIZE = 100

# Multi-condition protocol constants preserved from existing discrete dynamics.
THRESHOLD_CONDITIONS = 3
THRESHOLD_MIN = 0.3
THRESHOLD_MAX = 0.7

SIS_RECOVERY_PROBABILITY = 0.5
SIS_CONDITIONS = 6
SIS_NORMALIZED_RHOS = (0.8, 1.0, 1.3)
SIS_INDEPENDENT_BETAS = (0.05, 0.15, 0.30)

ISING_CONDITIONS = 6
ISING_INTERACTION_SCALE_MIN = 0.5
ISING_INTERACTION_SCALE_MAX = 2.0
ISING_INDEPENDENT_COUPLING_MIN = 0.02
ISING_INDEPENDENT_COUPLING_MAX = 0.30
ISING_TEMPERATURE_MIN = 0.5
ISING_TEMPERATURE_MAX = 2.0
ISING_EXTERNAL_FIELD_MIN = -0.5
ISING_EXTERNAL_FIELD_MAX = 0.5

# Life-Like Network Automata (LLNA) rules: B2478/S25 and B1357/S2468.
LLNA_RULES: tuple[str, ...] = ("B2478/S25", "B1357/S2468")
_LLNA_BIRTH_TABLE = np.zeros((2, 9), dtype=bool)
_LLNA_BIRTH_TABLE[0, [2, 4, 7, 8]] = True
_LLNA_BIRTH_TABLE[1, [1, 3, 5, 7]] = True
_LLNA_SURVIVAL_TABLE = np.zeros((2, 9), dtype=bool)
_LLNA_SURVIVAL_TABLE[0, [2, 5]] = True
_LLNA_SURVIVAL_TABLE[1, [2, 4, 6, 8]] = True


@dataclass(frozen=True)
class GraphTopology:
    """Precomputed static graph structures reused across all 15 dynamics."""

    num_nodes: int
    num_edges: int
    degrees: np.ndarray
    degrees_f64: np.ndarray
    mean_degree: float
    second_degree_moment: float
    max_degree: int
    adj_csr: sparse.csr_matrix
    adj_f64: np.ndarray | None
    neighbor_indptr: np.ndarray
    neighbor_indices: np.ndarray
    edges_u: np.ndarray
    edges_v: np.ndarray

    @classmethod
    def from_adjacency(cls, adjacency: np.ndarray) -> "GraphTopology":
        adj = np.asarray(adjacency, dtype=np.uint8)
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
            raise ValueError(f"adjacency must be a square 2D array, got {adj.shape}")
        num_nodes = int(adj.shape[0])
        if num_nodes < 2:
            raise ValueError("graph must contain at least 2 nodes")
        degrees = adj.sum(axis=1, dtype=np.int32)
        if np.any(degrees <= 0):
            raise ValueError("graph topology must not contain isolated nodes")

        degrees_f64 = degrees.astype(np.float64)
        adj_csr = sparse.csr_matrix(adj, dtype=np.int32)
        edges_u, edges_v = np.nonzero(np.triu(adj, k=1))
        edges_u = edges_u.astype(np.int32, copy=False)
        edges_v = edges_v.astype(np.int32, copy=False)
        if edges_u.size == 0:
            raise ValueError("graph topology must contain at least one edge")

        adj_f64 = (
            adj.astype(np.float64)
            if num_nodes <= DENSE_MATMUL_MAX_NODES
            else None
        )
        return cls(
            num_nodes=num_nodes,
            num_edges=int(edges_u.size),
            degrees=degrees,
            degrees_f64=degrees_f64,
            mean_degree=float(np.mean(degrees_f64)),
            second_degree_moment=float(np.mean(degrees_f64 ** 2)),
            max_degree=int(np.max(degrees)),
            adj_csr=adj_csr,
            adj_f64=adj_f64,
            neighbor_indptr=adj_csr.indptr.astype(np.int32, copy=True),
            neighbor_indices=adj_csr.indices.astype(np.int32, copy=True),
            edges_u=edges_u,
            edges_v=edges_v,
        )

    def active_neighbors(self, state: np.ndarray) -> np.ndarray:
        """Compute active neighbor counts m_i = sum_j A_ij x_j in exact int32.

        Args:
            state: Binary array of shape [B, N] (uint8 or numeric 0/1).
        Returns:
            int32 array of shape [B, N], avoiding uint8 overflow for large graphs.
        """
        if self.adj_f64 is not None:
            return np.rint(state.astype(np.float64) @ self.adj_f64).astype(np.int32)
        return self.adj_csr.dot(state.astype(np.int32).T).T


def sample_initial_states(
    num_rollouts: int,
    num_nodes: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample independent binary initial states with active count in [1, N-1]."""
    states = np.zeros((num_rollouts, num_nodes), dtype=np.uint8)
    active_counts = rng.integers(1, num_nodes, size=num_rollouts)
    for idx in range(num_rollouts):
        active_nodes = rng.choice(
            num_nodes,
            size=int(active_counts[idx]),
            replace=False,
        )
        states[idx, active_nodes] = 1
    return states


def _allocate_condition_ids(
    num_rollouts: int,
    num_conditions: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Distribute rollouts evenly across conditions and return unshuffled condition IDs."""
    base, remainder = divmod(num_rollouts, num_conditions)
    counts = np.full(num_conditions, base, dtype=np.int64)
    if remainder > 0:
        extra = rng.choice(num_conditions, size=remainder, replace=False)
        counts[extra] += 1
    return np.repeat(np.arange(num_conditions, dtype=np.int32), counts)


def _default_chunk_size(num_nodes: int, num_rollouts: int) -> int:
    if num_nodes <= LARGE_GRAPH_CHUNK_THRESHOLD:
        return num_rollouts
    return min(num_rollouts, LARGE_GRAPH_ROLLOUT_CHUNK_SIZE)


def _simulate_threshold(
    topology: GraphTopology,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int,
    num_steps: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """01. Reversible Threshold model (3 global thresholds in [0.3, 0.7])."""
    theta_values = param_rng.uniform(
        THRESHOLD_MIN,
        THRESHOLD_MAX,
        size=THRESHOLD_CONDITIONS,
    ).astype(np.float64)
    condition_ids = _allocate_condition_ids(num_rollouts, THRESHOLD_CONDITIONS, traj_rng)
    perm = traj_rng.permutation(num_rollouts)
    condition_ids = condition_ids[perm]
    rollout_thetas = theta_values[condition_ids]

    states = np.empty((num_rollouts, num_steps + 1, topology.num_nodes), dtype=np.uint8)
    inv_degrees = 1.0 / topology.degrees_f64[None, :]
    for start in range(0, num_rollouts, chunk_size):
        end = min(start + chunk_size, num_rollouts)
        state = sample_initial_states(end - start, topology.num_nodes, traj_rng)
        states[start:end, 0] = state
        theta_col = rollout_thetas[start:end, None]
        for t in range(num_steps):
            m = topology.active_neighbors(state)
            r = m * inv_degrees
            equal_mask = np.isclose(r, theta_col)
            above_mask = (r > theta_col) & ~equal_mask
            below_mask = (r < theta_col) & ~equal_mask
            next_state = state.copy()
            next_state[above_mask] = 1
            next_state[below_mask] = 0
            state = next_state
            states[start:end, t + 1] = state

    summary = {"threshold_values": theta_values.tolist()}
    arrays = {
        "threshold_values": theta_values,
        "threshold_condition_ids": condition_ids,
    }
    return states, summary, arrays


def _simulate_voter(
    topology: GraphTopology,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int,
    num_steps: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """02. Synchronous Voter model: P(x_i(t+1) = 1) = m_i / k_i."""
    del param_rng
    states = np.empty((num_rollouts, num_steps + 1, topology.num_nodes), dtype=np.uint8)
    inv_degrees = 1.0 / topology.degrees_f64[None, :]
    for start in range(0, num_rollouts, chunk_size):
        end = min(start + chunk_size, num_rollouts)
        batch = end - start
        state = sample_initial_states(batch, topology.num_nodes, traj_rng)
        states[start:end, 0] = state
        for t in range(num_steps):
            r = topology.active_neighbors(state) * inv_degrees
            state = (traj_rng.random((batch, topology.num_nodes)) < r).astype(np.uint8)
            states[start:end, t + 1] = state
    return states, {}, {}


def _simulate_sis(
    topology: GraphTopology,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int,
    num_steps: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """03. Synchronous SIS model (mu=0.5, 3 normalized + 3 independent betas)."""
    del param_rng
    beta_c = (
        SIS_RECOVERY_PROBABILITY
        * topology.mean_degree
        / topology.second_degree_moment
    )
    betas = np.asarray(
        (
            *(rho * beta_c for rho in SIS_NORMALIZED_RHOS),
            *SIS_INDEPENDENT_BETAS,
        ),
        dtype=np.float64,
    )
    betas = np.clip(betas, 0.0, 1.0)
    condition_ids = _allocate_condition_ids(num_rollouts, SIS_CONDITIONS, traj_rng)
    perm = traj_rng.permutation(num_rollouts)
    condition_ids = condition_ids[perm]
    rollout_betas = betas[condition_ids]

    states = np.empty((num_rollouts, num_steps + 1, topology.num_nodes), dtype=np.uint8)
    stay_infected_prob = 1.0 - SIS_RECOVERY_PROBABILITY
    for start in range(0, num_rollouts, chunk_size):
        end = min(start + chunk_size, num_rollouts)
        batch = end - start
        state = sample_initial_states(batch, topology.num_nodes, traj_rng)
        states[start:end, 0] = state
        one_minus_beta = (1.0 - rollout_betas[start:end])[:, None]
        for t in range(num_steps):
            m = topology.active_neighbors(state)
            # F_i = 1 - (1 - beta)^m_i for x_i=0; G_i = mu (stay 1 with 1 - mu) for x_i=1.
            p_infect = 1.0 - np.power(one_minus_beta, m)
            p_one = np.where(state == 0, p_infect, stay_infected_prob)
            state = (traj_rng.random((batch, topology.num_nodes)) < p_one).astype(
                np.uint8
            )
            states[start:end, t + 1] = state

    summary = {
        "sis_recovery_probability": SIS_RECOVERY_PROBABILITY,
        "sis_beta_c": float(beta_c),
        "sis_infection_probabilities": betas.tolist(),
    }
    arrays = {
        "sis_infection_probabilities": betas,
        "sis_condition_ids": condition_ids,
    }
    return states, summary, arrays


def _simulate_ising(
    topology: GraphTopology,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int,
    num_steps: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """04. Synchronous Glauber Ising model (3 degree-normalized + 3 independent J)."""
    interaction_scales = np.full(ISING_CONDITIONS, np.nan, dtype=np.float64)
    interaction_scales[:3] = param_rng.uniform(
        ISING_INTERACTION_SCALE_MIN,
        ISING_INTERACTION_SCALE_MAX,
        size=3,
    )
    couplings = np.empty(ISING_CONDITIONS, dtype=np.float64)
    couplings[:3] = interaction_scales[:3] / topology.mean_degree
    couplings[3:] = param_rng.uniform(
        ISING_INDEPENDENT_COUPLING_MIN,
        ISING_INDEPENDENT_COUPLING_MAX,
        size=3,
    )
    temperatures = param_rng.uniform(
        ISING_TEMPERATURE_MIN,
        ISING_TEMPERATURE_MAX,
        size=ISING_CONDITIONS,
    ).astype(np.float64)
    external_fields = param_rng.uniform(
        ISING_EXTERNAL_FIELD_MIN,
        ISING_EXTERNAL_FIELD_MAX,
        size=ISING_CONDITIONS,
    ).astype(np.float64)

    condition_ids = _allocate_condition_ids(num_rollouts, ISING_CONDITIONS, traj_rng)
    perm = traj_rng.permutation(num_rollouts)
    condition_ids = condition_ids[perm]
    rollout_j = couplings[condition_ids]
    rollout_temp = temperatures[condition_ids]
    rollout_h = external_fields[condition_ids]

    states = np.empty((num_rollouts, num_steps + 1, topology.num_nodes), dtype=np.uint8)
    degrees_row = topology.degrees_f64[None, :]
    for start in range(0, num_rollouts, chunk_size):
        end = min(start + chunk_size, num_rollouts)
        batch = end - start
        state = sample_initial_states(batch, topology.num_nodes, traj_rng)
        states[start:end, 0] = state
        j_col = rollout_j[start:end, None]
        inv_temp_col = (2.0 / rollout_temp[start:end])[:, None]
        h_col = rollout_h[start:end, None]
        for t in range(num_steps):
            m = topology.active_neighbors(state)
            # sum_j A_ij (2 x_j - 1) = 2 * m_i - k_i.
            local_field = j_col * (2.0 * m - degrees_row) + h_col
            logits = np.clip(inv_temp_col * local_field, -60.0, 60.0)
            p_one = 1.0 / (1.0 + np.exp(-logits))
            state = (traj_rng.random((batch, topology.num_nodes)) < p_one).astype(
                np.uint8
            )
            states[start:end, t + 1] = state

    summary = {
        "ising_coupling_strengths": couplings.tolist(),
        "ising_temperatures": temperatures.tolist(),
        "ising_external_fields": external_fields.tolist(),
    }
    arrays = {
        "ising_interaction_scales": interaction_scales,
        "ising_coupling_strengths": couplings,
        "ising_temperatures": temperatures,
        "ising_external_fields": external_fields,
        "ising_condition_ids": condition_ids,
    }
    return states, summary, arrays


def _simulate_majority_vote(
    topology: GraphTopology,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int,
    num_steps: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """05. Majority-vote model with per-rollout noise Q ~ Uniform(0.01, 0.30)."""
    q_values = param_rng.uniform(0.01, 0.30, size=num_rollouts).astype(np.float64)
    states = np.empty((num_rollouts, num_steps + 1, topology.num_nodes), dtype=np.uint8)
    degrees_row = topology.degrees[None, :]
    for start in range(0, num_rollouts, chunk_size):
        end = min(start + chunk_size, num_rollouts)
        batch = end - start
        state = sample_initial_states(batch, topology.num_nodes, traj_rng)
        states[start:end, 0] = state
        q_col = q_values[start:end, None]
        one_minus_q_col = 1.0 - q_col
        for t in range(num_steps):
            two_m = 2 * topology.active_neighbors(state)
            p_one = np.where(
                two_m > degrees_row,
                one_minus_q_col,
                np.where(two_m < degrees_row, q_col, 0.5),
            )
            state = (traj_rng.random((batch, topology.num_nodes)) < p_one).astype(
                np.uint8
            )
            states[start:end, t + 1] = state

    return states, {}, {"majority_vote_q": q_values.astype(np.float32)}


def _simulate_kirman(
    topology: GraphTopology,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int,
    num_steps: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """06. Kirman model: F = c1 + d * m_i, G = c2 + d * (k_i - m_i)."""
    c1 = param_rng.uniform(0.01, 0.10, size=num_rollouts).astype(np.float64)
    c2 = param_rng.uniform(0.01, 0.10, size=num_rollouts).astype(np.float64)
    d_scale = param_rng.uniform(0.2, 0.8, size=num_rollouts).astype(np.float64)
    d = d_scale / float(topology.max_degree)

    states = np.empty((num_rollouts, num_steps + 1, topology.num_nodes), dtype=np.uint8)
    degrees_row = topology.degrees_f64[None, :]
    for start in range(0, num_rollouts, chunk_size):
        end = min(start + chunk_size, num_rollouts)
        batch = end - start
        state = sample_initial_states(batch, topology.num_nodes, traj_rng)
        states[start:end, 0] = state
        c1_col = c1[start:end, None]
        c2_col = c2[start:end, None]
        d_col = d[start:end, None]
        for t in range(num_steps):
            m = topology.active_neighbors(state)
            f_prob = np.clip(c1_col + d_col * m, 0.0, 1.0)
            g_prob = np.clip(c2_col + d_col * (degrees_row - m), 0.0, 1.0)
            p_one = np.where(state == 0, f_prob, 1.0 - g_prob)
            state = (traj_rng.random((batch, topology.num_nodes)) < p_one).astype(
                np.uint8
            )
            states[start:end, t + 1] = state

    arrays = {
        "kirman_c1": c1.astype(np.float32),
        "kirman_c2": c2.astype(np.float32),
        "kirman_d_scale": d_scale.astype(np.float32),
        "kirman_d": d.astype(np.float32),
    }
    return states, {}, arrays


def _simulate_language(
    topology: GraphTopology,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int,
    num_steps: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """07. Language competition model: F = S * r^alpha, G = (1-S) * (1-r)^alpha."""
    s_values = param_rng.uniform(0.2, 0.8, size=num_rollouts).astype(np.float64)
    alpha_values = param_rng.uniform(0.5, 2.0, size=num_rollouts).astype(np.float64)

    states = np.empty((num_rollouts, num_steps + 1, topology.num_nodes), dtype=np.uint8)
    inv_degrees = 1.0 / topology.degrees_f64[None, :]
    for start in range(0, num_rollouts, chunk_size):
        end = min(start + chunk_size, num_rollouts)
        batch = end - start
        state = sample_initial_states(batch, topology.num_nodes, traj_rng)
        states[start:end, 0] = state
        s_col = s_values[start:end, None]
        one_minus_s_col = 1.0 - s_col
        alpha_col = alpha_values[start:end, None]
        for t in range(num_steps):
            r = np.clip(topology.active_neighbors(state) * inv_degrees, 0.0, 1.0)
            f_prob = s_col * np.power(r, alpha_col)
            g_prob = one_minus_s_col * np.power(np.clip(1.0 - r, 0.0, 1.0), alpha_col)
            p_one = np.where(state == 0, f_prob, 1.0 - g_prob)
            state = (traj_rng.random((batch, topology.num_nodes)) < p_one).astype(
                np.uint8
            )
            states[start:end, t + 1] = state

    arrays = {
        "language_s": s_values.astype(np.float32),
        "language_alpha": alpha_values.astype(np.float32),
    }
    return states, {}, arrays


def _simulate_watts_threshold(
    topology: GraphTopology,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int,
    num_steps: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """08. Watts irreversible threshold model with node-level theta_i ~ Uniform(0.1, 0.6)."""
    del param_rng
    # Node-level thresholds depend on N, so they are drawn from the graph-specific stream.
    thetas = traj_rng.uniform(
        0.1,
        0.6,
        size=(num_rollouts, topology.num_nodes),
    ).astype(np.float64)

    states = np.empty((num_rollouts, num_steps + 1, topology.num_nodes), dtype=np.uint8)
    inv_degrees = 1.0 / topology.degrees_f64[None, :]
    for start in range(0, num_rollouts, chunk_size):
        end = min(start + chunk_size, num_rollouts)
        state = sample_initial_states(end - start, topology.num_nodes, traj_rng)
        states[start:end, 0] = state
        theta_chunk = thetas[start:end]
        for t in range(num_steps):
            r = topology.active_neighbors(state) * inv_degrees
            state = ((state == 1) | (r > theta_chunk)).astype(np.uint8)
            states[start:end, t + 1] = state

    return states, {}, {"watts_threshold_theta": thetas.astype(np.float32)}


def _simulate_limited_imitation(
    topology: GraphTopology,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int,
    num_steps: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """09. Deterministic Limited Imitation: x_i(t+1) = 1 iff lower_i <= r_i <= upper_i."""
    del param_rng
    lower = traj_rng.uniform(
        0.0,
        0.5,
        size=(num_rollouts, topology.num_nodes),
    ).astype(np.float64)
    upper = traj_rng.uniform(
        0.5,
        1.0,
        size=(num_rollouts, topology.num_nodes),
    ).astype(np.float64)

    states = np.empty((num_rollouts, num_steps + 1, topology.num_nodes), dtype=np.uint8)
    inv_degrees = 1.0 / topology.degrees_f64[None, :]
    for start in range(0, num_rollouts, chunk_size):
        end = min(start + chunk_size, num_rollouts)
        state = sample_initial_states(end - start, topology.num_nodes, traj_rng)
        states[start:end, 0] = state
        lower_chunk = lower[start:end]
        upper_chunk = upper[start:end]
        for t in range(num_steps):
            r = topology.active_neighbors(state) * inv_degrees
            state = ((r >= lower_chunk) & (r <= upper_chunk)).astype(np.uint8)
            states[start:end, t + 1] = state

    arrays = {
        "limited_imitation_lower": lower.astype(np.float32),
        "limited_imitation_upper": upper.astype(np.float32),
    }
    return states, {}, arrays


def _simulate_threshold_contagion(
    topology: GraphTopology,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int,
    num_steps: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """10. Threshold Contagion: F = beta * I(m_i >= tau), G = gamma, tau in {2, 3}."""
    tau = param_rng.integers(2, 4, size=num_rollouts, dtype=np.int32)
    beta = param_rng.uniform(0.3, 1.0, size=num_rollouts).astype(np.float64)
    gamma = param_rng.uniform(0.05, 0.5, size=num_rollouts).astype(np.float64)

    states = np.empty((num_rollouts, num_steps + 1, topology.num_nodes), dtype=np.uint8)
    for start in range(0, num_rollouts, chunk_size):
        end = min(start + chunk_size, num_rollouts)
        batch = end - start
        state = sample_initial_states(batch, topology.num_nodes, traj_rng)
        states[start:end, 0] = state
        tau_col = tau[start:end, None]
        beta_col = beta[start:end, None]
        stay_active_col = (1.0 - gamma[start:end])[:, None]
        for t in range(num_steps):
            m = topology.active_neighbors(state)
            f_prob = np.where(m >= tau_col, beta_col, 0.0)
            p_one = np.where(state == 0, f_prob, stay_active_col)
            state = (traj_rng.random((batch, topology.num_nodes)) < p_one).astype(
                np.uint8
            )
            states[start:end, t + 1] = state

    arrays = {
        "threshold_contagion_tau": tau,
        "threshold_contagion_beta": beta.astype(np.float32),
        "threshold_contagion_gamma": gamma.astype(np.float32),
    }
    return states, {}, arrays


def _simulate_aging_voter(
    topology: GraphTopology,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int,
    num_steps: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """11. Aging Voter model with internal node age tau_i(0) = 1 + b, p_attempt = b / tau_i."""
    b_values = param_rng.uniform(1.0, 5.0, size=num_rollouts).astype(np.float64)

    states = np.empty((num_rollouts, num_steps + 1, topology.num_nodes), dtype=np.uint8)
    inv_degrees = 1.0 / topology.degrees_f64[None, :]
    for start in range(0, num_rollouts, chunk_size):
        end = min(start + chunk_size, num_rollouts)
        batch = end - start
        state = sample_initial_states(batch, topology.num_nodes, traj_rng)
        states[start:end, 0] = state
        b_col = b_values[start:end, None]
        reset_age = 1.0 + b_col
        age = np.broadcast_to(reset_age, (batch, topology.num_nodes)).copy()
        for t in range(num_steps):
            attempt = traj_rng.random((batch, topology.num_nodes)) < (b_col / age)
            r = topology.active_neighbors(state) * inv_degrees
            copied = (traj_rng.random((batch, topology.num_nodes)) < r).astype(np.uint8)
            next_state = np.where(attempt, copied, state)
            changed = next_state != state
            age = np.where(changed, reset_age, age + 1.0)
            state = next_state
            states[start:end, t + 1] = state

    return states, {}, {"aging_voter_b": b_values.astype(np.float32)}


def _simulate_anti_voter(
    topology: GraphTopology,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int,
    num_steps: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """12. Asynchronous Anti-Voter model: N sequential micro-updates per step."""
    del param_rng
    num_nodes = topology.num_nodes
    states = np.empty((num_rollouts, num_steps + 1, num_nodes), dtype=np.uint8)
    for start in range(0, num_rollouts, chunk_size):
        end = min(start + chunk_size, num_rollouts)
        batch = end - start
        state = sample_initial_states(batch, num_nodes, traj_rng)
        states[start:end, 0] = state
        batch_idx = np.arange(batch, dtype=np.int32)
        for t in range(num_steps):
            # Pre-sample independent (i, neighbor j) draws; apply sequentially within each rollout.
            nodes_i = traj_rng.integers(0, num_nodes, size=(num_nodes, batch), dtype=np.int32)
            deg_i = topology.degrees[nodes_i]
            offsets = traj_rng.integers(0, deg_i, dtype=np.int32)
            nodes_j = topology.neighbor_indices[
                topology.neighbor_indptr[nodes_i] + offsets
            ]
            for micro in range(num_nodes):
                state[batch_idx, nodes_i[micro]] = 1 - state[batch_idx, nodes_j[micro]]
            states[start:end, t + 1] = state
    return states, {}, {}


def _simulate_prisoners_dilemma(
    topology: GraphTopology,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int,
    num_steps: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """13. Synchronous Network Prisoner's Dilemma: P_C = m_i, P_D = b * m_i, kappa = 0.1."""
    b_values = param_rng.uniform(1.05, 1.95, size=num_rollouts).astype(np.float64)
    inv_kappa = 10.0  # 1 / 0.1

    states = np.empty((num_rollouts, num_steps + 1, topology.num_nodes), dtype=np.uint8)
    row_starts = topology.neighbor_indptr[:-1][None, :]
    for start in range(0, num_rollouts, chunk_size):
        end = min(start + chunk_size, num_rollouts)
        batch = end - start
        state = sample_initial_states(batch, topology.num_nodes, traj_rng)
        states[start:end, 0] = state
        b_col = b_values[start:end, None]
        batch_rows = np.arange(batch, dtype=np.int32)[:, None]
        for t in range(num_steps):
            m = topology.active_neighbors(state).astype(np.float64)
            payoff = np.where(state == 1, m, b_col * m)
            offsets = traj_rng.integers(
                0,
                topology.degrees,
                size=(batch, topology.num_nodes),
                dtype=np.int32,
            )
            chosen_j = topology.neighbor_indices[row_starts + offsets]
            neighbor_payoff = payoff[batch_rows, chosen_j]
            neighbor_state = state[batch_rows, chosen_j]
            logits = np.clip((neighbor_payoff - payoff) * inv_kappa, -60.0, 60.0)
            p_adopt = 1.0 / (1.0 + np.exp(-logits))
            adopt = traj_rng.random((batch, topology.num_nodes)) < p_adopt
            state = np.where(adopt, neighbor_state, state)
            states[start:end, t + 1] = state

    return states, {"prisoners_dilemma_kappa": 0.1}, {
        "prisoners_dilemma_b": b_values.astype(np.float32),
    }


def _simulate_llna(
    topology: GraphTopology,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int,
    num_steps: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """14. Life-Like Network Automata (B2478/S25 and B1357/S2468)."""
    rule_ids = param_rng.integers(0, len(LLNA_RULES), size=num_rollouts, dtype=np.int32)
    states = np.empty((num_rollouts, num_steps + 1, topology.num_nodes), dtype=np.uint8)
    degrees_row = topology.degrees[None, :]
    for start in range(0, num_rollouts, chunk_size):
        end = min(start + chunk_size, num_rollouts)
        state = sample_initial_states(end - start, topology.num_nodes, traj_rng)
        states[start:end, 0] = state
        rule_col = rule_ids[start:end, None]
        for t in range(num_steps):
            m = topology.active_neighbors(state)
            # Exact integer bin q_i = min(floor(9 * m_i / k_i), 8) in int32.
            q = np.minimum((9 * m) // degrees_row, 8)
            born = (state == 0) & _LLNA_BIRTH_TABLE[rule_col, q]
            survived = (state == 1) & _LLNA_SURVIVAL_TABLE[rule_col, q]
            state = (born | survived).astype(np.uint8)
            states[start:end, t + 1] = state

    return states, {"llna_rules": list(LLNA_RULES)}, {
        "llna_rule_ids": rule_ids.astype(np.uint8),
    }


def _simulate_simple_exclusion(
    topology: GraphTopology,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int,
    num_steps: int,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """15. Asynchronous Simple Exclusion Process: N edge swap attempts per step."""
    del param_rng
    num_nodes = topology.num_nodes
    states = np.empty((num_rollouts, num_steps + 1, num_nodes), dtype=np.uint8)
    for start in range(0, num_rollouts, chunk_size):
        end = min(start + chunk_size, num_rollouts)
        batch = end - start
        state = sample_initial_states(batch, num_nodes, traj_rng)
        states[start:end, 0] = state
        batch_idx = np.arange(batch, dtype=np.int32)
        for t in range(num_steps):
            edge_idx = traj_rng.integers(
                0,
                topology.num_edges,
                size=(num_nodes, batch),
                dtype=np.int32,
            )
            do_swap = traj_rng.random((num_nodes, batch)) < 0.5
            u_all = topology.edges_u[edge_idx]
            v_all = topology.edges_v[edge_idx]
            for micro in range(num_nodes):
                swap_rows = batch_idx[do_swap[micro]]
                if swap_rows.size:
                    u = u_all[micro, swap_rows]
                    v = v_all[micro, swap_rows]
                    val_u = state[swap_rows, u].copy()
                    state[swap_rows, u] = state[swap_rows, v]
                    state[swap_rows, v] = val_u
            states[start:end, t + 1] = state
    return states, {}, {}


_SIMULATORS = {
    "threshold": _simulate_threshold,
    "voter": _simulate_voter,
    "sis": _simulate_sis,
    "ising": _simulate_ising,
    "majority_vote": _simulate_majority_vote,
    "kirman": _simulate_kirman,
    "language": _simulate_language,
    "watts_threshold": _simulate_watts_threshold,
    "limited_imitation": _simulate_limited_imitation,
    "threshold_contagion": _simulate_threshold_contagion,
    "aging_voter": _simulate_aging_voter,
    "anti_voter": _simulate_anti_voter,
    "prisoners_dilemma": _simulate_prisoners_dilemma,
    "llna": _simulate_llna,
    "simple_exclusion": _simulate_simple_exclusion,
}


def simulate_binary_dynamics(
    dynamics: str,
    topology: GraphTopology,
    *,
    param_rng: np.random.Generator,
    traj_rng: np.random.Generator,
    num_rollouts: int = NUM_ROLLOUTS,
    num_steps: int = NUM_STEPS,
    rollout_chunk_size: int | None = None,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """Simulate one binary dynamics system returning uint8 [R, T+1, N] states."""
    if dynamics not in _SIMULATORS:
        raise ValueError(f"unsupported binary dynamics: {dynamics!r}")
    if num_rollouts <= 0 or num_steps <= 0:
        raise ValueError("num_rollouts and num_steps must be positive")
    chunk_size = (
        _default_chunk_size(topology.num_nodes, num_rollouts)
        if rollout_chunk_size is None
        else int(rollout_chunk_size)
    )
    if chunk_size <= 0:
        raise ValueError("rollout_chunk_size must be positive")
    return _SIMULATORS[dynamics](
        topology,
        param_rng,
        traj_rng,
        num_rollouts,
        num_steps,
        chunk_size,
    )


def _seed_to_int(seed_seq: np.random.SeedSequence) -> int:
    """Derive one deterministic non-negative 31-bit integer seed for NetworkX/NumPy."""
    return int(seed_seq.generate_state(1, dtype=np.uint32)[0] % MAX_SEED)


def generate_binary_graph(
    *,
    graph_family: str,
    source_num_nodes: int,
    target_mean_degree: int,
    topology_seed_seq: np.random.SeedSequence,
    minimum_num_nodes: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate one LCC-filtered, randomly permuted base graph without global isomorphism checks."""
    if minimum_num_nodes < 2 or minimum_num_nodes > source_num_nodes:
        raise ValueError("minimum_num_nodes must satisfy 2 <= minimum <= source_num_nodes")

    attempt_rng = np.random.default_rng(topology_seed_seq)
    for attempt in range(1, MAX_GRAPH_GENERATION_ATTEMPTS + 1):
        graph_seed = int(attempt_rng.integers(0, MAX_SEED))
        source_adjacency, ba_attachment_edges, ws_probability = (
            generate_source_adjacency(
                graph_family,
                source_num_nodes,
                target_mean_degree,
                graph_seed,
            )
        )
        lcc_adjacency, lcc_source_nodes = extract_largest_connected_component(
            source_adjacency
        )
        if int(lcc_adjacency.shape[0]) < minimum_num_nodes:
            continue
        permutation_seed = int(attempt_rng.integers(0, MAX_SEED))
        adjacency, node_permutation = permute_adjacency(
            lcc_adjacency,
            permutation_seed,
        )
        statistics = final_graph_statistics(adjacency)
        graph_info = {
            "graph_family": graph_family,
            "source_num_nodes": int(source_num_nodes),
            "num_nodes": int(adjacency.shape[0]),
            "target_mean_degree": int(target_mean_degree),
            "actual_num_edges": int(statistics["actual_num_edges"]),
            "actual_mean_degree": float(statistics["actual_mean_degree"]),
            "edge_density": float(statistics["edge_density"]),
            "degree_variance": float(statistics["degree_variance"]),
            "maximum_degree": int(statistics["maximum_degree"]),
            "ba_attachment_edges": int(ba_attachment_edges),
            "ws_rewiring_probability": (
                None if np.isnan(ws_probability) else float(ws_probability)
            ),
            "graph_seed": graph_seed,
            "permutation_seed": permutation_seed,
            "graph_generation_attempt": attempt,
            "lcc_source_nodes": lcc_source_nodes,
            "node_permutation": node_permutation,
        }
        return adjacency, graph_info

    raise RuntimeError(
        f"failed to generate {graph_family} graph with LCC >= {minimum_num_nodes} "
        f"for source N={source_num_nodes}, k={target_mean_degree}"
    )


def generate_and_save_binary_graph(
    *,
    output_dir: Path,
    split: str,
    graph_id: str,
    graph_family: str,
    source_num_nodes: int,
    target_mean_degree: int,
    replicate_id: int,
    pair_id: int,
    topology_entropy: list[int],
    dynamics_param_entropies: list[list[int]],
    dynamics_traj_entropies: list[list[int]],
    minimum_num_nodes: int = 2,
    num_rollouts: int = NUM_ROLLOUTS,
    num_steps: int = NUM_STEPS,
    inference_rollouts: int | None = None,
    evaluation_rollouts: int | None = None,
) -> dict[str, Any]:
    """Generate one base graph plus all 15 binary dynamics and save to fixed paths."""
    if len(dynamics_param_entropies) != len(BINARY_DYNAMICS):
        raise ValueError("dynamics_param_entropies must match BINARY_DYNAMICS length")
    if len(dynamics_traj_entropies) != len(BINARY_DYNAMICS):
        raise ValueError("dynamics_traj_entropies must match BINARY_DYNAMICS length")

    topology_seq = np.random.SeedSequence(topology_entropy)
    adjacency, graph_info = generate_binary_graph(
        graph_family=graph_family,
        source_num_nodes=source_num_nodes,
        target_mean_degree=target_mean_degree,
        topology_seed_seq=topology_seq,
        minimum_num_nodes=minimum_num_nodes,
    )
    topology = GraphTopology.from_adjacency(adjacency)

    graph_dir = Path(output_dir) / split / graph_id
    graph_dir.mkdir(parents=True, exist_ok=True)
    np.save(graph_dir / "adjacency.npy", adjacency)

    lcc_source_nodes = graph_info.pop("lcc_source_nodes")
    node_permutation = graph_info.pop("node_permutation")

    dynamics_summaries: dict[str, Any] = {}
    dynamics_seed_records: dict[str, dict[str, int]] = {}
    param_arrays: dict[str, np.ndarray] = {
        "lcc_source_nodes": lcc_source_nodes,
        "node_permutation": node_permutation,
    }

    for dyn_index, dynamics in enumerate(BINARY_DYNAMICS):
        param_seq = np.random.SeedSequence(dynamics_param_entropies[dyn_index])
        traj_seq = np.random.SeedSequence(dynamics_traj_entropies[dyn_index])
        dynamics_seed_records[dynamics] = {
            "parameter_seed": _seed_to_int(param_seq),
            "trajectory_seed": _seed_to_int(traj_seq),
        }
        states, summary, arrays = simulate_binary_dynamics(
            dynamics,
            topology,
            param_rng=np.random.default_rng(param_seq),
            traj_rng=np.random.default_rng(traj_seq),
            num_rollouts=num_rollouts,
            num_steps=num_steps,
        )
        np.save(graph_dir / f"{dynamics}.npy", states)
        if summary:
            dynamics_summaries[dynamics] = summary
        param_arrays.update(arrays)

    np.savez(graph_dir / "params.npz", **param_arrays)

    metadata: dict[str, Any] = {
        "graph_id": graph_id,
        "split": split,
        "replicate_id": int(replicate_id),
        "pair_id": int(pair_id),
        **graph_info,
        "num_rollouts": int(num_rollouts),
        "num_steps": int(num_steps),
        "dynamics": list(BINARY_DYNAMICS),
        "dynamics_seeds": dynamics_seed_records,
        "dynamics_parameters": dynamics_summaries,
    }
    if inference_rollouts is not None and evaluation_rollouts is not None:
        metadata["inference_rollouts"] = int(inference_rollouts)
        metadata["evaluation_rollouts"] = int(evaluation_rollouts)

    with (graph_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False, allow_nan=False)

    manifest_record: dict[str, Any] = {
        "graph_id": graph_id,
        "split": split,
        "graph_dir": f"{split}/{graph_id}",
        "graph_family": graph_family,
        "source_num_nodes": int(source_num_nodes),
        "num_nodes": int(graph_info["num_nodes"]),
        "target_mean_degree": int(target_mean_degree),
        "actual_num_edges": int(graph_info["actual_num_edges"]),
        "actual_mean_degree": float(graph_info["actual_mean_degree"]),
        "edge_density": float(graph_info["edge_density"]),
        "maximum_degree": int(graph_info["maximum_degree"]),
        "replicate_id": int(replicate_id),
        "pair_id": int(pair_id),
        "num_rollouts": int(num_rollouts),
        "num_steps": int(num_steps),
    }
    if inference_rollouts is not None and evaluation_rollouts is not None:
        manifest_record["inference_rollouts"] = int(inference_rollouts)
        manifest_record["evaluation_rollouts"] = int(evaluation_rollouts)
    return manifest_record
