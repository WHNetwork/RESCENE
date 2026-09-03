"""Batched coupled map lattice dynamics on a fixed RESCENE graph."""

from __future__ import annotations

import numpy as np
from scipy import sparse


CML_LAMBDA = 3.5
CML_COUPLING = 0.2


def simulate_cml(
    adjacency: np.ndarray,
    num_rollouts: int,
    num_steps: int,
    trajectory_seed: int,
) -> np.ndarray:
    """Simulate independent CML rollouts with synchronous map updates."""
    num_nodes = int(adjacency.shape[0])
    adjacency_csr = sparse.csr_matrix(adjacency, dtype=np.float64)
    degrees = np.asarray(adjacency_csr.sum(axis=1)).reshape(num_nodes)
    if np.any(degrees <= 0.0):
        raise ValueError("CML requires every node to have positive degree")
    rng = np.random.default_rng(trajectory_seed)
    state = rng.uniform(0.0, 1.0, size=(num_rollouts, num_nodes))
    states = np.empty(
        (num_rollouts, num_steps + 1, num_nodes, 1),
        dtype=np.float32,
    )
    states[:, 0, :, 0] = state
    for observation_index in range(1, num_steps + 1):
        mapped = CML_LAMBDA * state * (1.0 - state)
        neighbor_mean = (adjacency_csr @ mapped.T).T / degrees[None, :]
        state = (1.0 - CML_COUPLING) * mapped + CML_COUPLING * neighbor_mean
        if not np.all(np.isfinite(state)):
            raise FloatingPointError("CML update produced NaN or Inf")
        states[:, observation_index, :, 0] = state
    return states
