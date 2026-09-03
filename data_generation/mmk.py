"""Batched Michaelis-Menten kinetics on a fixed RESCENE graph."""

from __future__ import annotations

import numpy as np
from scipy import sparse


MMK_INTERNAL_DT = 0.05
MMK_OBSERVATION_DT = 1.0
MMK_MICROSTEPS_PER_OBSERVATION = int(
    round(MMK_OBSERVATION_DT / MMK_INTERNAL_DT)
)

if not np.isclose(
    MMK_MICROSTEPS_PER_OBSERVATION * MMK_INTERNAL_DT,
    MMK_OBSERVATION_DT,
):
    raise ValueError("MMK observation dt must contain an integer number of steps")


def simulate_mmk(
    adjacency: np.ndarray,
    num_rollouts: int,
    num_steps: int,
    trajectory_seed: int,
) -> np.ndarray:
    """Simulate independent MMK rollouts with fixed-step vectorized RK4."""
    num_nodes = int(adjacency.shape[0])
    adjacency_csr = sparse.csr_matrix(adjacency, dtype=np.float64)
    degrees = np.asarray(adjacency_csr.sum(axis=1)).reshape(num_nodes)
    if np.any(degrees <= 0.0):
        raise ValueError("MMK requires every node to have positive degree")
    rng = np.random.default_rng(trajectory_seed)
    state = rng.uniform(1.0, 2.0, size=(num_rollouts, num_nodes))
    states = np.empty(
        (num_rollouts, num_steps + 1, num_nodes, 1),
        dtype=np.float32,
    )
    states[:, 0, :, 0] = state

    def derivative(value: np.ndarray) -> np.ndarray:
        response = value / (1.0 + value)
        neighbor_response = (adjacency_csr @ response.T).T
        return -value + neighbor_response / degrees[None, :]

    dt = MMK_INTERNAL_DT
    for observation_index in range(1, num_steps + 1):
        for _ in range(MMK_MICROSTEPS_PER_OBSERVATION):
            k1 = derivative(state)
            k2 = derivative(state + 0.5 * dt * k1)
            k3 = derivative(state + 0.5 * dt * k2)
            k4 = derivative(state + dt * k3)
            state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not np.all(np.isfinite(state)):
                raise FloatingPointError("MMK integration produced NaN or Inf")
        states[:, observation_index, :, 0] = state
    return states
