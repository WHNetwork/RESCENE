"""Batched Kuramoto dynamics on a fixed RESCENE graph."""

from __future__ import annotations

import numpy as np
from scipy import sparse


KURAMOTO_COUPLING = 0.2
KURAMOTO_FREQUENCY_MIN = -np.pi / 2.0
KURAMOTO_FREQUENCY_MAX = np.pi / 2.0
KURAMOTO_INTERNAL_DT = 0.01
KURAMOTO_MICROSTEPS_PER_OBSERVATION = 10
KURAMOTO_OBSERVATION_DT = (
    KURAMOTO_INTERNAL_DT * KURAMOTO_MICROSTEPS_PER_OBSERVATION
)
KURAMOTO_OBSERVABLE = "sin_phase"


def simulate_kuramoto(
    adjacency: np.ndarray,
    num_rollouts: int,
    num_steps: int,
    parameter_seed: int,
    trajectory_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate initial-phase rollouts sharing one intrinsic-frequency vector."""
    num_nodes = int(adjacency.shape[0])
    adjacency_csr = sparse.csr_matrix(adjacency, dtype=np.float64)
    parameter_rng = np.random.default_rng(parameter_seed)
    frequencies = parameter_rng.uniform(
        KURAMOTO_FREQUENCY_MIN,
        KURAMOTO_FREQUENCY_MAX,
        size=num_nodes,
    ).astype(np.float64)
    trajectory_rng = np.random.default_rng(trajectory_seed)
    theta = trajectory_rng.uniform(
        -np.pi,
        np.pi,
        size=(num_rollouts, num_nodes),
    )
    states = np.empty(
        (num_rollouts, num_steps + 1, num_nodes, 1),
        dtype=np.float32,
    )
    states[:, 0, :, 0] = np.sin(theta)

    def derivative(phase: np.ndarray) -> np.ndarray:
        sin_phase = np.sin(phase)
        cos_phase = np.cos(phase)
        neighbor_sin = (adjacency_csr @ sin_phase.T).T
        neighbor_cos = (adjacency_csr @ cos_phase.T).T
        coupling_sum = cos_phase * neighbor_sin - sin_phase * neighbor_cos
        return frequencies[None, :] + KURAMOTO_COUPLING * coupling_sum

    dt = KURAMOTO_INTERNAL_DT
    for observation_index in range(1, num_steps + 1):
        for _ in range(KURAMOTO_MICROSTEPS_PER_OBSERVATION):
            k1 = derivative(theta)
            k2 = derivative(theta + 0.5 * dt * k1)
            k3 = derivative(theta + 0.5 * dt * k2)
            k4 = derivative(theta + dt * k3)
            theta += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not np.all(np.isfinite(theta)):
                raise FloatingPointError(
                    "Kuramoto integration produced NaN or Inf"
                )
        states[:, observation_index, :, 0] = np.sin(theta)
    return states, frequencies
