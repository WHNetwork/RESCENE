"""Batched continuous spring dynamics on a fixed RESCENE graph."""

from __future__ import annotations

import numpy as np
from scipy import sparse


SPRING_BOX_SIZE = 5.0
SPRING_LOC_STD = 0.5
SPRING_VEL_NORM = 0.5
SPRING_INTERACTION_STRENGTH = 0.1
SPRING_NOISE_VAR = 0.0
SPRING_INTERNAL_DT = 0.001
SPRING_MAX_FORCE = SPRING_INTERACTION_STRENGTH / SPRING_INTERNAL_DT
SPRING_MICROSTEPS_PER_OBSERVATION = 100
SPRING_OBSERVATION_DT = (
    SPRING_INTERNAL_DT * SPRING_MICROSTEPS_PER_OBSERVATION
)


def _reflect_box(
    location: np.ndarray,
    velocity: np.ndarray,
) -> None:
    if np.any(location >= SPRING_BOX_SIZE * 3.0) or np.any(
        location <= -SPRING_BOX_SIZE * 3.0
    ):
        raise FloatingPointError("spring location exceeded the reflection range")
    over = location > SPRING_BOX_SIZE
    location[over] = 2.0 * SPRING_BOX_SIZE - location[over]
    velocity[over] = -np.abs(velocity[over])
    under = location < -SPRING_BOX_SIZE
    location[under] = -2.0 * SPRING_BOX_SIZE - location[under]
    velocity[under] = np.abs(velocity[under])
    if np.any(np.abs(location) > SPRING_BOX_SIZE):
        raise FloatingPointError("spring box reflection failed")


def simulate_spring(
    adjacency: np.ndarray,
    num_rollouts: int,
    num_steps: int,
    trajectory_seed: int,
) -> np.ndarray:
    """Simulate independent rollouts with synchronous sparse spring forces."""
    num_nodes = int(adjacency.shape[0])
    adjacency_csr = sparse.csr_matrix(adjacency, dtype=np.float64)
    degrees = np.asarray(adjacency_csr.sum(axis=1)).reshape(num_nodes)
    rng = np.random.default_rng(trajectory_seed)
    location = rng.normal(
        0.0,
        SPRING_LOC_STD,
        size=(num_rollouts, num_nodes, 2),
    )
    velocity = rng.normal(size=(num_rollouts, num_nodes, 2))
    velocity_norm = np.linalg.norm(velocity, axis=-1, keepdims=True)
    if np.any(velocity_norm == 0.0):
        raise FloatingPointError("spring sampled a zero velocity direction")
    velocity *= SPRING_VEL_NORM / velocity_norm
    _reflect_box(location, velocity)

    states = np.empty(
        (num_rollouts, num_steps + 1, num_nodes, 4),
        dtype=np.float32,
    )
    states[:, 0] = np.concatenate((location, velocity), axis=-1)

    def force(position: np.ndarray) -> np.ndarray:
        flat_position = position.transpose(1, 0, 2).reshape(num_nodes, -1)
        laplacian_position = (
            degrees[:, None] * flat_position - adjacency_csr @ flat_position
        )
        force_value = (
            -SPRING_INTERACTION_STRENGTH
            * laplacian_position.reshape(num_nodes, num_rollouts, 2).transpose(
                1,
                0,
                2,
            )
        )
        return np.clip(force_value, -SPRING_MAX_FORCE, SPRING_MAX_FORCE)

    velocity += SPRING_INTERNAL_DT * force(location)
    for observation_index in range(1, num_steps + 1):
        for _ in range(SPRING_MICROSTEPS_PER_OBSERVATION):
            location += SPRING_INTERNAL_DT * velocity
            _reflect_box(location, velocity)
            velocity += SPRING_INTERNAL_DT * force(location)
        states[:, observation_index] = np.concatenate(
            (location, velocity),
            axis=-1,
        )
    if SPRING_NOISE_VAR != 0.0:
        states += rng.normal(0.0, SPRING_NOISE_VAR, size=states.shape).astype(
            np.float32
        )
    return states
