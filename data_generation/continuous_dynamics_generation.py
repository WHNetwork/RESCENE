"""Continuous support/query rollout generation shared by new datasets."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.cml import CML_COUPLING, CML_LAMBDA, simulate_cml
from data_generation.kuramoto import (
    KURAMOTO_COUPLING,
    KURAMOTO_FREQUENCY_MAX,
    KURAMOTO_FREQUENCY_MIN,
    KURAMOTO_INTERNAL_DT,
    KURAMOTO_MICROSTEPS_PER_OBSERVATION,
    KURAMOTO_OBSERVABLE,
    KURAMOTO_OBSERVATION_DT,
    simulate_kuramoto,
)
from data_generation.mmk import (
    MMK_INTERNAL_DT,
    MMK_OBSERVATION_DT,
    simulate_mmk,
)
from data_generation.spring import (
    SPRING_BOX_SIZE,
    SPRING_INTERACTION_STRENGTH,
    SPRING_INTERNAL_DT,
    SPRING_LOC_STD,
    SPRING_MICROSTEPS_PER_OBSERVATION,
    SPRING_NOISE_VAR,
    SPRING_OBSERVATION_DT,
    SPRING_VEL_NORM,
    simulate_spring,
)


NUM_STEPS = 10
SUPPORT_OBSERVATIONS = 1000
QUERY_OBSERVATIONS = 1000
SUPPORT_ROLLOUTS = 100
QUERY_ROLLOUTS = 100
TOTAL_ROLLOUTS = SUPPORT_ROLLOUTS + QUERY_ROLLOUTS
MAX_SEED = np.iinfo(np.int64).max

if SUPPORT_ROLLOUTS * NUM_STEPS != SUPPORT_OBSERVATIONS:
    raise ValueError("support observations must be 100 rollouts x 10 transitions")
if QUERY_ROLLOUTS * NUM_STEPS != QUERY_OBSERVATIONS:
    raise ValueError("query observations must be 100 rollouts x 10 transitions")


def generate_continuous_dynamics_data(
    adjacency: np.ndarray,
    *,
    spring_trajectory_seed: int,
    mmk_trajectory_seed: int,
    kuramoto_parameter_seed: int,
    kuramoto_trajectory_seed: int,
    cml_trajectory_seed: int,
) -> dict[str, Any]:
    """Generate 100 independent support and 100 independent query rollouts."""
    seeds = (
        spring_trajectory_seed,
        mmk_trajectory_seed,
        kuramoto_parameter_seed,
        kuramoto_trajectory_seed,
        cml_trajectory_seed,
    )
    if any(not isinstance(seed, (int, np.integer)) or seed < 0 for seed in seeds):
        raise ValueError("all continuous dynamics seeds must be non-negative")
    if len({int(seed) for seed in seeds}) != len(seeds):
        raise ValueError("continuous dynamics seeds must be distinct within a sample")

    spring_states = simulate_spring(
        adjacency,
        TOTAL_ROLLOUTS,
        NUM_STEPS,
        spring_trajectory_seed,
    )
    mmk_states = simulate_mmk(
        adjacency,
        TOTAL_ROLLOUTS,
        NUM_STEPS,
        mmk_trajectory_seed,
    )
    kuramoto_states, kuramoto_frequencies = simulate_kuramoto(
        adjacency,
        TOTAL_ROLLOUTS,
        NUM_STEPS,
        kuramoto_parameter_seed,
        kuramoto_trajectory_seed,
    )
    cml_states = simulate_cml(
        adjacency,
        TOTAL_ROLLOUTS,
        NUM_STEPS,
        cml_trajectory_seed,
    )
    support_indices = np.arange(0, SUPPORT_ROLLOUTS, dtype=np.int64)
    query_indices = np.arange(
        SUPPORT_ROLLOUTS,
        TOTAL_ROLLOUTS,
        dtype=np.int64,
    )
    return {
        "num_steps": np.int64(NUM_STEPS),
        "spring_states": spring_states,
        "spring_trajectory_seed": np.int64(spring_trajectory_seed),
        "spring_support_indices": support_indices.copy(),
        "spring_query_indices": query_indices.copy(),
        "spring_internal_dt": np.float64(SPRING_INTERNAL_DT),
        "spring_microsteps_per_observation": np.int64(
            SPRING_MICROSTEPS_PER_OBSERVATION
        ),
        "spring_observation_dt": np.float64(SPRING_OBSERVATION_DT),
        "spring_interaction_strength": np.float64(
            SPRING_INTERACTION_STRENGTH
        ),
        "spring_box_size": np.float64(SPRING_BOX_SIZE),
        "spring_loc_std": np.float64(SPRING_LOC_STD),
        "spring_vel_norm": np.float64(SPRING_VEL_NORM),
        "spring_noise_var": np.float64(SPRING_NOISE_VAR),
        "mmk_states": mmk_states,
        "mmk_trajectory_seed": np.int64(mmk_trajectory_seed),
        "mmk_support_indices": support_indices.copy(),
        "mmk_query_indices": query_indices.copy(),
        "mmk_internal_dt": np.float64(MMK_INTERNAL_DT),
        "mmk_observation_dt": np.float64(MMK_OBSERVATION_DT),
        "kuramoto_states": kuramoto_states,
        "kuramoto_frequencies": kuramoto_frequencies,
        "kuramoto_parameter_seed": np.int64(kuramoto_parameter_seed),
        "kuramoto_trajectory_seed": np.int64(kuramoto_trajectory_seed),
        "kuramoto_support_indices": support_indices.copy(),
        "kuramoto_query_indices": query_indices.copy(),
        "kuramoto_coupling": np.float64(KURAMOTO_COUPLING),
        "kuramoto_frequency_min": np.float64(KURAMOTO_FREQUENCY_MIN),
        "kuramoto_frequency_max": np.float64(KURAMOTO_FREQUENCY_MAX),
        "kuramoto_internal_dt": np.float64(KURAMOTO_INTERNAL_DT),
        "kuramoto_microsteps_per_observation": np.int64(
            KURAMOTO_MICROSTEPS_PER_OBSERVATION
        ),
        "kuramoto_observation_dt": np.float64(KURAMOTO_OBSERVATION_DT),
        "kuramoto_observable": np.str_(KURAMOTO_OBSERVABLE),
        "cml_states": cml_states,
        "cml_trajectory_seed": np.int64(cml_trajectory_seed),
        "cml_support_indices": support_indices.copy(),
        "cml_query_indices": query_indices.copy(),
        "cml_lambda": np.float64(CML_LAMBDA),
        "cml_coupling": np.float64(CML_COUPLING),
    }


def _validate_indices(data: dict[str, Any], dynamics: str) -> None:
    support = np.asarray(data[f"{dynamics}_support_indices"])
    query = np.asarray(data[f"{dynamics}_query_indices"])
    if support.dtype != np.int64 or query.dtype != np.int64:
        raise ValueError(f"{dynamics} support/query indices must be int64")
    if support.ndim != 1 or query.ndim != 1:
        raise ValueError(f"{dynamics} support/query indices must be 1D")
    if support.size != SUPPORT_ROLLOUTS or query.size != QUERY_ROLLOUTS:
        raise ValueError(f"{dynamics} must have 100 support and query rollouts")
    if np.intersect1d(support, query).size:
        raise ValueError(f"{dynamics} support/query indices must be disjoint")
    if np.any(support < 0) or np.any(query < 0):
        raise ValueError(f"{dynamics} support/query indices must be non-negative")
    if np.any(support >= TOTAL_ROLLOUTS) or np.any(query >= TOTAL_ROLLOUTS):
        raise ValueError(f"{dynamics} support/query index is out of range")


def validate_continuous_dynamics_sample(
    data: dict[str, Any],
    adjacency: np.ndarray,
) -> None:
    """Validate continuous rollout fields before an NPZ is saved."""
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square")
    num_nodes = int(adjacency.shape[0])
    num_steps = np.asarray(data["num_steps"])
    if (
        num_steps.dtype != np.int64
        or num_steps.shape != ()
        or int(num_steps) != NUM_STEPS
    ):
        raise ValueError("num_steps must be scalar int64 equal to 10")

    channels = {"spring": 4, "mmk": 1, "kuramoto": 1, "cml": 1}
    for dynamics, channel_count in channels.items():
        states = np.asarray(data[f"{dynamics}_states"])
        expected_shape = (
            TOTAL_ROLLOUTS,
            NUM_STEPS + 1,
            num_nodes,
            channel_count,
        )
        if states.dtype != np.float32 or states.shape != expected_shape:
            raise ValueError(
                f"{dynamics}_states must be float32 with shape {expected_shape}"
            )
        if not np.all(np.isfinite(states)):
            raise ValueError(f"{dynamics}_states must be finite")
        _validate_indices(data, dynamics)

    cml_states = np.asarray(data["cml_states"])
    if np.any(cml_states < -1.0e-6) or np.any(cml_states > 1.0 + 1.0e-6):
        raise ValueError("cml_states are outside the expected logistic-map range")
    kuramoto_states = np.asarray(data["kuramoto_states"])
    if np.any(kuramoto_states < -1.0 - 1.0e-6) or np.any(
        kuramoto_states > 1.0 + 1.0e-6
    ):
        raise ValueError("kuramoto_states must lie in [-1, 1]")
    frequencies = np.asarray(data["kuramoto_frequencies"])
    if frequencies.dtype != np.float64 or frequencies.shape != (num_nodes,):
        raise ValueError("kuramoto_frequencies must be float64 with shape [N]")
    if not np.all(np.isfinite(frequencies)):
        raise ValueError("kuramoto_frequencies must be finite")
    if np.any(frequencies < KURAMOTO_FREQUENCY_MIN) or np.any(
        frequencies > KURAMOTO_FREQUENCY_MAX
    ):
        raise ValueError("kuramoto_frequencies are outside the configured range")

    for field in (
        "spring_trajectory_seed",
        "mmk_trajectory_seed",
        "kuramoto_parameter_seed",
        "kuramoto_trajectory_seed",
        "cml_trajectory_seed",
    ):
        seed = np.asarray(data[field])
        if seed.dtype != np.int64 or seed.shape != () or int(seed) < 0:
            raise ValueError(f"{field} must be a non-negative scalar int64")
    for value in data.values():
        if np.asarray(value).dtype == object:
            raise ValueError("object arrays are not allowed")
