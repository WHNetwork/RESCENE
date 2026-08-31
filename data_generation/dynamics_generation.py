"""Discrete support/query rollout generation shared by new datasets."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from data_generation.ising import simulate_ising
from data_generation.sis import simulate_sis
from data_generation.threshold import simulate_threshold
from data_generation.voter import simulate_voter


NUM_STEPS = 10
SUPPORT_OBSERVATIONS = 1000
QUERY_OBSERVATIONS = 1000
SUPPORT_ROLLOUTS = 100
QUERY_ROLLOUTS = 100
MAX_SEED = np.iinfo(np.int32).max

THRESHOLD_CONDITIONS = 3
THRESHOLD_MIN = 0.3
THRESHOLD_MAX = 0.7
THRESHOLD_SUPPORT_PER_CONDITION = math.ceil(
    SUPPORT_ROLLOUTS / THRESHOLD_CONDITIONS
)
THRESHOLD_QUERY_PER_CONDITION = math.ceil(
    QUERY_ROLLOUTS / THRESHOLD_CONDITIONS
)
THRESHOLD_ROLLOUTS_PER_CONDITION = (
    THRESHOLD_SUPPORT_PER_CONDITION + THRESHOLD_QUERY_PER_CONDITION
)

VOTER_ROLLOUTS = SUPPORT_ROLLOUTS + QUERY_ROLLOUTS

SIS_RECOVERY_PROBABILITY = 0.5
SIS_CONDITIONS = 6
SIS_NORMALIZED_RHOS = (0.8, 1.0, 1.3)
SIS_INDEPENDENT_BETAS = (0.05, 0.15, 0.30)
SIS_SUPPORT_PER_CONDITION = math.ceil(SUPPORT_ROLLOUTS / SIS_CONDITIONS)
SIS_QUERY_PER_CONDITION = math.ceil(QUERY_ROLLOUTS / SIS_CONDITIONS)
SIS_ROLLOUTS_PER_CONDITION = (
    SIS_SUPPORT_PER_CONDITION + SIS_QUERY_PER_CONDITION
)

ISING_CONDITIONS = 6
ISING_INTERACTION_SCALE_MIN = 0.5
ISING_INTERACTION_SCALE_MAX = 2.0
ISING_INDEPENDENT_COUPLING_MIN = 0.02
ISING_INDEPENDENT_COUPLING_MAX = 0.30
ISING_TEMPERATURE_MIN = 0.5
ISING_TEMPERATURE_MAX = 2.0
ISING_EXTERNAL_FIELD_MIN = -0.5
ISING_EXTERNAL_FIELD_MAX = 0.5
ISING_SUPPORT_PER_CONDITION = math.ceil(SUPPORT_ROLLOUTS / ISING_CONDITIONS)
ISING_QUERY_PER_CONDITION = math.ceil(QUERY_ROLLOUTS / ISING_CONDITIONS)
ISING_ROLLOUTS_PER_CONDITION = (
    ISING_SUPPORT_PER_CONDITION + ISING_QUERY_PER_CONDITION
)

if SUPPORT_ROLLOUTS * NUM_STEPS != SUPPORT_OBSERVATIONS:
    raise ValueError("support observations must be 100 rollouts x 10 transitions")
if QUERY_ROLLOUTS * NUM_STEPS != QUERY_OBSERVATIONS:
    raise ValueError("query observations must be 100 rollouts x 10 transitions")


def sample_initial_state(num_nodes: int, seed: int) -> np.ndarray:
    """Sample a binary state with between 1 and N-1 active nodes."""
    if not isinstance(num_nodes, int) or num_nodes < 2:
        raise ValueError("num_nodes must be an integer of at least 2")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    rng = np.random.default_rng(seed)
    num_active = int(rng.integers(1, num_nodes))
    active_nodes = rng.choice(num_nodes, size=num_active, replace=False)
    state = np.zeros(num_nodes, dtype=np.uint8)
    state[active_nodes] = 1
    return state


def _unique_seed(rng: np.random.Generator, used_seeds: set[int]) -> int:
    while True:
        seed = int(rng.integers(0, MAX_SEED))
        if seed not in used_seeds:
            used_seeds.add(seed)
            return seed


def _seed_pair(
    rng: np.random.Generator,
    used_seeds: set[int],
) -> tuple[int, int]:
    return (
        _unique_seed(rng, used_seeds),
        _unique_seed(rng, used_seeds),
    )


def generate_dynamics_data(
    adjacency: np.ndarray,
    *,
    threshold_parameter_seed: int,
    ising_parameter_seed: int,
    threshold_trajectory_seed: int,
    voter_trajectory_seed: int,
    sis_trajectory_seed: int,
    ising_trajectory_seed: int,
) -> dict[str, Any]:
    """Generate independent support/query pools for all four dynamics."""
    num_nodes = int(adjacency.shape[0])
    degrees = adjacency.sum(axis=1).astype(np.float64)
    mean_degree = float(np.mean(degrees))
    second_degree_moment = float(np.mean(degrees ** 2))
    seed_values = (
        threshold_parameter_seed,
        ising_parameter_seed,
        threshold_trajectory_seed,
        voter_trajectory_seed,
        sis_trajectory_seed,
        ising_trajectory_seed,
    )
    if any(not isinstance(seed, int) or seed < 0 for seed in seed_values):
        raise ValueError("all parameter and trajectory seeds must be non-negative")

    threshold_parameter_rng = np.random.default_rng(threshold_parameter_seed)
    threshold_values = threshold_parameter_rng.uniform(
        THRESHOLD_MIN,
        THRESHOLD_MAX,
        size=THRESHOLD_CONDITIONS,
    ).astype(np.float64)
    threshold_states = np.empty(
        (
            THRESHOLD_CONDITIONS,
            THRESHOLD_ROLLOUTS_PER_CONDITION,
            NUM_STEPS + 1,
            num_nodes,
        ),
        dtype=np.uint8,
    )
    threshold_initial_state_seeds = np.empty(
        (THRESHOLD_CONDITIONS, THRESHOLD_ROLLOUTS_PER_CONDITION),
        dtype=np.int64,
    )
    threshold_trajectory_rng = np.random.default_rng(threshold_trajectory_seed)
    threshold_used_seeds: set[int] = set()
    for condition_index in range(THRESHOLD_CONDITIONS):
        for rollout_index in range(THRESHOLD_ROLLOUTS_PER_CONDITION):
            initial_seed = _unique_seed(
                threshold_trajectory_rng,
                threshold_used_seeds,
            )
            threshold_initial_state_seeds[condition_index, rollout_index] = (
                initial_seed
            )
            threshold_states[condition_index, rollout_index] = simulate_threshold(
                adjacency,
                sample_initial_state(num_nodes, initial_seed),
                NUM_STEPS,
                float(threshold_values[condition_index]),
            )

    voter_states = np.empty(
        (VOTER_ROLLOUTS, NUM_STEPS + 1, num_nodes),
        dtype=np.uint8,
    )
    voter_initial_state_seeds = np.empty(VOTER_ROLLOUTS, dtype=np.int64)
    voter_dynamics_seeds = np.empty(VOTER_ROLLOUTS, dtype=np.int64)
    voter_trajectory_rng = np.random.default_rng(voter_trajectory_seed)
    voter_used_seeds: set[int] = set()
    for rollout_index in range(VOTER_ROLLOUTS):
        initial_seed, dynamics_seed = _seed_pair(
            voter_trajectory_rng,
            voter_used_seeds,
        )
        voter_initial_state_seeds[rollout_index] = initial_seed
        voter_dynamics_seeds[rollout_index] = dynamics_seed
        voter_states[rollout_index] = simulate_voter(
            adjacency,
            sample_initial_state(num_nodes, initial_seed),
            NUM_STEPS,
            dynamics_seed,
        )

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
        (
            "normalized",
            "normalized",
            "normalized",
            "independent",
            "independent",
            "independent",
        ),
        dtype="<U11",
    )
    sis_states = np.empty(
        (
            SIS_CONDITIONS,
            SIS_ROLLOUTS_PER_CONDITION,
            NUM_STEPS + 1,
            num_nodes,
        ),
        dtype=np.uint8,
    )
    sis_initial_state_seeds = np.empty(
        (SIS_CONDITIONS, SIS_ROLLOUTS_PER_CONDITION),
        dtype=np.int64,
    )
    sis_dynamics_seeds = np.empty(
        (SIS_CONDITIONS, SIS_ROLLOUTS_PER_CONDITION),
        dtype=np.int64,
    )
    sis_trajectory_rng = np.random.default_rng(sis_trajectory_seed)
    sis_used_seeds: set[int] = set()
    for condition_index in range(SIS_CONDITIONS):
        for rollout_index in range(SIS_ROLLOUTS_PER_CONDITION):
            initial_seed, dynamics_seed = _seed_pair(
                sis_trajectory_rng,
                sis_used_seeds,
            )
            sis_initial_state_seeds[condition_index, rollout_index] = initial_seed
            sis_dynamics_seeds[condition_index, rollout_index] = dynamics_seed
            sis_states[condition_index, rollout_index] = simulate_sis(
                adjacency,
                sample_initial_state(num_nodes, initial_seed),
                NUM_STEPS,
                float(sis_infection_probabilities[condition_index]),
                SIS_RECOVERY_PROBABILITY,
                dynamics_seed,
            )

    ising_parameter_rng = np.random.default_rng(ising_parameter_seed)
    ising_interaction_scales = np.full(
        ISING_CONDITIONS,
        np.nan,
        dtype=np.float64,
    )
    ising_interaction_scales[:3] = ising_parameter_rng.uniform(
        ISING_INTERACTION_SCALE_MIN,
        ISING_INTERACTION_SCALE_MAX,
        size=3,
    )
    ising_coupling_strengths = np.empty(ISING_CONDITIONS, dtype=np.float64)
    ising_coupling_strengths[:3] = ising_interaction_scales[:3] / mean_degree
    ising_coupling_strengths[3:] = ising_parameter_rng.uniform(
        ISING_INDEPENDENT_COUPLING_MIN,
        ISING_INDEPENDENT_COUPLING_MAX,
        size=3,
    )
    ising_temperatures = ising_parameter_rng.uniform(
        ISING_TEMPERATURE_MIN,
        ISING_TEMPERATURE_MAX,
        size=ISING_CONDITIONS,
    ).astype(np.float64)
    ising_external_fields = ising_parameter_rng.uniform(
        ISING_EXTERNAL_FIELD_MIN,
        ISING_EXTERNAL_FIELD_MAX,
        size=ISING_CONDITIONS,
    ).astype(np.float64)
    ising_parameter_protocol = np.asarray(
        (
            "normalized",
            "normalized",
            "normalized",
            "independent",
            "independent",
            "independent",
        ),
        dtype="<U11",
    )
    ising_states = np.empty(
        (
            ISING_CONDITIONS,
            ISING_ROLLOUTS_PER_CONDITION,
            NUM_STEPS + 1,
            num_nodes,
        ),
        dtype=np.uint8,
    )
    ising_initial_state_seeds = np.empty(
        (ISING_CONDITIONS, ISING_ROLLOUTS_PER_CONDITION),
        dtype=np.int64,
    )
    ising_dynamics_seeds = np.empty(
        (ISING_CONDITIONS, ISING_ROLLOUTS_PER_CONDITION),
        dtype=np.int64,
    )
    ising_trajectory_rng = np.random.default_rng(ising_trajectory_seed)
    ising_used_seeds: set[int] = set()
    for condition_index in range(ISING_CONDITIONS):
        for rollout_index in range(ISING_ROLLOUTS_PER_CONDITION):
            initial_seed, dynamics_seed = _seed_pair(
                ising_trajectory_rng,
                ising_used_seeds,
            )
            ising_initial_state_seeds[condition_index, rollout_index] = initial_seed
            ising_dynamics_seeds[condition_index, rollout_index] = dynamics_seed
            ising_states[condition_index, rollout_index] = simulate_ising(
                adjacency,
                sample_initial_state(num_nodes, initial_seed),
                NUM_STEPS,
                float(ising_coupling_strengths[condition_index]),
                float(ising_temperatures[condition_index]),
                float(ising_external_fields[condition_index]),
                dynamics_seed,
            )

    return {
        "num_steps": np.int64(NUM_STEPS),
        "threshold_parameter_seed": np.int64(threshold_parameter_seed),
        "threshold_trajectory_seed": np.int64(threshold_trajectory_seed),
        "threshold_values": threshold_values,
        "threshold_states": threshold_states,
        "threshold_initial_state_seeds": threshold_initial_state_seeds,
        "threshold_support_indices": np.arange(
            0,
            THRESHOLD_SUPPORT_PER_CONDITION,
            dtype=np.int64,
        ),
        "threshold_query_indices": np.arange(
            THRESHOLD_SUPPORT_PER_CONDITION,
            THRESHOLD_ROLLOUTS_PER_CONDITION,
            dtype=np.int64,
        ),
        "voter_parameter_seed": np.int64(-1),
        "voter_trajectory_seed": np.int64(voter_trajectory_seed),
        "voter_states": voter_states,
        "voter_initial_state_seeds": voter_initial_state_seeds,
        "voter_dynamics_seeds": voter_dynamics_seeds,
        "voter_support_indices": np.arange(
            0,
            SUPPORT_ROLLOUTS,
            dtype=np.int64,
        ),
        "voter_query_indices": np.arange(
            SUPPORT_ROLLOUTS,
            VOTER_ROLLOUTS,
            dtype=np.int64,
        ),
        "sis_parameter_seed": np.int64(-1),
        "sis_trajectory_seed": np.int64(sis_trajectory_seed),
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
            SIS_SUPPORT_PER_CONDITION,
            dtype=np.int64,
        ),
        "sis_query_indices": np.arange(
            SIS_SUPPORT_PER_CONDITION,
            SIS_ROLLOUTS_PER_CONDITION,
            dtype=np.int64,
        ),
        "ising_parameter_seed": np.int64(ising_parameter_seed),
        "ising_trajectory_seed": np.int64(ising_trajectory_seed),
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
            ISING_SUPPORT_PER_CONDITION,
            dtype=np.int64,
        ),
        "ising_query_indices": np.arange(
            ISING_SUPPORT_PER_CONDITION,
            ISING_ROLLOUTS_PER_CONDITION,
            dtype=np.int64,
        ),
    }


def _validate_indices(
    data: dict[str, Any],
    dynamics: str,
    condition_count: int,
    rollouts_per_condition: int,
) -> None:
    support = np.asarray(data[f"{dynamics}_support_indices"])
    query = np.asarray(data[f"{dynamics}_query_indices"])
    if support.dtype != np.int64 or query.dtype != np.int64:
        raise ValueError(f"{dynamics} support/query indices must be int64")
    if support.ndim != 1 or query.ndim != 1:
        raise ValueError(f"{dynamics} support/query indices must be 1D")
    if np.intersect1d(support, query).size:
        raise ValueError(f"{dynamics} support/query indices must be disjoint")
    if np.any(support < 0) or np.any(query < 0):
        raise ValueError(f"{dynamics} support/query indices must be non-negative")
    if np.any(support >= rollouts_per_condition) or np.any(
        query >= rollouts_per_condition
    ):
        raise ValueError(f"{dynamics} support/query index is out of range")
    if support.size * condition_count < SUPPORT_ROLLOUTS:
        raise ValueError(f"{dynamics} support pool has fewer than 100 rollouts")
    if query.size * condition_count < QUERY_ROLLOUTS:
        raise ValueError(f"{dynamics} query pool has fewer than 100 rollouts")


def validate_dynamics_sample(data: dict[str, Any], num_nodes: int) -> None:
    """Validate all rollout fields before a new discrete NPZ is saved."""
    num_steps = np.asarray(data["num_steps"])
    if num_steps.dtype != np.int64 or num_steps.shape != () or int(num_steps) != 10:
        raise ValueError("num_steps must be scalar int64 equal to 10")
    specifications = {
        "threshold": (
            THRESHOLD_CONDITIONS,
            THRESHOLD_ROLLOUTS_PER_CONDITION,
            (
                THRESHOLD_CONDITIONS,
                THRESHOLD_ROLLOUTS_PER_CONDITION,
                NUM_STEPS + 1,
                num_nodes,
            ),
        ),
        "voter": (
            1,
            VOTER_ROLLOUTS,
            (VOTER_ROLLOUTS, NUM_STEPS + 1, num_nodes),
        ),
        "sis": (
            SIS_CONDITIONS,
            SIS_ROLLOUTS_PER_CONDITION,
            (
                SIS_CONDITIONS,
                SIS_ROLLOUTS_PER_CONDITION,
                NUM_STEPS + 1,
                num_nodes,
            ),
        ),
        "ising": (
            ISING_CONDITIONS,
            ISING_ROLLOUTS_PER_CONDITION,
            (
                ISING_CONDITIONS,
                ISING_ROLLOUTS_PER_CONDITION,
                NUM_STEPS + 1,
                num_nodes,
            ),
        ),
    }
    for dynamics, (
        condition_count,
        rollouts_per_condition,
        expected_shape,
    ) in specifications.items():
        states = np.asarray(data[f"{dynamics}_states"])
        if states.dtype != np.uint8 or states.shape != expected_shape:
            raise ValueError(
                f"{dynamics}_states must be uint8 with shape {expected_shape}"
            )
        if not np.all((states == 0) | (states == 1)):
            raise ValueError(f"{dynamics}_states must be binary")
        initial_states = states[:, 0, :] if dynamics == "voter" else states[:, :, 0, :]
        active_counts = initial_states.sum(axis=-1)
        if np.any(active_counts < 1) or np.any(active_counts >= num_nodes):
            raise ValueError(f"{dynamics} initial states must have 1..N-1 active nodes")
        _validate_indices(
            data,
            dynamics,
            condition_count,
            rollouts_per_condition,
        )

    for dynamics in ("threshold", "voter", "sis", "ising"):
        parameter_seed = np.asarray(data[f"{dynamics}_parameter_seed"])
        trajectory_seed = np.asarray(data[f"{dynamics}_trajectory_seed"])
        if parameter_seed.dtype != np.int64 or parameter_seed.shape != ():
            raise ValueError(f"{dynamics}_parameter_seed must be scalar int64")
        if trajectory_seed.dtype != np.int64 or trajectory_seed.shape != ():
            raise ValueError(f"{dynamics}_trajectory_seed must be scalar int64")
        if int(trajectory_seed) < 0:
            raise ValueError(f"{dynamics}_trajectory_seed must be non-negative")
        if dynamics in {"threshold", "ising"} and int(parameter_seed) < 0:
            raise ValueError(f"{dynamics}_parameter_seed must be non-negative")
        if dynamics in {"voter", "sis"} and int(parameter_seed) != -1:
            raise ValueError(f"{dynamics}_parameter_seed must be -1")

    seed_array_fields = (
        "threshold_initial_state_seeds",
        "voter_initial_state_seeds",
        "voter_dynamics_seeds",
        "sis_initial_state_seeds",
        "sis_dynamics_seeds",
        "ising_initial_state_seeds",
        "ising_dynamics_seeds",
    )
    for field in seed_array_fields:
        values = np.asarray(data[field])
        if values.dtype != np.int64 or np.any(values < 0):
            raise ValueError(f"{field} must contain non-negative int64 seeds")

    for dynamics, seed_fields in {
        "threshold": ("threshold_initial_state_seeds",),
        "voter": ("voter_initial_state_seeds", "voter_dynamics_seeds"),
        "sis": ("sis_initial_state_seeds", "sis_dynamics_seeds"),
        "ising": ("ising_initial_state_seeds", "ising_dynamics_seeds"),
    }.items():
        support = np.asarray(data[f"{dynamics}_support_indices"])
        query = np.asarray(data[f"{dynamics}_query_indices"])
        for field in seed_fields:
            seeds = np.asarray(data[field])
            support_seeds = seeds[support] if seeds.ndim == 1 else seeds[:, support]
            query_seeds = seeds[query] if seeds.ndim == 1 else seeds[:, query]
            if np.intersect1d(support_seeds, query_seeds).size:
                raise ValueError(f"{field} reuses seeds across support and query")
