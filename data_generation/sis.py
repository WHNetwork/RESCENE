import numpy as np


def simulate_sis(
    adjacency: np.ndarray,
    initial_state: np.ndarray,
    num_steps: int,
    infection_probability: float,
    recovery_probability: float,
    seed: int,
) -> np.ndarray:
    if not isinstance(adjacency, np.ndarray):
        raise TypeError(f"adjacency must be numpy.ndarray, got {type(adjacency)}")
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(f"adjacency must be a square 2D array, got shape {adjacency.shape}")
    if not np.all(np.isin(adjacency, [0, 1])):
        raise ValueError("adjacency must contain only 0 and 1")
    if not np.array_equal(adjacency, adjacency.T):
        raise ValueError("adjacency must be symmetric")
    if np.any(np.diag(adjacency) != 0):
        raise ValueError("adjacency diagonal must be all zeros")
    degrees = adjacency.sum(axis=1)
    if np.any(degrees == 0):
        raise ValueError("adjacency contains isolated nodes (degree 0)")

    num_nodes = adjacency.shape[0]

    if not isinstance(initial_state, np.ndarray):
        raise TypeError(f"initial_state must be numpy.ndarray, got {type(initial_state)}")
    if initial_state.ndim != 1:
        raise ValueError(f"initial_state must be 1D, got ndim={initial_state.ndim}")
    if initial_state.shape[0] != num_nodes:
        raise ValueError(f"initial_state length must equal num_nodes={num_nodes}, got {initial_state.shape[0]}")
    if not np.all(np.isin(initial_state, [0, 1])):
        raise ValueError("initial_state must contain only 0 and 1")
    if not isinstance(num_steps, int) or num_steps < 0:
        raise ValueError(f"num_steps must be a non-negative integer, got {num_steps}")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed}")
    if not 0 <= infection_probability <= 1:
        raise ValueError(f"infection_probability must be in [0, 1], got {infection_probability}")
    if not 0 <= recovery_probability <= 1:
        raise ValueError(f"recovery_probability must be in [0, 1], got {recovery_probability}")

    rng = np.random.default_rng(seed)

    states = np.empty((num_steps + 1, num_nodes), dtype=np.uint8)
    states[0] = initial_state

    current_state = initial_state.astype(np.float64, copy=True)

    for t in range(num_steps):
        infection_draws = rng.random(num_nodes)
        recovery_draws = rng.random(num_nodes)

        susceptible = current_state == 0
        infected = current_state == 1

        active_neighbors = adjacency @ current_state
        p_infect = 1.0 - (1.0 - infection_probability) ** active_neighbors

        next_state = current_state.copy()
        new_infections = susceptible & (infection_draws < p_infect)
        recoveries = infected & (recovery_draws < recovery_probability)
        next_state[new_infections] = 1
        next_state[recoveries] = 0

        states[t + 1] = next_state.astype(np.uint8)
        current_state = next_state

    return states
