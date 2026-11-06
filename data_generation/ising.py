import numpy as np


def simulate_ising(
    adjacency: np.ndarray,
    initial_state: np.ndarray,
    num_steps: int,
    coupling_strength: float,
    temperature: float,
    external_field: float,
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
    if not np.isfinite(coupling_strength):
        raise ValueError(f"coupling_strength must be finite, got {coupling_strength}")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"temperature must be a finite positive number, got {temperature}")
    if not np.isfinite(external_field):
        raise ValueError(f"external_field must be finite, got {external_field}")

    rng = np.random.default_rng(seed)

    states = np.empty((num_steps + 1, num_nodes), dtype=np.uint8)
    states[0] = initial_state

    current_state = initial_state.copy()

    for t in range(num_steps):
        spins = 2.0 * current_state - 1.0
        local_field = coupling_strength * (adjacency @ spins) + external_field
        logits = 2.0 * local_field / temperature
        logits = np.clip(logits, -60.0, 60.0)
        probability_one = 1.0 / (1.0 + np.exp(-logits))

        draws = rng.random(num_nodes)
        next_state = (draws < probability_one).astype(np.uint8)

        states[t + 1] = next_state
        current_state = next_state.astype(np.float64)

    return states
