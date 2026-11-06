import numpy as np


def simulate_threshold(
    adjacency: np.ndarray,
    initial_state: np.ndarray,
    num_steps: int,
    threshold: float = 0.5,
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
    if not 0 <= threshold <= 1:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")

    states = np.empty((num_steps + 1, num_nodes), dtype=np.uint8)
    states[0] = initial_state

    current_state = initial_state.astype(np.float64, copy=True)

    for t in range(num_steps):
        active_neighbors = adjacency @ current_state
        neighbor_fraction = active_neighbors / degrees

        equal_mask = np.isclose(neighbor_fraction, threshold)
        above_mask = (neighbor_fraction > threshold) & ~equal_mask
        below_mask = (neighbor_fraction < threshold) & ~equal_mask

        next_state = current_state.copy()
        next_state[above_mask] = 1
        next_state[below_mask] = 0

        states[t + 1] = next_state.astype(np.uint8)
        current_state = next_state

    return states
