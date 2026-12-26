"""Node-wise dynamic conditional probability table scorer on NumPy CPU.

For any candidate undirected graph A, each node i independently fits a
Laplace-smoothed conditional probability table P_i(1 | x_i(t), k_i(t)) using
only the Fit Set transitions and its own candidate neighbor set N_i(A).
Candidate NLL is evaluated on a separate Evaluation Set (Search, Selection,
or Independent) as the sum over all nodes of each node's mean transition NLL.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from modeling.mcts_refiner import BudgetExhausted, PreparedScore, edge_changes


def _cpu_array(value) -> np.ndarray:
    """Convert a CPU tensor or array-like input to a NumPy array."""
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError(
                "NodewiseLocalTransitionScorer requires CPU tensors; transfer before Stage-2"
            )
        return value.detach().numpy()
    return np.asarray(value)


def _validate_binary_adjacency(adjacency: np.ndarray, num_nodes: int) -> None:
    """Validate that an adjacency matrix is binary, symmetric, and zero-diagonal."""
    if (
        adjacency.ndim != 2
        or adjacency.shape != (num_nodes, num_nodes)
        or not np.array_equal(adjacency, adjacency.T)
        or np.any(np.diag(adjacency) != 0)
        or not np.all((adjacency == 0) | (adjacency == 1))
    ):
        raise ValueError(
            "adjacency must be a binary symmetric zero-diagonal [N, N] matrix matching Query nodes"
        )


def split_nodewise_query_rollouts(
    query: torch.Tensor,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, list[int]]]:
    """Split complete [R, N, T+1, 1] Query rollouts into 40/20/20/20 disjoint sets.

    Trajectories are partitioned whole so individual rollouts are never split
    and transitions never cross rollout boundaries.
    """
    if query.ndim != 4 or query.shape[-1] != 1 or query.shape[2] < 2 or len(query) < 5:
        raise ValueError(
            "nodewise_local split requires at least five complete rollouts with shape [R, N, T+1, 1]"
        )
    num_rollouts = int(query.shape[0])
    indices = np.random.default_rng(seed).permutation(num_rollouts)
    fit_end = int(0.4 * num_rollouts)
    search_end = int(0.6 * num_rollouts)
    selection_end = int(0.8 * num_rollouts)
    parts = {
        "fit": indices[:fit_end],
        "search": indices[fit_end:search_end],
        "selection": indices[search_end:selection_end],
        "independent": indices[selection_end:],
    }
    if any(part.size == 0 for part in parts.values()):
        raise ValueError(
            "fit, search, selection, and independent splits must each contain at least one rollout"
        )
    pools = {
        name: query[torch.as_tensor(part.copy(), device=query.device)]
        for name, part in parts.items()
    }
    rollout_ids = {name: part.tolist() for name, part in parts.items()}
    return pools, rollout_ids


@dataclass(frozen=True)
class NodewiseTransitions:
    """Read-only within-rollout binary state transitions on NumPy CPU."""

    current: np.ndarray        # [M, N], int64 binary states in {0, 1}.
    following: np.ndarray      # [M, N], int64 binary next states in {0, 1}.
    current_float: np.ndarray  # [M, N], float64 binary states for BLAS matmul.
    rollout_count: int
    steps_per_rollout: int

    @property
    def num_transitions(self) -> int:
        return int(self.current.shape[0])

    @property
    def num_nodes(self) -> int:
        return int(self.current.shape[1])

    @classmethod
    def from_rollouts(cls, query, device=None) -> NodewiseTransitions:
        if device is not None and torch.device(device).type != "cpu":
            raise ValueError("NodewiseTransitions storage is NumPy CPU only")
        states = _cpu_array(query)
        if states.ndim != 4 or states.shape[-1] != 1 or states.shape[2] < 2:
            raise ValueError("binary rollouts must have shape [R, N, T+1, 1]")
        states = states[..., 0]
        if not np.all((states == 0) | (states == 1)):
            raise ValueError("nodewise_local requires binary {0, 1} node states")
        rollout_count = int(states.shape[0])
        num_nodes = int(states.shape[1])
        steps_per_rollout = int(states.shape[2]) - 1
        if rollout_count < 1 or num_nodes < 2 or steps_per_rollout < 1:
            raise ValueError("rollouts must contain at least one trajectory, two nodes, and one transition")
        # Slice along the time axis before flattening so transitions never cross rollouts.
        current = states[:, :, :-1].transpose(0, 2, 1).reshape(-1, num_nodes).astype(np.int64, copy=True)
        following = states[:, :, 1:].transpose(0, 2, 1).reshape(-1, num_nodes).astype(np.int64, copy=True)
        current_float = current.astype(np.float64, copy=True)
        for array in (current, following, current_float):
            array.setflags(write=False)
        return cls(
            current=current,
            following=following,
            current_float=current_float,
            rollout_count=rollout_count,
            steps_per_rollout=steps_per_rollout,
        )


@dataclass(frozen=True)
class NodewiseTransitionStatistics:
    """Read-only baseline neighbor counts and node mean NLLs for one graph snapshot."""

    fit_counts: np.ndarray     # [M_fit, N], int64 active neighbor counts on Fit Set.
    eval_counts: np.ndarray    # [M_eval, N], int64 active neighbor counts on Eval Set.
    node_losses: np.ndarray    # [N], float64 per-node mean NLL on Eval Set.
    fit_data: NodewiseTransitions
    eval_data: NodewiseTransitions

    def freeze(self) -> NodewiseTransitionStatistics:
        self.fit_counts.setflags(write=False)
        self.eval_counts.setflags(write=False)
        self.node_losses.setflags(write=False)
        return self


class NodewiseLocalTransitionScorer:
    """Dynamic per-node Laplace-smoothed P_i(1 | x_i(t), k_i(t)) scorer on NumPy CPU.

    Fit and evaluation transition arrays plus PreparedScore payloads are shared
    read-only. Each worker owns its own scorer instance, scalar cache, and
    evaluation counters; temporary affected-node arrays are allocated per call.
    """

    def __init__(
        self,
        fit_data: NodewiseTransitions | torch.Tensor | np.ndarray,
        eval_data: NodewiseTransitions | torch.Tensor | np.ndarray,
        max_evaluations: int | None = None,
        incremental_nll_enabled: bool = True,
        node_chunk_size: int = 64,
    ) -> None:
        self.fit = (
            fit_data
            if isinstance(fit_data, NodewiseTransitions)
            else NodewiseTransitions.from_rollouts(fit_data)
        )
        self.eval_data = (
            eval_data
            if isinstance(eval_data, NodewiseTransitions)
            else NodewiseTransitions.from_rollouts(eval_data)
        )
        if self.fit.num_nodes != self.eval_data.num_nodes:
            raise ValueError("fit_data and eval_data must have the same node count")
        if isinstance(node_chunk_size, bool) or not isinstance(node_chunk_size, int) or node_chunk_size < 1:
            raise ValueError("node_chunk_size must be a positive integer")
        self.device = torch.device("cpu")
        self.num_nodes = self.fit.num_nodes
        self.max_evaluations = max_evaluations
        self.incremental_nll_enabled = bool(incremental_nll_enabled)
        self.node_chunk_size = node_chunk_size
        self.requests = 0
        self.hits = 0
        self.evaluations = 0
        self.preparations = 0
        self.incremental_nll_evaluation_count = 0
        self.full_nll_evaluation_count = 0
        self.gpu_evaluation_count = 0
        self.cpu_evaluation_count = 0
        self.cache: dict[tuple[object, tuple[tuple[int, int, int], ...]], float] = {}

    def _consume(self) -> None:
        if self.max_evaluations is not None and self.evaluations >= self.max_evaluations:
            raise BudgetExhausted
        self.evaluations += 1

    def _result(self, loss: float) -> float:
        self.cpu_evaluation_count += 1
        return float(loss)

    def _adjacency(self, adjacency) -> np.ndarray:
        array = _cpu_array(adjacency)
        _validate_binary_adjacency(array, self.num_nodes)
        return array

    def _node_losses_for_subset(
        self,
        nodes: list[int],
        fit_k: np.ndarray,
        eval_k: np.ndarray,
    ) -> np.ndarray:
        """Fit independent node-wise CPTs on Fit Set and return mean NLL per node on Eval Set."""
        num_subset = len(nodes)
        if num_subset == 0:
            return np.empty(0, dtype=np.float64)
        if int(fit_k.min()) < 0 or int(eval_k.min()) < 0:
            raise ValueError("active neighbor counts must be nonnegative")
        max_k = max(int(fit_k.max()), int(eval_k.max()))
        if max_k >= self.num_nodes:
            raise ValueError("active neighbor count must be strictly less than num_nodes")
        k_stride = max_k + 1

        fit_s = self.fit.current[:, nodes]
        fit_y = self.fit.following[:, nodes]
        eval_s = self.eval_data.current[:, nodes]
        eval_y = self.eval_data.following[:, nodes]

        # Each node u in 0..num_subset-1 has a strictly disjoint block of 4 * k_stride bins.
        # Bin index = ((u * 2 + s) * k_stride + k) * 2 + y, computed in int64 to avoid overflow.
        u_offsets = np.arange(num_subset, dtype=np.int64)[None, :] * (2 * k_stride)
        fit_bins = (u_offsets + fit_s * k_stride + fit_k) * 2 + fit_y
        counts = np.bincount(
            fit_bins.ravel(),
            minlength=4 * num_subset * k_stride,
        ).reshape(num_subset, 2, k_stride, 2)

        # Laplace smoothing:
        #   P_i(1 | s, k) = (C_i(s, k, 1) + 1) / (C_i(s, k) + 2)
        #   P_i(0 | s, k) = 1 - P_i(1 | s, k) = (C_i(s, k, 0) + 1) / (C_i(s, k) + 2)
        # Unobserved (s, k) have C=0 and naturally yield P = 0.5.
        c0 = counts[:, :, :, 0].astype(np.float64)
        c1 = counts[:, :, :, 1].astype(np.float64)
        denom = c0 + c1 + 2.0
        log_p1 = np.log((c1 + 1.0) / denom)
        log_p0 = np.log((c0 + 1.0) / denom)

        node_idx = np.arange(num_subset, dtype=np.int64)[None, :]
        eval_log_p1 = log_p1[node_idx, eval_s, eval_k]
        eval_log_p0 = log_p0[node_idx, eval_s, eval_k]
        transition_nll = -np.where(eval_y == 1, eval_log_p1, eval_log_p0)
        return transition_nll.mean(axis=0, dtype=np.float64)

    def _full_loss(self, adjacency: np.ndarray) -> float:
        """Stateless full-network NLL recomputation from scratch across all nodes."""
        adj_f64 = adjacency.astype(np.float64, copy=False)
        node_losses = np.empty(self.num_nodes, dtype=np.float64)
        for start in range(0, self.num_nodes, self.node_chunk_size):
            end = min(start + self.node_chunk_size, self.num_nodes)
            nodes = list(range(start, end))
            sub_adj_t = adj_f64[start:end].T
            fit_k = np.rint(self.fit.current_float @ sub_adj_t).astype(np.int64)
            eval_k = np.rint(self.eval_data.current_float @ sub_adj_t).astype(np.int64)
            node_losses[start:end] = self._node_losses_for_subset(nodes, fit_k, eval_k)
        return float(node_losses.sum(dtype=np.float64))

    def prepare(self, adjacency) -> PreparedScore:
        """Build read-only Fit/Eval neighbor counts and node mean NLLs for a baseline graph."""
        self._consume()
        base = self._adjacency(adjacency)
        adj_f64 = base.astype(np.float64, copy=False)
        fit_counts = np.rint(self.fit.current_float @ adj_f64.T).astype(np.int64)
        eval_counts = np.rint(self.eval_data.current_float @ adj_f64.T).astype(np.int64)
        node_losses = np.empty(self.num_nodes, dtype=np.float64)
        for start in range(0, self.num_nodes, self.node_chunk_size):
            end = min(start + self.node_chunk_size, self.num_nodes)
            nodes = list(range(start, end))
            node_losses[start:end] = self._node_losses_for_subset(
                nodes,
                fit_counts[:, start:end],
                eval_counts[:, start:end],
            )
        statistics = NodewiseTransitionStatistics(
            fit_counts=fit_counts,
            eval_counts=eval_counts,
            node_losses=node_losses,
            fit_data=self.fit,
            eval_data=self.eval_data,
        ).freeze()
        loss = self._result(float(node_losses.sum(dtype=np.float64)))
        cpu_adjacency = base.astype(np.uint8, copy=True)
        cpu_adjacency.setflags(write=False)
        self.full_nll_evaluation_count += 1
        self.preparations += 1
        return PreparedScore(
            adjacency,
            None,
            None,
            None,
            loss,
            cpu_adjacency,
            int(cpu_adjacency.sum(dtype=np.int64)),
            payload=statistics,
        )

    def _incremental_node_losses(
        self,
        statistics: NodewiseTransitionStatistics,
        changes: tuple[tuple[int, int, int], ...],
    ) -> tuple[list[int], np.ndarray]:
        """Recompute Fit/Eval neighbor counts, node CPTs, and mean NLLs only for affected nodes."""
        nodes = sorted({node for u, v, _ in changes for node in (u, v)})
        positions = {node: index for index, node in enumerate(nodes)}
        # Advanced indexing creates fresh private arrays and never mutates the read-only baseline.
        fit_k = statistics.fit_counts[:, nodes]
        eval_k = statistics.eval_counts[:, nodes]
        for u, v, sign in changes:
            pos_u = positions[u]
            pos_v = positions[v]
            fit_k[:, pos_u] += sign * self.fit.current[:, v]
            fit_k[:, pos_v] += sign * self.fit.current[:, u]
            eval_k[:, pos_u] += sign * self.eval_data.current[:, v]
            eval_k[:, pos_v] += sign * self.eval_data.current[:, u]
        return nodes, self._node_losses_for_subset(nodes, fit_k, eval_k)

    @staticmethod
    def _changes_between(base: np.ndarray, candidate: np.ndarray) -> tuple[tuple[int, int, int], ...]:
        delta = candidate.astype(np.int8) - base.astype(np.int8)
        rows, columns = np.nonzero(np.triu(delta, 1))
        return tuple((int(u), int(v), int(delta[u, v])) for u, v in zip(rows, columns))

    def score_edits(self, parent: PreparedScore, edit_sequence) -> float:
        """Score sparse undirected edits relative to a prepared baseline snapshot."""
        return self._score_changes(parent, edge_changes(parent.cpu_adjacency, edit_sequence))

    def score(self, parent: PreparedScore, candidate) -> float:
        """Score a full candidate adjacency matrix relative to a prepared baseline snapshot."""
        return self._score_changes(
            parent,
            self._changes_between(parent.cpu_adjacency, self._adjacency(candidate)),
        )

    def _score_changes(
        self,
        parent: PreparedScore,
        changes: tuple[tuple[int, int, int], ...],
    ) -> float:
        if not isinstance(parent.payload, NodewiseTransitionStatistics):
            raise TypeError("PreparedScore payload must be NodewiseTransitionStatistics")
        if parent.payload.fit_data is not self.fit or parent.payload.eval_data is not self.eval_data:
            raise ValueError("PreparedScore split does not match this scorer's Fit/Eval splits")
        self.requests += 1
        key = (parent.cache_identity, changes)
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        if not changes:
            return parent.loss
        self._consume()
        if self.incremental_nll_enabled:
            nodes, new_losses = self._incremental_node_losses(parent.payload, changes)
            delta = float((new_losses - parent.payload.node_losses[nodes]).sum(dtype=np.float64))
            loss = parent.loss + delta
            self.incremental_nll_evaluation_count += 1
        else:
            candidate = parent.cpu_adjacency.copy()
            for u, v, sign in changes:
                candidate[u, v] = candidate[v, u] = int(sign > 0)
            loss = self._full_loss(candidate)
            self.full_nll_evaluation_count += 1
        result = self._result(loss)
        self.cache[key] = result
        return result

    def full_score(self, adjacency) -> float:
        """Exact stateless full-network NLL recomputation without mutating baseline state."""
        self._consume()
        candidate = self._adjacency(adjacency)
        loss = self._full_loss(candidate)
        self.full_nll_evaluation_count += 1
        return self._result(loss)
