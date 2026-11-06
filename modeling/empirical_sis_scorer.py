"""NumPy/CPU frozen local transition likelihood for the P(x,k) model."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from modeling.mcts_refiner import BudgetExhausted, PreparedScore, edge_changes


def _cpu_array(value):
    """CPU Tensor -> NumPy view; CUDA must be transferred at the Stage-2 boundary."""
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError("NumPy CPU evaluation requires a CPU adjacency/Query; transfer it before Stage-2")
        return value.detach().numpy()
    return np.asarray(value)


@dataclass(frozen=True)
class LocalTransitions:
    current: np.ndarray  # [rollout*time,N], float64 binary states, shared read only.
    following: np.ndarray  # Same layout, bool next states, shared read only.
    zero_state_count: int

    @property
    def healthy_count(self):
        """Legacy reporting attribute: current state zero, regardless of dynamics."""
        return self.zero_state_count

    @classmethod
    def from_rollouts(cls, query, device=None):
        if device is not None and torch.device(device).type != "cpu":
            raise ValueError("LocalTransitions storage is NumPy CPU")
        states = _cpu_array(query)
        if states.ndim != 4 or states.shape[-1] != 1 or states.shape[2] < 2:
            raise ValueError("binary rollouts must have shape [R,N,T+1,1]")
        states = states[..., 0]
        if not np.isin(states, (0, 1)).all():
            raise ValueError("local transition evaluation requires binary states")
        n = states.shape[1]
        current = states[:, :, :-1].transpose(0, 2, 1).reshape(-1, n).astype(np.float64)
        following = states[:, :, 1:].transpose(0, 2, 1).reshape(-1, n).astype(bool)
        if not current.size:
            raise ValueError("transition fitting needs nonempty full Query observations")
        current.setflags(write=False)
        following.setflags(write=False)
        return cls(current, following, int((current == 0).sum()))


@dataclass(frozen=True)
class FrozenLocalTransitionTable:
    # Compact C[s,k,y]: key = s*N+k; missing keys use p_base[s].
    feature_keys: np.ndarray
    probabilities: np.ndarray
    counts: np.ndarray  # [H,2].
    support_counts: np.ndarray
    p_base: np.ndarray
    log_one: np.ndarray
    log_zero: np.ndarray
    log_base_one: np.ndarray
    log_base_zero: np.ndarray
    alpha: float
    probability_clip: float
    transition_count: int
    statistics_backend: str
    num_nodes: int

    @property
    def storage_bytes(self):
        return sum(value.nbytes for value in (
            self.feature_keys, self.probabilities, self.counts, self.support_counts,
            self.p_base, self.log_one, self.log_zero, self.log_base_one, self.log_base_zero,
        ))

    @classmethod
    def fit(cls, query, initial, alpha=20.0, probability_clip=1e-6, chunk_size=4096):
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("empirical alpha must be finite and positive")
        if not 0 < probability_clip < .5:
            raise ValueError("probability_clip must be in (0,0.5)")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("empirical fit chunk_size must be a positive integer")
        n = query.current.shape[1]
        adjacency = _cpu_array(initial)
        if (adjacency.shape != (n, n)
                or not np.array_equal(adjacency, adjacency.T)
                or np.any(np.diag(adjacency))
                or not np.isin(adjacency, (0, 1)).all()):
            raise ValueError("initial graph must be binary, symmetric, zero-diagonal and match Query nodes")
        adjacency = adjacency.astype(np.float64, copy=False)
        counts_flat = np.zeros(4 * n, dtype=np.int64)
        for start in range(0, query.current.shape[0], chunk_size):
            current = query.current[start:start + chunk_size]
            following = query.following[start:start + chunk_size]
            neighbors = current @ adjacency.T
            bins = ((current.astype(np.int64) * n + neighbors.astype(np.int64)) * 2
                    + following.astype(np.int64))
            counts_flat += np.bincount(bins.ravel(), minlength=4 * n)
            del current, following, neighbors, bins
        dense_counts = counts_flat.reshape(2, n, 2)
        totals = dense_counts.sum(axis=1).astype(np.float64)
        p_base = (totals[:, 1] + 1) / (totals.sum(axis=1) + 2)
        support_flat = dense_counts.sum(axis=2).reshape(-1)
        keys = np.flatnonzero(support_flat)
        counts = dense_counts.reshape(-1, 2)[keys]
        support = support_flat[keys]
        probabilities = np.clip(
            (counts[:, 1] + alpha * p_base[keys // n]) / (support + alpha),
            probability_clip, 1 - probability_clip,
        )
        base = np.clip(p_base, probability_clip, 1 - probability_clip)
        log_one, log_zero = np.log(probabilities), np.log1p(-probabilities)
        log_base_one, log_base_zero = np.log(base), np.log1p(-base)
        for value in (keys, probabilities, counts, support, p_base,
                      log_one, log_zero, log_base_one, log_base_zero):
            value.setflags(write=False)
        return cls(
            keys, probabilities, counts, support, p_base, log_one, log_zero,
            log_base_one, log_base_zero, float(alpha), float(probability_clip),
            query.current.size, f"numpy_chunked_bincount_sparse_x_k:cpu:chunk_size={chunk_size}", n,
        )

    def lookup(self, current, neighbors):
        keys = current * self.num_nodes + neighbors.astype(np.int64)
        positions = np.searchsorted(self.feature_keys, keys)
        safe = np.minimum(positions, self.feature_keys.size - 1)
        supported = ((positions < self.feature_keys.size) & (self.feature_keys[safe] == keys))
        support = np.where(supported, self.support_counts[safe], 0)
        log_one = np.where(supported, self.log_one[safe], self.log_base_one[current])
        log_zero = np.where(supported, self.log_zero[safe], self.log_base_zero[current])
        return log_one, log_zero, support


@dataclass(frozen=True)
class LocalTransitionStatistics:
    counts: np.ndarray  # [M,N], float64 integer neighbor-state-one counts.
    node_losses: np.ndarray  # [N], float64 summed NLL.

    def freeze(self):
        self.counts.setflags(write=False)
        self.node_losses.setflags(write=False)
        return self


class EmpiricalLocalTransitionScorer:
    """NumPy CPU P(next state | own state,k), with no dynamics-specific inputs.

    Shared Query, frozen table and PreparedScore arrays are read only. Workers
    own independent scalar caches/counters and affected-node temporary arrays.
    """
    def __init__(self, query, transition_table, max_evaluations=None,
                 incremental_nll_enabled=True):
        self.query = query if isinstance(query, LocalTransitions) else LocalTransitions.from_rollouts(query)
        self.device = torch.device("cpu")  # Metadata for the existing MCTS interface.
        self.num_nodes = self.query.current.shape[1]
        self.transition_table = transition_table
        if transition_table.num_nodes != self.num_nodes:
            raise ValueError("transition table must match the global node count")
        self.max_evaluations = max_evaluations
        self.incremental_nll_enabled = incremental_nll_enabled
        self.requests = self.hits = self.evaluations = self.preparations = 0
        self.incremental_nll_evaluation_count = self.full_nll_evaluation_count = 0
        self.gpu_evaluation_count = self.cpu_evaluation_count = 0
        self.cache = {}
        self._full_adjacency = None
        self._full_statistics = None
        self.total_feature_lookups = self._supported_lookups = self._support_sum = 0
        self._support_min = None

    def _consume(self):
        if self.max_evaluations is not None and self.evaluations >= self.max_evaluations:
            raise BudgetExhausted
        self.evaluations += 1

    def _result(self, loss):
        self.cpu_evaluation_count += 1
        return float(loss)

    def support_statistics(self):
        total = self.total_feature_lookups
        return {
            "total_feature_lookups": total,
            "supported_feature_lookups": self._supported_lookups,
            "zero_support_feature_lookups": total - self._supported_lookups,
            "feature_support_coverage": self._supported_lookups / total if total else 0.0,
            "minimum_feature_support": self._support_min if total else 0,
            "mean_feature_support": self._support_sum / total if total else 0.0,
            "feature_support_sum": self._support_sum,
        }

    def _adjacency(self, adjacency):
        return _cpu_array(adjacency)

    def _node_losses(self, counts, nodes):
        current = self.query.current[:, nodes].astype(np.int64)
        following = self.query.following[:, nodes]
        log_one, log_zero, support = self.transition_table.lookup(current, counts)
        self.total_feature_lookups += support.size
        self._supported_lookups += int(np.count_nonzero(support))
        self._support_sum += int(support.sum(dtype=np.int64))
        minimum = int(support.min())
        self._support_min = minimum if self._support_min is None else min(self._support_min, minimum)
        return -np.where(following, log_one, log_zero).sum(axis=0)

    def _build_statistics(self, adjacency):
        counts = self.query.current @ self._adjacency(adjacency).astype(np.float64, copy=False).T
        nodes = list(range(self.num_nodes))
        return LocalTransitionStatistics(counts, self._node_losses(counts, nodes))

    def _full_loss(self, adjacency):
        adjacency = self._adjacency(adjacency)
        node_losses = []
        for start in range(0, self.num_nodes, 64):
            nodes = list(range(start, min(start + 64, self.num_nodes)))
            counts = self.query.current @ adjacency[nodes].astype(np.float64, copy=False).T
            node_losses.append(self._node_losses(counts, nodes))
        return np.concatenate(node_losses).sum()

    def prepare(self, adjacency):
        self._consume()
        base = self._adjacency(adjacency)
        statistics = self._build_statistics(base).freeze()
        loss = self._result(statistics.node_losses.sum())
        cpu_adjacency = base.astype(np.uint8, copy=True)
        cpu_adjacency.setflags(write=False)
        self.full_nll_evaluation_count += 1
        self.preparations += 1
        return PreparedScore(
            adjacency, None, None, None, loss, cpu_adjacency,
            int(cpu_adjacency.sum(dtype=np.int64)), payload=statistics,
        )

    def _updated_statistics(self, statistics, changes):
        nodes = sorted({node for u, v, _ in changes for node in (u, v)})
        positions = {node: index for index, node in enumerate(nodes)}
        # Advanced indexing creates a private copy, never a shared writable view.
        counts = statistics.counts[:, nodes]
        for u, v, sign in changes:
            counts[:, positions[u]] += sign * self.query.current[:, v]
            counts[:, positions[v]] += sign * self.query.current[:, u]
        return nodes, counts, self._node_losses(counts, nodes)

    @staticmethod
    def _changes_between(base, candidate):
        delta = candidate.astype(np.int8) - base.astype(np.int8)
        rows, columns = np.nonzero(np.triu(delta, 1))
        return tuple((int(u), int(v), int(delta[u, v])) for u, v in zip(rows, columns))

    def score_edits(self, parent, edit_sequence):
        return self._score_changes(parent, edge_changes(parent.cpu_adjacency, edit_sequence))

    def score(self, parent, candidate):
        return self._score_changes(
            parent, self._changes_between(parent.cpu_adjacency, self._adjacency(candidate)),
        )

    def _score_changes(self, parent, changes):
        self.requests += 1
        key = (parent.cache_identity, changes)
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        if not changes:
            return parent.loss
        self._consume()
        if self.incremental_nll_enabled:
            nodes, _, losses = self._updated_statistics(parent.payload, changes)
            loss = parent.loss + (losses - parent.payload.node_losses[nodes]).sum()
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

    def full_score(self, adjacency):
        """Exact NumPy global NLL, with private state separate from shared payloads."""
        self._consume()
        candidate = self._adjacency(adjacency)
        if not self.incremental_nll_enabled:
            loss = self._full_loss(candidate)
        else:
            if self._full_statistics is None:
                self._full_statistics = self._build_statistics(candidate)
            else:
                changes = self._changes_between(self._full_adjacency, candidate)
                if changes:
                    nodes, counts, losses = self._updated_statistics(self._full_statistics, changes)
                    self._full_statistics.counts[:, nodes] = counts
                    self._full_statistics.node_losses[nodes] = losses
            # Graphs are immutable between apply_plan clones; hold a read-only
            # view rather than copying the whole adjacency at every candidate.
            self._full_adjacency = candidate
            loss = self._full_statistics.node_losses.sum()
        self.full_nll_evaluation_count += 1
        return self._result(loss)


# Import compatibility: every alias uses the SAME generic frozen P(x,k) model.
SISTransitions = LocalTransitions
FrozenTransitionTable = FrozenLocalTransitionTable
SISTransitionStatistics = LocalTransitionStatistics
EmpiricalSISTransitionScorer = EmpiricalLocalTransitionScorer
