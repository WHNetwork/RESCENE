"""Query-fitted, frozen transition table with exact sparse structure updates."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from modeling.mcts_refiner import BudgetExhausted, PreparedScore, cpu_snapshot, edge_changes


@dataclass(frozen=True)
class SISTransitions:
    current: np.ndarray  # [rollout*time, global node], float64 binary states.
    following: np.ndarray  # All binary next states, including infected nodes.
    healthy_count: int

    @classmethod
    def from_rollouts(cls, query: torch.Tensor):
        if query.ndim != 4 or query.shape[-1] != 1 or query.shape[2] < 2:
            raise ValueError("SIS rollouts must have shape [R,N,T+1,1]")
        states = query.detach().cpu().numpy()[..., 0]
        if not np.isin(states, (0, 1)).all():
            raise ValueError("empirical SIS requires binary states")
        n = states.shape[1]
        current = states[:, :, :-1].transpose(0, 2, 1).reshape(-1, n).astype(np.float64)
        following = states[:, :, 1:].transpose(0, 2, 1).reshape(-1, n).astype(bool)
        if not current.size:
            raise ValueError("transition fitting needs nonempty full Query observations")
        healthy_count = int((current == 0).sum())
        for value in (current, following):
            value.setflags(write=False)
        return cls(current, following, healthy_count)


@dataclass(frozen=True)
class FrozenTransitionTable:
    probabilities: np.ndarray  # [current state, infected-neighbor count], P(next=1).
    counts: np.ndarray  # [current state,k,next state], fitted ONLY at A0.
    p_base: np.ndarray  # [current state].
    alpha: float
    probability_clip: float
    transition_count: int

    @classmethod
    def fit(cls, query, initial, alpha=20.0, probability_clip=1e-6):
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("empirical alpha must be finite and positive")
        if not 0 < probability_clip < .5:
            raise ValueError("probability_clip must be in (0,0.5)")
        n = query.current.shape[1]
        neighbors = query.current @ cpu_snapshot(initial).astype(np.float64).T
        # Encode (s,k,y) into bins; binary float64 sums are exact here.
        bins = ((query.current.astype(np.int64) * n + neighbors.astype(np.int64)) * 2
                + query.following.astype(np.int64))
        counts = np.bincount(bins.ravel(), minlength=4 * n).reshape(2, n, 2)
        totals = counts.sum(axis=1)
        p_base = (totals[:, 1] + 1) / (totals.sum(axis=1) + 2)
        probabilities = (counts[:, :, 1] + alpha * p_base[:, None]) / (
            counts.sum(axis=2) + alpha
        )
        probabilities = np.clip(probabilities, probability_clip, 1 - probability_clip)
        for value in (probabilities, counts, p_base):
            value.setflags(write=False)
        return cls(probabilities, counts, p_base, float(alpha), float(probability_clip),
                   int(query.current.size))


@dataclass(frozen=True)
class SISTransitionStatistics:
    counts: np.ndarray  # [Query transitions,N], integer-valued float64.
    node_losses: np.ndarray  # Sum of transition NLL per global node.

    def freeze(self):
        for value in (self.counts, self.node_losses):
            value.setflags(write=False)
        return self


class EmpiricalSISTransitionScorer:
    """Evaluate every candidate using the SAME frozen Query/A0 transition table.

    Prepared snapshots are immutable and shared read only by workers. Scorers
    own separate caches/counters. full_score always recomputes independently.
    """
    def __init__(self, query, transition_table, max_evaluations=None,
                 incremental_nll_enabled=True):
        self.query = query if isinstance(query, SISTransitions) else SISTransitions.from_rollouts(query)
        self.num_nodes = self.query.current.shape[1]
        self.transition_table = transition_table
        if transition_table.probabilities.shape != (2, self.num_nodes):
            raise ValueError("transition table must match the global node count")
        self.max_evaluations = max_evaluations
        self.incremental_nll_enabled = incremental_nll_enabled
        self.requests = self.hits = self.evaluations = self.preparations = 0
        self.incremental_nll_evaluation_count = self.full_nll_evaluation_count = 0
        self.cache = {}

    def _consume(self):
        if self.max_evaluations is not None and self.evaluations >= self.max_evaluations:
            raise BudgetExhausted
        self.evaluations += 1

    def _node_losses(self, counts, nodes):
        probabilities = self.transition_table.probabilities[
            self.query.current[:, nodes].astype(np.int64), counts.astype(np.int64)
        ]
        # The table is already clipped and never changes during search.
        return -np.sum(np.where(self.query.following[:, nodes],
                                np.log(probabilities), np.log1p(-probabilities)), axis=0)

    def _build_statistics(self, cpu_adjacency):
        counts = self.query.current @ cpu_adjacency.astype(np.float64).T
        return SISTransitionStatistics(
            counts, self._node_losses(counts, list(range(self.num_nodes)))
        )

    def _nll(self, node_losses):
        return float(node_losses.sum())

    def prepare(self, adjacency):
        self._consume()
        cpu_adjacency = cpu_snapshot(adjacency)
        statistics = self._build_statistics(cpu_adjacency).freeze()
        loss = self._nll(statistics.node_losses)
        self.full_nll_evaluation_count += 1
        self.preparations += 1
        return PreparedScore(
            adjacency, None, None, None, loss, cpu_adjacency,
            int(cpu_adjacency.sum(dtype=np.int64)), payload=statistics,
        )

    def _updated_statistics(self, statistics, changes):
        nodes = sorted({node for u, v, _ in changes for node in (u, v)})
        positions = {node: index for index, node in enumerate(nodes)}
        # Advanced indexing copies only affected columns, never the full graph.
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
        return self._score_changes(parent, self._changes_between(parent.cpu_adjacency, cpu_snapshot(candidate)))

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
            # Always relative to this PreparedScore and the COMPLETE sequence;
            # never accumulate a path's deltas twice or mutate a parent payload.
            nodes, _, losses = self._updated_statistics(parent.payload, changes)
            loss = parent.loss + float((losses - parent.payload.node_losses[nodes]).sum())
            self.incremental_nll_evaluation_count += 1
        else:
            candidate = parent.cpu_adjacency.copy()
            for u, v, sign in changes:
                candidate[u, v] = candidate[v, u] = int(sign > 0)
            loss = self._nll(self._build_statistics(candidate).node_losses)
            self.full_nll_evaluation_count += 1
        self.cache[key] = loss
        return loss

    def full_score(self, adjacency):
        """Recompute complete candidate NLL independently of incremental caches.

        Every call counts once, including the existing post-acceptance evaluation.
        Used for every global candidate BEFORE acceptance and after commitment,
        even when incremental local scoring is enabled.
        """
        self._consume()
        candidate = cpu_snapshot(adjacency)
        loss = self._nll(self._build_statistics(candidate).node_losses)
        self.full_nll_evaluation_count += 1
        return loss
