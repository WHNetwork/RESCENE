"""Frozen, dynamics-independent local transition likelihood on binary graphs."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch

from modeling.mcts_refiner import (
    BudgetExhausted, PreparedScore, cpu_snapshot, edge_changes, validate_adjacency,
)


@dataclass(frozen=True)
class LocalTransitions:
    current: torch.Tensor  # [rollout*time,N], float64 binary states, shared read only.
    following: torch.Tensor  # Same layout, bool next states, shared read only.
    zero_state_count: int

    @property
    def healthy_count(self):
        """Legacy reporting attribute; counts current state zero, regardless of dynamics."""
        return self.zero_state_count

    @classmethod
    @torch.no_grad()
    def from_rollouts(cls, query: torch.Tensor, device=None):
        if query.ndim != 4 or query.shape[-1] != 1 or query.shape[2] < 2:
            raise ValueError("binary rollouts must have shape [R,N,T+1,1]")
        states = query.detach().to(device=device if device is not None else query.device)[..., 0]
        if not bool(((states == 0) | (states == 1)).all()):
            raise ValueError("local transition evaluation requires binary states")
        n = states.shape[1]
        current = states[:, :, :-1].permute(0, 2, 1).reshape(-1, n).to(dtype=torch.float64)
        following = states[:, :, 1:].permute(0, 2, 1).reshape(-1, n).to(dtype=torch.bool)
        if not current.numel():
            raise ValueError("transition fitting needs nonempty full Query observations")
        return cls(current, following, int((current == 0).sum().item()))


@dataclass(frozen=True)
class FrozenLocalTransitionTable:
    # Compact C[s,d,k,y]: key = s*Q + d*(d+1)//2 + k, Q=N*(N+1)//2.
    # Only keys with nonzero support are stored; all missing keys use p_base[s].
    feature_keys: torch.Tensor  # [H], sorted int64 keys.
    probabilities: torch.Tensor  # [H], float64 P(next=1).
    counts: torch.Tensor  # [H,2], int64 counts for next-state 0/1.
    support_counts: torch.Tensor  # [H], int64 C[...,0]+C[...,1].
    p_base: torch.Tensor  # [2], float64.
    log_one: torch.Tensor
    log_zero: torch.Tensor
    log_base_one: torch.Tensor
    log_base_zero: torch.Tensor
    alpha: float
    probability_clip: float
    transition_count: int
    statistics_backend: str
    num_nodes: int

    @property
    def feature_pair_count(self):
        return self.num_nodes * (self.num_nodes + 1) // 2

    @property
    def storage_bytes(self):
        return sum(value.numel() * value.element_size() for value in (
            self.feature_keys, self.probabilities, self.counts, self.support_counts,
            self.p_base, self.log_one, self.log_zero, self.log_base_one, self.log_base_zero,
        ))

    @classmethod
    @torch.no_grad()
    def fit(cls, query, initial, alpha=20.0, probability_clip=1e-6, chunk_size=4096):
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("empirical alpha must be finite and positive")
        if not 0 < probability_clip < .5:
            raise ValueError("probability_clip must be in (0,0.5)")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("empirical fit chunk_size must be a positive integer")
        validate_adjacency(initial)
        device = query.current.device
        n = query.current.shape[1]
        if initial.shape != (n, n):
            raise ValueError("initial graph and Query must have the same nodes")
        adjacency = initial.detach().to(device=device, dtype=torch.float64)
        degrees = adjacency.sum(dim=1).to(torch.int64)
        pair_count = n * (n + 1) // 2
        degree_offsets = (degrees * (degrees + 1) // 2)[None, :]
        # Triangular valid (d,k) indexing, rather than an N x N rectangular table.
        # N=1000: each of these fit-only int64 arrays is about 16 MB.
        counts_flat = torch.zeros(4 * pair_count, dtype=torch.int64, device=device)
        bin_edges = torch.arange(4 * pair_count + 1, dtype=torch.int64, device=device)
        for start in range(0, query.current.shape[0], chunk_size):
            current_chunk = query.current[start:start + chunk_size]
            following_chunk = query.following[start:start + chunk_size]
            neighbors = current_chunk @ adjacency.T
            features = (current_chunk.to(torch.int64) * pair_count
                        + degree_offsets + neighbors.to(torch.int64))
            bins = (features * 2 + following_chunk.to(torch.int64)).reshape(-1)
            ordered = torch.sort(bins).values
            boundaries = torch.searchsorted(ordered, bin_edges)
            counts_flat.add_(boundaries[1:] - boundaries[:-1])
            del current_chunk, following_chunk, neighbors, features, bins, ordered, boundaries
        dense_counts = counts_flat.reshape(2, pair_count, 2)
        totals = dense_counts.sum(dim=1).to(torch.float64)
        p_base = (totals[:, 1] + 1) / (totals.sum(dim=1) + 2)
        # Compression is done ONCE. Workers never own copies of this table.
        support_flat = dense_counts.sum(dim=2).reshape(-1)
        keys = support_flat.nonzero().flatten()
        counts = dense_counts.reshape(-1, 2).index_select(0, keys)
        support = support_flat.index_select(0, keys)
        prior = p_base.index_select(0, keys // pair_count)
        probabilities = (
            (counts[:, 1].to(torch.float64) + alpha * prior)
            / (support.to(torch.float64) + alpha)
        ).clamp(probability_clip, 1 - probability_clip)
        base = p_base.clamp(probability_clip, 1 - probability_clip)
        return cls(
            keys, probabilities, counts, support, p_base,
            probabilities.log(), torch.log1p(-probabilities), base.log(), torch.log1p(-base),
            float(alpha), float(probability_clip), query.current.numel(),
            f"torch_chunked_triangular_sparse_sort_searchsorted:{device}:chunk_size={chunk_size}", n,
        )

    def lookup(self, current, neighbors, degrees):
        """Frozen lookup for [M,U] observations and [U] candidate degrees."""
        keys = (current * self.feature_pair_count
                + (degrees * (degrees + 1) // 2)[None, :]
                + neighbors.to(torch.int64))
        positions = torch.searchsorted(self.feature_keys, keys.contiguous())
        # At least one feature is observed in a nonempty fit pool.
        safe = positions.clamp(max=self.feature_keys.numel() - 1)
        supported = ((positions < self.feature_keys.numel())
                     & (self.feature_keys[safe] == keys))
        support = torch.where(supported, self.support_counts[safe], 0)
        log_one = torch.where(supported, self.log_one[safe], self.log_base_one[current])
        log_zero = torch.where(supported, self.log_zero[safe], self.log_base_zero[current])
        return log_one, log_zero, support


@dataclass(frozen=True)
class LocalTransitionStatistics:
    counts: torch.Tensor  # [M,N], float64 integer neighbor-state-one counts.
    degrees: torch.Tensor  # [N], int64 candidate degrees.
    node_losses: torch.Tensor  # [N], float64 NLL sums over complete Query.

    def freeze(self):
        # Consumers never mutate PreparedScore payload tensors. Private full-score
        # statistics are independently allocated and never alias this payload.
        return self


class EmpiricalLocalTransitionScorer:
    """Frozen P(next state | own state, neighbor-state-one count, degree).

    No dynamics name, simulation parameters or structural labels are inputs.
    Workers share observations/table/prepared statistics, owning only caches,
    counters and affected-node temporaries.
    """
    def __init__(self, query, transition_table, max_evaluations=None,
                 incremental_nll_enabled=True):
        self.query = query if isinstance(query, LocalTransitions) else LocalTransitions.from_rollouts(query)
        self.device = self.query.current.device
        self.num_nodes = self.query.current.shape[1]
        self.transition_table = transition_table
        if transition_table.num_nodes != self.num_nodes:
            raise ValueError("transition table must match the global node count")
        tensors = (self.query.following, transition_table.feature_keys, transition_table.probabilities,
                   transition_table.counts, transition_table.support_counts, transition_table.p_base,
                   transition_table.log_one, transition_table.log_zero,
                   transition_table.log_base_one, transition_table.log_base_zero)
        if any(value.device != self.device for value in tensors):
            raise ValueError("Query and frozen transition table must share the scorer device")
        self.max_evaluations = max_evaluations
        self.incremental_nll_enabled = incremental_nll_enabled
        self.requests = self.hits = self.evaluations = self.preparations = 0
        self.incremental_nll_evaluation_count = self.full_nll_evaluation_count = 0
        self.gpu_evaluation_count = self.cpu_evaluation_count = 0
        self.cache = {}
        self._full_adjacency = None
        self._full_statistics = None
        self.total_feature_lookups = 0
        # Per-scorer diagnostic scalars only. Shared data/table are never changed.
        self._supported_lookups = torch.zeros((), dtype=torch.int64, device=self.device)
        self._support_sum = torch.zeros((), dtype=torch.int64, device=self.device)
        self._support_min = torch.full(
            (), torch.iinfo(torch.int64).max, dtype=torch.int64, device=self.device)

    @contextmanager
    def _execution_context(self):
        # Same default stream mechanism as before, including explicit device.
        if self.device.type == "cuda":
            with torch.cuda.device(self.device), torch.cuda.stream(torch.cuda.default_stream(self.device)):
                yield
        else:
            yield

    def _consume(self):
        if self.max_evaluations is not None and self.evaluations >= self.max_evaluations:
            raise BudgetExhausted
        self.evaluations += 1

    def _result(self, loss):
        if loss.device.type == "cuda":
            self.gpu_evaluation_count += 1
        elif loss.device.type == "cpu":
            self.cpu_evaluation_count += 1
        else:
            raise ValueError("empirical NLL supports only CPU or CUDA")
        return float(loss.item())

    def support_statistics(self):
        """Called only while the scorer is idle; no Query arrays leave device."""
        total = self.total_feature_lookups
        supported = int(self._supported_lookups.item()) if total else 0
        support_sum = int(self._support_sum.item()) if total else 0
        return {
            "total_feature_lookups": total,
            "supported_feature_lookups": supported,
            "zero_support_feature_lookups": total - supported,
            "feature_support_coverage": supported / total if total else 0.0,
            "minimum_feature_support": int(self._support_min.item()) if total else 0,
            "mean_feature_support": support_sum / total if total else 0.0,
            "feature_support_sum": support_sum,
        }

    def _adjacency(self, adjacency):
        if adjacency.device != self.device:
            raise ValueError(f"adjacency device {adjacency.device} differs from scorer device {self.device}")
        return adjacency.detach()

    def _node_losses(self, counts, degrees, nodes):
        current = self.query.current.index_select(1, nodes).to(torch.int64)
        following = self.query.following.index_select(1, nodes)
        log_one, log_zero, support = self.transition_table.lookup(current, counts, degrees)
        # Diagnostics count actual computed lookups, including zero-support
        # fallbacks. Cache hits and unchanged reused node losses add no lookups.
        self.total_feature_lookups += support.numel()
        self._supported_lookups = self._supported_lookups + (support > 0).sum()
        self._support_sum = self._support_sum + support.sum()
        self._support_min = torch.minimum(self._support_min, support.amin())
        return -torch.where(following, log_one, log_zero).sum(dim=0)

    def _build_statistics(self, adjacency):
        adjacency = self._adjacency(adjacency).to(torch.float64)
        counts = self.query.current @ adjacency.T
        degrees = adjacency.sum(dim=1).to(torch.int64)
        nodes = torch.arange(self.num_nodes, device=self.device)
        return LocalTransitionStatistics(counts, degrees, self._node_losses(counts, degrees, nodes))

    def _full_loss(self, adjacency):
        adjacency = self._adjacency(adjacency)
        node_losses = []
        for start in range(0, self.num_nodes, 64):
            nodes = torch.arange(start, min(start + 64, self.num_nodes), device=self.device)
            rows = adjacency.index_select(0, nodes).to(torch.float64)
            counts = self.query.current @ rows.T
            degrees = rows.sum(dim=1).to(torch.int64)
            node_losses.append(self._node_losses(counts, degrees, nodes))
        return torch.cat(node_losses).sum()

    @torch.no_grad()
    def prepare(self, adjacency):
        with self._execution_context():
            self._consume()
            statistics = self._build_statistics(adjacency).freeze()
            loss = self._result(statistics.node_losses.sum())
            cpu_adjacency = cpu_snapshot(adjacency)
            self.full_nll_evaluation_count += 1
            self.preparations += 1
            return PreparedScore(
                adjacency, None, None, None, loss, cpu_adjacency,
                int(cpu_adjacency.sum()), payload=statistics,
            )

    def _updated_statistics(self, statistics, changes):
        affected = sorted({node for u, v, _ in changes for node in (u, v)})
        positions = {node: index for index, node in enumerate(affected)}
        delta = [[0] * len(affected) for _ in affected]
        for u, v, sign in changes:
            delta[positions[v]][positions[u]] += sign
            delta[positions[u]][positions[v]] += sign
        nodes = torch.tensor(affected, dtype=torch.int64, device=self.device)
        weights = torch.tensor(delta, dtype=torch.float64, device=self.device)
        # Accumulate ALL changed edges before evaluating either feature or NLL.
        counts = (statistics.counts.index_select(1, nodes)
                  + self.query.current.index_select(1, nodes) @ weights)
        degrees = statistics.degrees.index_select(0, nodes) + weights.sum(dim=0).to(torch.int64)
        return nodes, counts, degrees, self._node_losses(counts, degrees, nodes)

    @staticmethod
    def _changes_between(base, candidate):
        delta = candidate - base
        edges = torch.triu(delta != 0, diagonal=1).nonzero()
        values = delta[edges[:, 0], edges[:, 1]].to(torch.int64)
        changes = torch.cat((edges, values[:, None]), dim=1).cpu().tolist()
        return tuple(tuple(int(value) for value in row) for row in changes)

    def score_edits(self, parent, edit_sequence):
        return self._score_changes(parent, edge_changes(parent.cpu_adjacency, edit_sequence))

    @torch.no_grad()
    def score(self, parent, candidate):
        with self._execution_context():
            self._adjacency(candidate)
            return self._score_changes(parent, self._changes_between(parent.adjacency, candidate))

    @torch.no_grad()
    def _score_changes(self, parent, changes):
        with self._execution_context():
            self.requests += 1
            key = (parent.cache_identity, changes)
            if key in self.cache:
                self.hits += 1
                return self.cache[key]
            if not changes:
                return parent.loss
            self._adjacency(parent.adjacency)
            self._consume()
            if self.incremental_nll_enabled:
                nodes, _, _, losses = self._updated_statistics(parent.payload, changes)
                loss = parent.loss + (
                    losses - parent.payload.node_losses.index_select(0, nodes)
                ).sum()
                self.incremental_nll_evaluation_count += 1
            else:
                candidate = parent.adjacency.clone()
                rows = torch.tensor([u for u, _, _ in changes], device=self.device)
                columns = torch.tensor([v for _, v, _ in changes], device=self.device)
                values = candidate.new_tensor([int(sign > 0) for _, _, sign in changes])
                candidate[rows, columns] = candidate[columns, rows] = values
                loss = self._full_loss(candidate)
                self.full_nll_evaluation_count += 1
            result = self._result(loss)
            self.cache[key] = result
            return result

    @torch.no_grad()
    def full_score(self, adjacency):
        """Exact global NLL with private statistics, separate from PreparedScore."""
        with self._execution_context():
            self._consume()
            adjacency = self._adjacency(adjacency)
            if not self.incremental_nll_enabled:
                loss = self._full_loss(adjacency)
            else:
                if self._full_statistics is None:
                    self._full_statistics = self._build_statistics(adjacency)
                else:
                    nodes = (adjacency != self._full_adjacency).any(dim=1).nonzero().flatten()
                    if nodes.numel():
                        delta = (
                            adjacency.index_select(0, nodes).index_select(1, nodes).to(torch.float64)
                            - self._full_adjacency.index_select(0, nodes).index_select(1, nodes).to(torch.float64)
                        )
                        counts = (
                            self._full_statistics.counts.index_select(1, nodes)
                            + self.query.current.index_select(1, nodes) @ delta.T
                        )
                        degrees = (self._full_statistics.degrees.index_select(0, nodes)
                                   + delta.sum(dim=1).to(torch.int64))
                        losses = self._node_losses(counts, degrees, nodes)
                        # Only private arrays are written, never shared payloads.
                        self._full_statistics.counts[:, nodes] = counts
                        self._full_statistics.degrees[nodes] = degrees
                        self._full_statistics.node_losses[nodes] = losses
                self._full_adjacency = adjacency
                loss = self._full_statistics.node_losses.sum()
            self.full_nll_evaluation_count += 1
            return self._result(loss)


# Import compatibility only: all aliases use the SAME generic (x,k,d) evaluator.
SISTransitions = LocalTransitions
FrozenTransitionTable = FrozenLocalTransitionTable
SISTransitionStatistics = LocalTransitionStatistics
EmpiricalSISTransitionScorer = EmpiricalLocalTransitionScorer
