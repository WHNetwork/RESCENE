"""Fixed Rank-based Structural Scorer constructed purely from observed dynamics.

Given binary trajectory observations X of shape [R, N, T+1, 1], this scorer builds
a frozen, graph-independent pairwise comparison set P_i for every node i:
    (p, q) in P_i  <=>  X_i(p) = X_i(q), X_i(p+1) = 1, X_i(q+1) = 0,
                        and rollout(p) != rollout(q).

For any candidate undirected adjacency matrix A, k_i(t; A) = sum_j A_ij * X_j(t):
    score(p, q; A) = 1.0  if k_i(p; A) > k_i(q; A)
                   = 0.5  if k_i(p; A) = k_i(q; A)
                   = 0.0  if k_i(p; A) < k_i(q; A)
    S_i(A) = sum_{(p,q) in P_i} score(p, q; A) / |P_i|
    S(A)   = mean_{i : |P_i| > 0} S_i(A)   in [0, 1].

Exact cross-rollout win/tie counts are computed via integer histograms and
cumulative sums (all pairs minus same-rollout pairs), preserving 100% mathematical
equivalence to explicit pairwise enumeration without sampling, priors, or penalties.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


def _to_cpu_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def validate_binary_adjacency(adjacency: np.ndarray, num_nodes: int) -> None:
    """Validate that an adjacency matrix is binary, symmetric, and zero-diagonal."""
    if (
        adjacency.ndim != 2
        or adjacency.shape != (num_nodes, num_nodes)
        or not np.array_equal(adjacency, adjacency.T)
        or np.any(np.diag(adjacency) != 0)
        or not np.all((adjacency == 0) | (adjacency == 1))
    ):
        raise ValueError(
            f"expected a binary symmetric zero-diagonal ({num_nodes}, {num_nodes}) adjacency matrix"
        )


@dataclass(frozen=True)
class _NodeStateComparisonGroup:
    """Frozen comparison index structure for one (node_i, current_state_s) group."""

    node: int
    state: int
    pair_count: int
    up_t: np.ndarray        # [M_up], int64 transition row indices with X_i=s, Y_i=1.
    down_t: np.ndarray      # [M_down], int64 transition row indices with X_i=s, Y_i=0.
    num_subgroups: int      # Number of rollouts containing BOTH up and down transitions.
    sub_up_t: np.ndarray    # [M_sub_up], int64 transition rows in active same-rollout subgroups.
    sub_up_id: np.ndarray   # [M_sub_up], int64 local subgroup IDs in 0..num_subgroups-1.
    sub_down_t: np.ndarray  # [M_sub_down], int64 transition rows in active same-rollout subgroups.
    sub_down_id: np.ndarray  # [M_sub_down], int64 local subgroup IDs in 0..num_subgroups-1.


@dataclass
class RankGraphState:
    """Mutable graph-dependent cache for fast exact single-edge incremental updates.

    Only graph-dependent counts and node scores are mutable here; the scorer's
    underlying observation transitions and comparison sets remain permanently frozen.
    """

    adjacency: np.ndarray     # [N, N], uint8 binary symmetric zero-diagonal adjacency.
    k_counts: np.ndarray      # [M, N], int64 active neighbor counts K = X @ A.T.
    node_scores: np.ndarray   # [N], float64 node rank scores (NaN for invalid nodes).
    graph_score: float | None


class FixedRankStructuralScorer:
    """Frozen non-parametric rank-consistency structural scorer in [0, 1]."""

    def __init__(self, rollouts: torch.Tensor | np.ndarray) -> None:
        raw = _to_cpu_numpy(rollouts)
        if raw.ndim != 4 or raw.shape[-1] != 1 or raw.shape[2] < 2:
            raise ValueError("rollouts must have shape [R, N, T+1, 1] with T+1 >= 2")
        states = raw[..., 0]
        if not np.all((states == 0) | (states == 1)):
            raise ValueError("FixedRankStructuralScorer requires binary {0, 1} states")

        # Match reference layout: z has shape [R, T+1, N]; slice within each rollout only.
        z = states.astype(np.int64, copy=False).transpose(0, 2, 1)
        num_rollouts, steps_plus_one, num_nodes = z.shape
        steps_per_rollout = steps_plus_one - 1
        if num_rollouts < 1 or num_nodes < 2 or steps_per_rollout < 1:
            raise ValueError("rollouts require R >= 1, N >= 2, and at least one transition per rollout")

        x_int = z[:, :-1, :].reshape(-1, num_nodes).astype(np.int64, copy=True)
        y_int = z[:, 1:, :].reshape(-1, num_nodes).astype(np.int64, copy=True)
        x_float = x_int.astype(np.float64, copy=True)
        trajectory = np.repeat(np.arange(num_rollouts, dtype=np.int64), steps_per_rollout)

        for arr in (x_int, y_int, x_float, trajectory):
            arr.setflags(write=False)

        self.num_rollouts = int(num_rollouts)
        self.num_nodes = int(num_nodes)
        self.steps_per_rollout = int(steps_per_rollout)
        self.num_transitions = int(x_int.shape[0])
        self._x_int = x_int
        self._y_int = y_int
        self._x_float = x_float
        self._trajectory = trajectory

        # Build permanently frozen comparison structures independently for s=0 and s=1 per node.
        node_groups: list[list[_NodeStateComparisonGroup]] = [[] for _ in range(num_nodes)]
        node_pair_counts = np.zeros(num_nodes, dtype=np.int64)
        node_state_pair_counts = np.zeros((num_nodes, 2), dtype=np.int64)

        all_up_t_parts: list[np.ndarray] = []
        all_up_node_parts: list[np.ndarray] = []
        all_up_group_parts: list[np.ndarray] = []

        all_down_t_parts: list[np.ndarray] = []
        all_down_node_parts: list[np.ndarray] = []
        all_down_group_parts: list[np.ndarray] = []

        sub_up_t_parts: list[np.ndarray] = []
        sub_up_node_parts: list[np.ndarray] = []
        sub_up_id_parts: list[np.ndarray] = []

        sub_down_t_parts: list[np.ndarray] = []
        sub_down_node_parts: list[np.ndarray] = []
        sub_down_id_parts: list[np.ndarray] = []

        group_to_node_list: list[int] = []
        sub_to_group_list: list[int] = []
        global_group_id = 0
        global_subgroup_id = 0

        for node in range(num_nodes):
            x_col = x_int[:, node]
            y_col = y_int[:, node]
            for state in (0, 1):
                in_state = x_col == state
                up_t = np.flatnonzero(in_state & (y_col == 1)).astype(np.int64)
                down_t = np.flatnonzero(in_state & (y_col == 0)).astype(np.int64)
                if up_t.size == 0 or down_t.size == 0:
                    continue

                up_r = trajectory[up_t]
                down_r = trajectory[down_t]
                up_per_r = np.bincount(up_r, minlength=num_rollouts)
                down_per_r = np.bincount(down_r, minlength=num_rollouts)
                same_traj_pairs = int((up_per_r * down_per_r).sum(dtype=np.int64))
                cross_pairs = int(up_t.size) * int(down_t.size) - same_traj_pairs
                if cross_pairs <= 0:
                    continue

                active_rollouts = np.flatnonzero((up_per_r > 0) & (down_per_r > 0))
                num_sub = int(active_rollouts.size)
                if num_sub > 0:
                    remap = np.full(num_rollouts, -1, dtype=np.int64)
                    remap[active_rollouts] = np.arange(num_sub, dtype=np.int64)
                    up_local = remap[up_r]
                    down_local = remap[down_r]
                    up_keep = up_local >= 0
                    down_keep = down_local >= 0
                    loc_sub_up_t = up_t[up_keep].copy()
                    loc_sub_up_id = up_local[up_keep].copy()
                    loc_sub_down_t = down_t[down_keep].copy()
                    loc_sub_down_id = down_local[down_keep].copy()

                    sub_up_t_parts.append(loc_sub_up_t)
                    sub_up_node_parts.append(np.full(loc_sub_up_t.size, node, dtype=np.int64))
                    sub_up_id_parts.append(loc_sub_up_id + global_subgroup_id)

                    sub_down_t_parts.append(loc_sub_down_t)
                    sub_down_node_parts.append(np.full(loc_sub_down_t.size, node, dtype=np.int64))
                    sub_down_id_parts.append(loc_sub_down_id + global_subgroup_id)

                    sub_to_group_list.extend([global_group_id] * num_sub)
                    global_subgroup_id += num_sub
                else:
                    loc_sub_up_t = np.empty(0, dtype=np.int64)
                    loc_sub_up_id = np.empty(0, dtype=np.int64)
                    loc_sub_down_t = np.empty(0, dtype=np.int64)
                    loc_sub_down_id = np.empty(0, dtype=np.int64)

                for arr in (
                    up_t,
                    down_t,
                    loc_sub_up_t,
                    loc_sub_up_id,
                    loc_sub_down_t,
                    loc_sub_down_id,
                ):
                    arr.setflags(write=False)

                node_groups[node].append(
                    _NodeStateComparisonGroup(
                        node=node,
                        state=state,
                        pair_count=cross_pairs,
                        up_t=up_t,
                        down_t=down_t,
                        num_subgroups=num_sub,
                        sub_up_t=loc_sub_up_t,
                        sub_up_id=loc_sub_up_id,
                        sub_down_t=loc_sub_down_t,
                        sub_down_id=loc_sub_down_id,
                    )
                )
                node_pair_counts[node] += cross_pairs
                node_state_pair_counts[node, state] = cross_pairs

                all_up_t_parts.append(up_t)
                all_up_node_parts.append(np.full(up_t.size, node, dtype=np.int64))
                all_up_group_parts.append(np.full(up_t.size, global_group_id, dtype=np.int64))

                all_down_t_parts.append(down_t)
                all_down_node_parts.append(np.full(down_t.size, node, dtype=np.int64))
                all_down_group_parts.append(np.full(down_t.size, global_group_id, dtype=np.int64))

                group_to_node_list.append(node)
                global_group_id += 1

        self._node_groups: tuple[tuple[_NodeStateComparisonGroup, ...], ...] = tuple(
            tuple(groups) for groups in node_groups
        )
        node_pair_counts.setflags(write=False)
        node_state_pair_counts.setflags(write=False)
        self.node_pair_counts = node_pair_counts
        self.node_state_pair_counts = node_state_pair_counts

        valid_mask = node_pair_counts > 0
        valid_mask.setflags(write=False)
        valid_nodes = np.flatnonzero(valid_mask).astype(np.int64)
        valid_nodes.setflags(write=False)
        self.valid_node_mask = valid_mask
        self.valid_nodes = valid_nodes
        self.num_valid_nodes = int(valid_nodes.size)
        self.total_comparison_pairs = int(node_pair_counts.sum(dtype=np.int64))

        self._num_groups = global_group_id
        self._num_subgroups = global_subgroup_id

        def _freeze_concat(parts: list[np.ndarray]) -> np.ndarray:
            arr = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
            arr.setflags(write=False)
            return arr

        self._all_up_t = _freeze_concat(all_up_t_parts)
        self._all_up_node = _freeze_concat(all_up_node_parts)
        self._all_up_group = _freeze_concat(all_up_group_parts)

        self._all_down_t = _freeze_concat(all_down_t_parts)
        self._all_down_node = _freeze_concat(all_down_node_parts)
        self._all_down_group = _freeze_concat(all_down_group_parts)

        self._sub_up_t = _freeze_concat(sub_up_t_parts)
        self._sub_up_node = _freeze_concat(sub_up_node_parts)
        self._sub_up_id = _freeze_concat(sub_up_id_parts)

        self._sub_down_t = _freeze_concat(sub_down_t_parts)
        self._sub_down_node = _freeze_concat(sub_down_node_parts)
        self._sub_down_id = _freeze_concat(sub_down_id_parts)

        self._group_to_node = np.asarray(group_to_node_list, dtype=np.int64)
        self._sub_to_group = np.asarray(sub_to_group_list, dtype=np.int64)
        self._group_to_node.setflags(write=False)
        self._sub_to_group.setflags(write=False)

    @property
    def has_sufficient_evidence(self) -> bool:
        return self.num_valid_nodes > 0

    @property
    def status(self) -> str:
        return "ok" if self.has_sufficient_evidence else "insufficient_evidence"

    def evidence_summary(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "has_sufficient_evidence": self.has_sufficient_evidence,
            "num_rollouts": self.num_rollouts,
            "steps_per_rollout": self.steps_per_rollout,
            "num_transitions": self.num_transitions,
            "num_nodes": self.num_nodes,
            "num_valid_nodes": self.num_valid_nodes,
            "num_skipped_nodes": self.num_nodes - self.num_valid_nodes,
            "total_comparison_pairs": self.total_comparison_pairs,
            "state0_comparison_pairs": int(self.node_state_pair_counts[:, 0].sum(dtype=np.int64)),
            "state1_comparison_pairs": int(self.node_state_pair_counts[:, 1].sum(dtype=np.int64)),
        }

    def _validated_adjacency(self, adjacency: torch.Tensor | np.ndarray) -> np.ndarray:
        adj = _to_cpu_numpy(adjacency)
        validate_binary_adjacency(adj, self.num_nodes)
        return adj

    def _compute_k_matrix(self, adj: np.ndarray) -> np.ndarray:
        adj_f64 = adj.astype(np.float64, copy=False)
        return np.rint(self._x_float @ adj_f64.T).astype(np.int64)

    def _node_scores_from_k(self, k_counts: np.ndarray) -> np.ndarray:
        """Vectorized exact node scores across all valid nodes using 1-D integer bincounts."""
        scores = np.full(self.num_nodes, np.nan, dtype=np.float64)
        if self._num_groups == 0:
            return scores

        k_up = k_counts[self._all_up_t, self._all_up_node]
        k_down = k_counts[self._all_down_t, self._all_down_node]
        num_bins = max(int(k_up.max()), int(k_down.max())) + 1
        g_count = self._num_groups

        h_up = np.bincount(
            self._all_up_group * num_bins + k_up,
            minlength=g_count * num_bins,
        ).reshape(g_count, num_bins)
        h_down = np.bincount(
            self._all_down_group * num_bins + k_down,
            minlength=g_count * num_bins,
        ).reshape(g_count, num_bins)

        c_down = np.zeros_like(h_down)
        if num_bins > 1:
            c_down[:, 1:] = np.cumsum(h_down[:, :-1], axis=1)

        w_group = (h_up * c_down).sum(axis=1, dtype=np.int64)
        t_group = (h_up * h_down).sum(axis=1, dtype=np.int64)

        if self._num_subgroups > 0:
            sg_count = self._num_subgroups
            sk_up = k_counts[self._sub_up_t, self._sub_up_node]
            sk_down = k_counts[self._sub_down_t, self._sub_down_node]
            sh_up = np.bincount(
                self._sub_up_id * num_bins + sk_up,
                minlength=sg_count * num_bins,
            ).reshape(sg_count, num_bins)
            sh_down = np.bincount(
                self._sub_down_id * num_bins + sk_down,
                minlength=sg_count * num_bins,
            ).reshape(sg_count, num_bins)

            sc_down = np.zeros_like(sh_down)
            if num_bins > 1:
                sc_down[:, 1:] = np.cumsum(sh_down[:, :-1], axis=1)

            sw = (sh_up * sc_down).sum(axis=1, dtype=np.int64)
            st = (sh_up * sh_down).sum(axis=1, dtype=np.int64)

            w_same = np.zeros(g_count, dtype=np.int64)
            t_same = np.zeros(g_count, dtype=np.int64)
            np.add.at(w_same, self._sub_to_group, sw)
            np.add.at(t_same, self._sub_to_group, st)
            w_group = w_group - w_same
            t_group = t_group - t_same

        w_node = np.zeros(self.num_nodes, dtype=np.int64)
        t_node = np.zeros(self.num_nodes, dtype=np.int64)
        np.add.at(w_node, self._group_to_node, w_group)
        np.add.at(t_node, self._group_to_node, t_group)

        mask = self.valid_node_mask
        scores[mask] = (2 * w_node[mask] + t_node[mask]) / (
            2.0 * self.node_pair_counts[mask].astype(np.float64)
        )
        return scores

    def _single_node_score_from_k_column(self, node: int, k_col: np.ndarray) -> float:
        """Exact single-node score S_i(A) from one [M] neighbor-count column."""
        total_pairs = int(self.node_pair_counts[node])
        if total_pairs == 0:
            return float("nan")

        w_total = 0
        t_total = 0
        for rec in self._node_groups[node]:
            k_up = k_col[rec.up_t]
            k_down = k_col[rec.down_t]
            num_bins = max(int(k_up.max()), int(k_down.max())) + 1

            h_up = np.bincount(k_up, minlength=num_bins)
            h_down = np.bincount(k_down, minlength=num_bins)
            c_down = np.zeros(num_bins, dtype=np.int64)
            if num_bins > 1:
                c_down[1:] = np.cumsum(h_down[:-1])

            w_state = int((h_up * c_down).sum(dtype=np.int64))
            t_state = int((h_up * h_down).sum(dtype=np.int64))

            if rec.num_subgroups > 0:
                sg = rec.num_subgroups
                sh_up = np.bincount(
                    rec.sub_up_id * num_bins + k_col[rec.sub_up_t],
                    minlength=sg * num_bins,
                ).reshape(sg, num_bins)
                sh_down = np.bincount(
                    rec.sub_down_id * num_bins + k_col[rec.sub_down_t],
                    minlength=sg * num_bins,
                ).reshape(sg, num_bins)
                sc_down = np.zeros_like(sh_down)
                if num_bins > 1:
                    sc_down[:, 1:] = np.cumsum(sh_down[:, :-1], axis=1)
                w_state -= int((sh_up * sc_down).sum(dtype=np.int64))
                t_state -= int((sh_up * sh_down).sum(dtype=np.int64))

            w_total += w_state
            t_total += t_state

        return (2 * w_total + t_total) / (2.0 * float(total_pairs))

    def _single_node_batch_scores_from_k(
        self,
        node: int,
        k_cols: np.ndarray,
        chunk_size: int = 256,
    ) -> np.ndarray:
        """Vectorized exact scores S_node for a batch of [M, P] active-neighbor count columns."""
        num_queries = int(k_cols.shape[1])
        if num_queries == 0:
            return np.empty(0, dtype=np.float64)
        total_pairs = int(self.node_pair_counts[node])
        if total_pairs == 0:
            return np.full(num_queries, np.nan, dtype=np.float64)
        if chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")

        out = np.empty(num_queries, dtype=np.float64)
        groups = self._node_groups[node]
        denom = 2.0 * float(total_pairs)

        for start in range(0, num_queries, chunk_size):
            end = min(start + chunk_size, num_queries)
            batch_len = end - start
            sub_k = k_cols[:, start:end]
            col_ids = np.arange(batch_len, dtype=np.int64)
            w_total = np.zeros(batch_len, dtype=np.int64)
            t_total = np.zeros(batch_len, dtype=np.int64)

            for rec in groups:
                k_up = sub_k[rec.up_t, :]
                k_down = sub_k[rec.down_t, :]
                if int(k_up.min()) < 0 or int(k_down.min()) < 0:
                    raise ValueError("active neighbor counts must be non-negative")
                num_bins = max(int(k_up.max()), int(k_down.max())) + 1

                flat_up = (col_ids[None, :] * num_bins + k_up).ravel()
                flat_down = (col_ids[None, :] * num_bins + k_down).ravel()
                h_up = np.bincount(flat_up, minlength=batch_len * num_bins).reshape(batch_len, num_bins)
                h_down = np.bincount(flat_down, minlength=batch_len * num_bins).reshape(batch_len, num_bins)

                c_down = np.zeros_like(h_down)
                if num_bins > 1:
                    c_down[:, 1:] = np.cumsum(h_down[:, :-1], axis=1)

                w_state = (h_up * c_down).sum(axis=1, dtype=np.int64)
                t_state = (h_up * h_down).sum(axis=1, dtype=np.int64)

                if rec.num_subgroups > 0:
                    sg = rec.num_subgroups
                    sk_up = sub_k[rec.sub_up_t, :]
                    sk_down = sub_k[rec.sub_down_t, :]
                    sflat_up = (
                        (col_ids[None, :] * sg + rec.sub_up_id[:, None]) * num_bins + sk_up
                    ).ravel()
                    sflat_down = (
                        (col_ids[None, :] * sg + rec.sub_down_id[:, None]) * num_bins + sk_down
                    ).ravel()
                    sh_up = np.bincount(
                        sflat_up,
                        minlength=batch_len * sg * num_bins,
                    ).reshape(batch_len, sg, num_bins)
                    sh_down = np.bincount(
                        sflat_down,
                        minlength=batch_len * sg * num_bins,
                    ).reshape(batch_len, sg, num_bins)

                    sc_down = np.zeros_like(sh_down)
                    if num_bins > 1:
                        sc_down[:, :, 1:] = np.cumsum(sh_down[:, :, :-1], axis=2)

                    w_state = w_state - (sh_up * sc_down).sum(axis=(1, 2), dtype=np.int64)
                    t_state = t_state - (sh_up * sh_down).sum(axis=(1, 2), dtype=np.int64)

                w_total += w_state
                t_total += t_state

            out[start:end] = (2 * w_total + t_total) / denom

        return out

    def single_node_perturbed_scores(
        self,
        state: RankGraphState,
        node: int,
        neighbor_nodes: np.ndarray,
        deltas: np.ndarray,
        chunk_size: int = 256,
    ) -> np.ndarray:
        """Compute exact perturbed scores for one fixed node across P candidate neighbor edits."""
        node = int(node)
        neighbors = np.asarray(neighbor_nodes, dtype=np.int64)
        delta_arr = np.asarray(deltas, dtype=np.int64)
        if neighbors.ndim != 1 or delta_arr.ndim != 1 or neighbors.shape != delta_arr.shape:
            raise ValueError("neighbor_nodes and deltas must be 1-D arrays of identical length")
        num_queries = int(neighbors.size)
        if num_queries == 0:
            return np.empty(0, dtype=np.float64)
        if not self.valid_node_mask[node]:
            return np.full(num_queries, np.nan, dtype=np.float64)
        if chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")

        base_col = state.k_counts[:, [node]]
        out = np.empty(num_queries, dtype=np.float64)
        for start in range(0, num_queries, chunk_size):
            end = min(start + chunk_size, num_queries)
            sub_neighbors = neighbors[start:end]
            sub_deltas = delta_arr[start:end]
            sub_k = base_col + self._x_int[:, sub_neighbors] * sub_deltas[None, :]
            out[start:end] = self._single_node_batch_scores_from_k(
                node,
                sub_k,
                chunk_size=end - start,
            )
        return out

    def all_nodes_perturbed_by_source(
        self,
        state: RankGraphState,
        source_node: int,
        deltas_per_node: np.ndarray,
    ) -> np.ndarray:
        """Compute exact perturbed scores for all N nodes when each node w is edited against source_node."""
        source_node = int(source_node)
        delta_row = np.asarray(deltas_per_node, dtype=np.int64)
        if delta_row.shape != (self.num_nodes,):
            raise ValueError(f"deltas_per_node must have shape ({self.num_nodes},)")
        k_perturbed = state.k_counts + self._x_int[:, [source_node]] * delta_row[None, :]
        if int(k_perturbed.min()) < 0:
            raise ValueError("perturbed active neighbor counts must be non-negative")
        return self._node_scores_from_k(k_perturbed)

    def batch_edge_gains(
        self,
        adjacency: torch.Tensor | np.ndarray | RankGraphState,
        edge_u: np.ndarray,
        edge_v: np.ndarray,
        deltas: np.ndarray | None = None,
        chunk_size: int = 256,
    ) -> np.ndarray | None:
        """Compute exact single-edge gains S(A') - S(A) for a batch of undirected pairs (u, v)."""
        state = adjacency if isinstance(adjacency, RankGraphState) else self.prepare_state(adjacency)
        u_arr = np.asarray(edge_u, dtype=np.int64)
        v_arr = np.asarray(edge_v, dtype=np.int64)
        if u_arr.ndim != 1 or v_arr.ndim != 1 or u_arr.shape != v_arr.shape:
            raise ValueError("edge_u and edge_v must be 1-D arrays of identical length")
        if np.any((u_arr < 0) | (u_arr >= self.num_nodes) | (v_arr < 0) | (v_arr >= self.num_nodes) | (u_arr == v_arr)):
            raise ValueError("invalid undirected edge endpoints in batch_edge_gains")

        current_vals = state.adjacency[u_arr, v_arr].astype(np.int64)
        if deltas is None:
            d_arr = np.where(current_vals == 1, -1, 1).astype(np.int64)
        else:
            d_arr = np.asarray(deltas, dtype=np.int64)
            if d_arr.shape != u_arr.shape or np.any((d_arr != -1) & (d_arr != 1)):
                raise ValueError("deltas must be a 1-D array of -1 (REMOVE) or +1 (ADD)")
            if np.any((d_arr == 1) & (current_vals != 0)) or np.any((d_arr == -1) & (current_vals != 1)):
                raise ValueError("deltas conflict with current edge presence in state.adjacency")

        if not self.has_sufficient_evidence:
            return None
        num_edges = int(u_arr.size)
        if num_edges == 0:
            return np.empty(0, dtype=np.float64)

        delta_u = np.zeros(num_edges, dtype=np.float64)
        delta_v = np.zeros(num_edges, dtype=np.float64)

        # Group the 2*E endpoint perturbations by valid target node for vectorized evaluation.
        targets = np.concatenate([u_arr, v_arr])
        neighbors = np.concatenate([v_arr, u_arr])
        pert_deltas = np.concatenate([d_arr, d_arr])
        edge_slots = np.concatenate([
            np.arange(num_edges, dtype=np.int64),
            np.arange(num_edges, dtype=np.int64) + num_edges,
        ])

        valid_targets_mask = self.valid_node_mask[targets]
        if np.any(valid_targets_mask):
            vt = targets[valid_targets_mask]
            vn = neighbors[valid_targets_mask]
            vd = pert_deltas[valid_targets_mask]
            vs = edge_slots[valid_targets_mask]

            order = np.argsort(vt, kind="mergesort")
            vt = vt[order]
            vn = vn[order]
            vd = vd[order]
            vs = vs[order]

            unique_nodes, split_starts = np.unique(vt, return_index=True)
            split_ends = np.append(split_starts[1:], vt.size)
            combined_deltas = np.zeros(2 * num_edges, dtype=np.float64)

            for node_id, s_idx, e_idx in zip(unique_nodes, split_starts, split_ends):
                node_int = int(node_id)
                new_scores = self.single_node_perturbed_scores(
                    state,
                    node_int,
                    vn[s_idx:e_idx],
                    vd[s_idx:e_idx],
                    chunk_size=chunk_size,
                )
                combined_deltas[vs[s_idx:e_idx]] = new_scores - float(state.node_scores[node_int])

            delta_u = combined_deltas[:num_edges]
            delta_v = combined_deltas[num_edges:]

        return (delta_u + delta_v) / float(self.num_valid_nodes)

    def node_scores(self, adjacency: torch.Tensor | np.ndarray) -> np.ndarray:
        """Return per-node rank scores S_i(A) of shape [N] (NaN for nodes without valid pairs)."""
        adj = self._validated_adjacency(adjacency)
        k_counts = self._compute_k_matrix(adj)
        return self._node_scores_from_k(k_counts)

    def score(self, adjacency: torch.Tensor | np.ndarray) -> float | None:
        """Return full-graph rank score S(A) in [0, 1], or None if evidence is insufficient."""
        adj = self._validated_adjacency(adjacency)
        if not self.has_sufficient_evidence:
            return None
        scores = self._node_scores_from_k(self._compute_k_matrix(adj))
        return float(scores[self.valid_node_mask].mean(dtype=np.float64))

    def prepare_state(self, adjacency: torch.Tensor | np.ndarray) -> RankGraphState:
        """Initialize a mutable graph-state cache for exact incremental single-edge updates."""
        adj = self._validated_adjacency(adjacency).astype(np.uint8, copy=True)
        k_counts = self._compute_k_matrix(adj)
        scores = self._node_scores_from_k(k_counts)
        graph_score = (
            float(scores[self.valid_node_mask].mean(dtype=np.float64))
            if self.has_sufficient_evidence
            else None
        )
        return RankGraphState(
            adjacency=adj,
            k_counts=k_counts,
            node_scores=scores,
            graph_score=graph_score,
        )

    def _validate_edge_edit(self, adj: np.ndarray, u: int, v: int, delta: int) -> None:
        if delta not in (-1, 1):
            raise ValueError("delta must be -1 (REMOVE) or +1 (ADD)")
        if not (0 <= u < self.num_nodes and 0 <= v < self.num_nodes) or u == v:
            raise ValueError(f"invalid undirected endpoints ({u}, {v}) for N={self.num_nodes}")
        current = int(adj[u, v])
        if delta == 1 and current != 0:
            raise ValueError(f"cannot ADD existing edge ({u}, {v})")
        if delta == -1 and current != 1:
            raise ValueError(f"cannot REMOVE non-existent edge ({u}, {v})")

    def edge_gain(
        self,
        adjacency: torch.Tensor | np.ndarray | RankGraphState,
        u: int,
        v: int,
        delta: int,
    ) -> float | None:
        """Compute exact single-edge rank gain (S(A') - S(A)) touching only endpoints u and v."""
        u = int(u)
        v = int(v)
        delta = int(delta)

        if isinstance(adjacency, RankGraphState):
            adj = adjacency.adjacency
            self._validate_edge_edit(adj, u, v, delta)
            if not self.has_sufficient_evidence:
                return None
            k_u_before = adjacency.k_counts[:, u]
            k_v_before = adjacency.k_counts[:, v]
            s_u_before = float(adjacency.node_scores[u])
            s_v_before = float(adjacency.node_scores[v])
        else:
            adj = self._validated_adjacency(adjacency)
            self._validate_edge_edit(adj, u, v, delta)
            if not self.has_sufficient_evidence:
                return None
            k_u_before = np.rint(self._x_float @ adj[u].astype(np.float64, copy=False)).astype(np.int64)
            k_v_before = np.rint(self._x_float @ adj[v].astype(np.float64, copy=False)).astype(np.int64)
            s_u_before = self._single_node_score_from_k_column(u, k_u_before)
            s_v_before = self._single_node_score_from_k_column(v, k_v_before)

        delta_u = 0.0
        if self.valid_node_mask[u]:
            k_u_after = k_u_before + delta * self._x_int[:, v]
            s_u_after = self._single_node_score_from_k_column(u, k_u_after)
            delta_u = s_u_after - s_u_before

        delta_v = 0.0
        if self.valid_node_mask[v]:
            k_v_after = k_v_before + delta * self._x_int[:, u]
            s_v_after = self._single_node_score_from_k_column(v, k_v_after)
            delta_v = s_v_after - s_v_before

        return (delta_u + delta_v) / float(self.num_valid_nodes)

    def apply_edge_edit_inplace(
        self,
        state: RankGraphState,
        u: int,
        v: int,
        delta: int,
    ) -> dict[str, float | None]:
        """Apply one undirected edge edit (+1 ADD or -1 REMOVE) in-place with exact local update."""
        u = int(u)
        v = int(v)
        delta = int(delta)
        self._validate_edge_edit(state.adjacency, u, v, delta)

        score_before = state.graph_score
        new_edge_val = 1 if delta == 1 else 0
        state.adjacency[u, v] = new_edge_val
        state.adjacency[v, u] = new_edge_val

        state.k_counts[:, u] += delta * self._x_int[:, v]
        state.k_counts[:, v] += delta * self._x_int[:, u]

        if not self.has_sufficient_evidence:
            return {
                "score_before": None,
                "score_after": None,
                "rank_gain": None,
            }

        delta_u = 0.0
        if self.valid_node_mask[u]:
            s_u_old = float(state.node_scores[u])
            s_u_new = self._single_node_score_from_k_column(u, state.k_counts[:, u])
            state.node_scores[u] = s_u_new
            delta_u = s_u_new - s_u_old

        delta_v = 0.0
        if self.valid_node_mask[v]:
            s_v_old = float(state.node_scores[v])
            s_v_new = self._single_node_score_from_k_column(v, state.k_counts[:, v])
            state.node_scores[v] = s_v_new
            delta_v = s_v_new - s_v_old

        gain = (delta_u + delta_v) / float(self.num_valid_nodes)
        score_after = float(state.node_scores[self.valid_node_mask].mean(dtype=np.float64))
        state.graph_score = score_after
        return {
            "score_before": score_before,
            "score_after": score_after,
            "rank_gain": gain,
        }
