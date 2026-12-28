"""Rank-Guided Greedy Edge Flip structural refinement using a frozen rank scorer.

Starting from an initial binary undirected graph A0 and a permanently frozen
FixedRankStructuralScorer built solely from observed dynamics trajectories,
this module unifies edge deletions and additions into single-pair Edge Flips
across all N * (N - 1) / 2 undirected node pairs (u < v):
    - If A[u, v] == 1: candidate operation is REMOVE (delta = -1)
    - If A[u, v] == 0: candidate operation is ADD    (delta = +1)

At each iteration, the pair (u*, v*) maximizing Gain(u, v) = S(A') - S(A)
(ties broken deterministically in lexicographical order of (u, v)) is accepted
if and only if Gain(u*, v*) > 1e-12, updating only the at most 2N - 3 affected
candidate pairs incident to u* or v*.

No ground-truth labels, edge/degree priors, dynamics equations/labels, initial
logits, Platt scaling, or held-out Independent Set scores ever enter this module.
"""
from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import torch

from modeling.rank_structural_scorer import (
    FixedRankStructuralScorer,
    RankGraphState,
    validate_binary_adjacency,
)


FLIP_GAIN_TOLERANCE: float = 1e-12


def _to_binary_uint8_adjacency(
    adjacency: torch.Tensor | np.ndarray,
    num_nodes: int,
) -> np.ndarray:
    if isinstance(adjacency, torch.Tensor):
        raw = adjacency.detach().cpu().numpy()
    else:
        raw = np.asarray(adjacency)
    validate_binary_adjacency(raw, num_nodes)
    return raw.astype(np.uint8, copy=True)


def _update_incident_flip_gains(
    scorer: FixedRankStructuralScorer,
    state: RankGraphState,
    pair_gains: np.ndarray,
    pair_index_matrix: np.ndarray,
    u: int,
    v: int,
    all_nodes: np.ndarray,
    edge_chunk_size: int,
) -> None:
    """Recompute exact flip gains for the 2N - 3 undirected pairs incident to u or v."""
    denom = float(scorer.num_valid_nodes)

    # 1. All N - 1 pairs (u, w) with w != u (includes (u, v) with its newly reversed direction).
    others_u = all_nodes[all_nodes != u]
    if others_u.size > 0:
        deltas_u = np.where(state.adjacency[u] == 1, -1, 1).astype(np.int64)
        deltas_u[u] = 0

        if scorer.valid_node_mask[u]:
            s_u_after = scorer.single_node_perturbed_scores(
                state,
                u,
                others_u,
                deltas_u[others_u],
                chunk_size=edge_chunk_size,
            )
            delta_u_part = s_u_after - float(state.node_scores[u])
        else:
            delta_u_part = np.zeros(others_u.size, dtype=np.float64)

        s_all_by_u = scorer.all_nodes_perturbed_by_source(state, u, deltas_u)
        valid_others_u = scorer.valid_node_mask[others_u]
        delta_w_part = np.zeros(others_u.size, dtype=np.float64)
        if np.any(valid_others_u):
            valid_w_u = others_u[valid_others_u]
            delta_w_part[valid_others_u] = s_all_by_u[valid_w_u] - state.node_scores[valid_w_u]

        pair_gains[pair_index_matrix[u, others_u]] = (delta_u_part + delta_w_part) / denom

    # 2. Remaining N - 2 pairs (v, w) with w != v and w != u.
    others_v = all_nodes[(all_nodes != v) & (all_nodes != u)]
    if others_v.size > 0:
        deltas_v = np.where(state.adjacency[v] == 1, -1, 1).astype(np.int64)
        deltas_v[v] = 0
        deltas_v[u] = 0

        if scorer.valid_node_mask[v]:
            s_v_after = scorer.single_node_perturbed_scores(
                state,
                v,
                others_v,
                deltas_v[others_v],
                chunk_size=edge_chunk_size,
            )
            delta_v_part = s_v_after - float(state.node_scores[v])
        else:
            delta_v_part = np.zeros(others_v.size, dtype=np.float64)

        s_all_by_v = scorer.all_nodes_perturbed_by_source(state, v, deltas_v)
        valid_others_v = scorer.valid_node_mask[others_v]
        delta_w_v_part = np.zeros(others_v.size, dtype=np.float64)
        if np.any(valid_others_v):
            valid_w_v = others_v[valid_others_v]
            delta_w_v_part[valid_others_v] = s_all_by_v[valid_w_v] - state.node_scores[valid_w_v]

        pair_gains[pair_index_matrix[v, others_v]] = (delta_v_part + delta_w_v_part) / denom


def rank_greedy_edge_flip(
    initial_adjacency: torch.Tensor | np.ndarray,
    search_scorer: FixedRankStructuralScorer,
    *,
    edge_chunk_size: int = 256,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run Rank-Guided Greedy Edge Flip from A0 until no single-edge flip yields gain > 1e-12."""
    if isinstance(edge_chunk_size, bool) or not isinstance(edge_chunk_size, int) or edge_chunk_size < 1:
        raise ValueError("edge_chunk_size must be a positive integer")
    if not isinstance(search_scorer, FixedRankStructuralScorer):
        raise TypeError("search_scorer must be a FixedRankStructuralScorer instance")

    total_started = time.perf_counter()
    observer_seconds = 0.0
    num_nodes = search_scorer.num_nodes
    init_adj_np = _to_binary_uint8_adjacency(initial_adjacency, num_nodes)

    # Enumerate all N * (N - 1) / 2 undirected node pairs strictly in lexicographical order (u < v).
    upper_u, upper_v = np.triu_indices(num_nodes, k=1)
    upper_u = upper_u.astype(np.int64, copy=False)
    upper_v = upper_v.astype(np.int64, copy=False)
    num_candidate_pairs = int(upper_u.size)

    pair_index_matrix = np.full((num_nodes, num_nodes), -1, dtype=np.int64)
    pair_ids = np.arange(num_candidate_pairs, dtype=np.int64)
    pair_index_matrix[upper_u, upper_v] = pair_ids
    pair_index_matrix[upper_v, upper_u] = pair_ids

    initial_edge_count = int(init_adj_np[upper_u, upper_v].sum(dtype=np.int64))

    init_score_started = time.perf_counter()
    state = search_scorer.prepare_state(init_adj_np)
    initial_search_rank_score = state.graph_score

    if not search_scorer.has_sufficient_evidence or num_candidate_pairs == 0:
        initial_scoring_seconds = time.perf_counter() - init_score_started
        total_runtime_seconds = time.perf_counter() - total_started
        stop_reason = (
            "insufficient_evidence"
            if not search_scorer.has_sufficient_evidence
            else "no_candidate_pairs"
        )
        return {
            "initial_adjacency": torch.from_numpy(init_adj_np.astype(np.float32)),
            "final_adjacency": torch.from_numpy(state.adjacency.astype(np.float32)),
            "num_nodes": num_nodes,
            "num_candidate_pairs": num_candidate_pairs,
            "initial_edge_count": initial_edge_count,
            "final_edge_count": initial_edge_count,
            "initial_mean_degree": 2.0 * initial_edge_count / float(num_nodes),
            "final_mean_degree": 2.0 * initial_edge_count / float(num_nodes),
            "initial_search_rank_score": initial_search_rank_score,
            "final_search_rank_score": state.graph_score,
            "total_iterations": 0,
            "total_added_edges": 0,
            "total_removed_edges": 0,
            "restored_removed_edges": 0,
            "reversed_operations": 0,
            "unique_modified_edges": 0,
            "net_modified_edges": 0,
            "initial_scoring_seconds": initial_scoring_seconds,
            "incremental_update_seconds": 0.0,
            "total_runtime_seconds": total_runtime_seconds,
            "stop_reason": stop_reason,
        }

    pair_gains = search_scorer.batch_edge_gains(
        state,
        upper_u,
        upper_v,
        deltas=None,
        chunk_size=edge_chunk_size,
    )
    if pair_gains is None:
        raise RuntimeError("expected non-None pair_gains when search_scorer has sufficient evidence")
    initial_scoring_seconds = time.perf_counter() - init_score_started

    all_nodes = np.arange(num_nodes, dtype=np.int64)
    flip_counts = np.zeros(num_candidate_pairs, dtype=np.int64)
    ever_removed = np.zeros(num_candidate_pairs, dtype=bool)

    iteration = 0
    cumulative_add_count = 0
    cumulative_remove_count = 0
    restored_removed_edges = 0
    reversed_operations = 0
    current_edge_count = initial_edge_count
    incremental_update_seconds = 0.0
    stop_reason = "no_positive_gain_flip"

    while True:
        # np.argmax returns the first maximum index; upper_u/upper_v are sorted lexicographically.
        best_pair_id = int(np.argmax(pair_gains))
        best_gain = float(pair_gains[best_pair_id])
        if best_gain <= FLIP_GAIN_TOLERANCE:
            stop_reason = "no_positive_gain_flip"
            break

        inc_started = time.perf_counter()
        u = int(upper_u[best_pair_id])
        v = int(upper_v[best_pair_id])
        was_present = int(state.adjacency[u, v]) == 1
        delta = -1 if was_present else 1
        operation = "REMOVE" if delta == -1 else "ADD"

        step_scores = search_scorer.apply_edge_edit_inplace(state, u, v, delta)

        iteration += 1
        if flip_counts[best_pair_id] >= 1:
            reversed_operations += 1
        flip_counts[best_pair_id] += 1

        if delta == 1:
            cumulative_add_count += 1
            current_edge_count += 1
            if ever_removed[best_pair_id]:
                restored_removed_edges += 1
        else:
            cumulative_remove_count += 1
            current_edge_count -= 1
            ever_removed[best_pair_id] = True

        # Recompute gains only for the at most 2N - 3 pairs incident to u or v; all others stay cached.
        _update_incident_flip_gains(
            scorer=search_scorer,
            state=state,
            pair_gains=pair_gains,
            pair_index_matrix=pair_index_matrix,
            u=u,
            v=v,
            all_nodes=all_nodes,
            edge_chunk_size=edge_chunk_size,
        )
        incremental_update_seconds += time.perf_counter() - inc_started
        search_elapsed = (time.perf_counter() - total_started) - observer_seconds

        if on_step is not None:
            cb_started = time.perf_counter()
            on_step({
                "iteration": iteration,
                "operation": operation,
                "delta": delta,
                "source_node": u,
                "target_node": v,
                "search_rank_score_before": step_scores["score_before"],
                "search_rank_score_after": step_scores["score_after"],
                "search_rank_gain": step_scores["rank_gain"],
                "edge_count": current_edge_count,
                "mean_degree": 2.0 * current_edge_count / float(num_nodes),
                "cumulative_add_count": cumulative_add_count,
                "cumulative_remove_count": cumulative_remove_count,
                "runtime_seconds": search_elapsed,
            })
            observer_seconds += time.perf_counter() - cb_started

    total_runtime_seconds = (time.perf_counter() - total_started) - observer_seconds
    unique_modified_edges = int(np.count_nonzero(flip_counts > 0))
    net_modified_edges = int(
        np.count_nonzero(state.adjacency[upper_u, upper_v] != init_adj_np[upper_u, upper_v])
    )

    return {
        "initial_adjacency": torch.from_numpy(init_adj_np.astype(np.float32)),
        "final_adjacency": torch.from_numpy(state.adjacency.astype(np.float32)),
        "num_nodes": num_nodes,
        "num_candidate_pairs": num_candidate_pairs,
        "initial_edge_count": initial_edge_count,
        "final_edge_count": current_edge_count,
        "initial_mean_degree": 2.0 * initial_edge_count / float(num_nodes),
        "final_mean_degree": 2.0 * current_edge_count / float(num_nodes),
        "initial_search_rank_score": initial_search_rank_score,
        "final_search_rank_score": state.graph_score,
        "total_iterations": iteration,
        "total_added_edges": cumulative_add_count,
        "total_removed_edges": cumulative_remove_count,
        "restored_removed_edges": restored_removed_edges,
        "reversed_operations": reversed_operations,
        "unique_modified_edges": unique_modified_edges,
        "net_modified_edges": net_modified_edges,
        "initial_scoring_seconds": initial_scoring_seconds,
        "incremental_update_seconds": incremental_update_seconds,
        "total_runtime_seconds": total_runtime_seconds,
        "stop_reason": stop_reason,
    }
