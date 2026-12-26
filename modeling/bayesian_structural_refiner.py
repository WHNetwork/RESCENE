"""Two-stage greedy REMOVE-then-ADD optimizer for Bayesian Structural Refinement.

Maximizes the approximate joint structural score
    S_total(A) = S_structure(A) + S_dynamics(A)
using vectorized NumPy evaluation and exact local endpoint incremental updates.
Never accesses ground-truth labels, Search Set, Independent Set, or point-estimate NLLs.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np
from scipy.special import expit
import torch

from modeling.bayesian_structural_scorer import (
    BinaryTransitions,
    batched_node_log_marginals,
    compute_edge_bayesian_gains,
    validate_binary_adjacency_np,
)


def _validate_refiner_inputs(
    adjacency: np.ndarray,
    symmetric_logits: np.ndarray,
    prior_log_odds: np.ndarray,
    num_nodes: int,
    alpha: float,
    beta: float,
    edge_chunk_size: int,
) -> None:
    validate_binary_adjacency_np(adjacency, num_nodes)
    for name, matrix in (("symmetric_logits", symmetric_logits), ("prior_log_odds", prior_log_odds)):
        if matrix.ndim != 2 or matrix.shape != (num_nodes, num_nodes):
            raise ValueError(f"{name} must have shape {(num_nodes, num_nodes)}")
        if not np.isfinite(matrix).all():
            raise ValueError(f"{name} must contain only finite values")
    if not (math.isfinite(alpha) and math.isfinite(beta) and alpha > 0.0 and beta > 0.0):
        raise ValueError("alpha and beta must be finite and positive")
    if isinstance(edge_chunk_size, bool) or not isinstance(edge_chunk_size, int) or edge_chunk_size < 1:
        raise ValueError("edge_chunk_size must be a positive integer")


def bayesian_greedy_remove(
    initial_adjacency: torch.Tensor,
    symmetric_logits: np.ndarray,
    prior_log_odds: np.ndarray,
    evidence_transitions: BinaryTransitions,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    edge_chunk_size: int = 128,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Stage 1: Iteratively delete the single existing undirected edge with largest positive total gain."""
    total_started = time.perf_counter()
    num_nodes = evidence_transitions.num_nodes
    init_cpu = initial_adjacency.detach().cpu()
    init_np = init_cpu.numpy()
    _validate_refiner_inputs(
        init_np,
        symmetric_logits,
        prior_log_odds,
        num_nodes,
        alpha,
        beta,
        edge_chunk_size,
    )
    adjacency = init_np.astype(np.uint8, copy=True)

    upper_u, upper_v = np.triu_indices(num_nodes, k=1)
    upper_log_odds = prior_log_odds[upper_u, upper_v].astype(np.float64, copy=False)
    prior_base_constant = -float(np.logaddexp(0.0, upper_log_odds).sum(dtype=np.float64))

    def current_structure_score() -> float:
        present = adjacency[upper_u, upper_v] == 1
        return prior_base_constant + float(upper_log_odds[present].sum(dtype=np.float64))

    # Extract all canonical undirected existing edges (i < j).
    exist_u, exist_v = np.nonzero(np.triu(adjacency, k=1))
    edge_u = exist_u.astype(np.int64, copy=False)
    edge_v = exist_v.astype(np.int64, copy=False)
    initial_edge_count = int(edge_u.shape[0])

    init_score_started = time.perf_counter()
    adj_f64 = adjacency.astype(np.float64, copy=False)
    k_ev = np.rint(evidence_transitions.current_float @ adj_f64).astype(np.int64)
    all_nodes = np.arange(num_nodes, dtype=np.int64)
    node_dynamics_scores = batched_node_log_marginals(
        evidence_transitions,
        all_nodes,
        k_ev,
        alpha=alpha,
        beta=beta,
    )

    structure_score = current_structure_score()
    dynamics_score = float(node_dynamics_scores.sum(dtype=np.float64))
    total_score = structure_score + dynamics_score

    initial_structure_score = structure_score
    initial_dynamics_score = dynamics_score
    initial_total_score = total_score

    struct_gains, dyn_gains, total_gains = compute_edge_bayesian_gains(
        evidence_transitions,
        k_ev,
        node_dynamics_scores,
        prior_log_odds,
        edge_u,
        edge_v,
        sign=-1,
        alpha=alpha,
        beta=beta,
        edge_chunk_size=edge_chunk_size,
    )
    initial_scoring_seconds = time.perf_counter() - init_score_started

    initial_probs = expit(prior_log_odds[edge_u, edge_v]) if initial_edge_count > 0 else np.empty(0)
    initial_edge_gains = [
        {
            "source_node": int(u),
            "target_node": int(v),
            "initial_logit": float(symmetric_logits[u, v]),
            "calibrated_prior_probability": float(prob),
            "structure_gain": float(sg),
            "dynamics_gain": float(dg),
            "total_gain": float(tg),
        }
        for u, v, prob, sg, dg, tg in zip(
            edge_u, edge_v, initial_probs, struct_gains, dyn_gains, total_gains
        )
    ]

    incident: list[set[int]] = [set() for _ in range(num_nodes)]
    for edge_id in range(initial_edge_count):
        incident[int(edge_u[edge_id])].add(edge_id)
        incident[int(edge_v[edge_id])].add(edge_id)

    active_count = initial_edge_count
    iteration = 0
    incremental_update_seconds = 0.0
    removal_history: list[dict[str, Any]] = []
    stop_reason = "no_existing_edges"

    while active_count > 0:
        best_id = int(np.argmax(total_gains))
        best_total_gain = float(total_gains[best_id])
        if best_total_gain <= 0.0:
            stop_reason = "no_positive_gain_edge"
            break

        inc_started = time.perf_counter()
        u = int(edge_u[best_id])
        v = int(edge_v[best_id])
        best_struct_gain = float(struct_gains[best_id])
        best_dyn_gain = float(dyn_gains[best_id])

        structure_score_before = structure_score
        dynamics_score_before = dynamics_score
        total_score_before = total_score

        adjacency[u, v] = 0
        adjacency[v, u] = 0
        total_gains[best_id] = -np.inf
        incident[u].remove(best_id)
        incident[v].remove(best_id)
        active_count -= 1

        k_ev[:, u] -= evidence_transitions.current[:, v]
        k_ev[:, v] -= evidence_transitions.current[:, u]

        uv_nodes = np.array([u, v], dtype=np.int64)
        uv_scores = batched_node_log_marginals(
            evidence_transitions,
            uv_nodes,
            k_ev[:, uv_nodes],
            alpha=alpha,
            beta=beta,
            task_chunk_size=2,
        )
        node_dynamics_scores[u] = uv_scores[0]
        node_dynamics_scores[v] = uv_scores[1]

        structure_score = current_structure_score()
        dynamics_score = float(node_dynamics_scores.sum(dtype=np.float64))
        total_score = structure_score + dynamics_score

        affected_ids = sorted(incident[u] | incident[v])
        if affected_ids:
            aff_idx = np.asarray(affected_ids, dtype=np.int64)
            sg_new, dg_new, tg_new = compute_edge_bayesian_gains(
                evidence_transitions,
                k_ev,
                node_dynamics_scores,
                prior_log_odds,
                edge_u[aff_idx],
                edge_v[aff_idx],
                sign=-1,
                alpha=alpha,
                beta=beta,
                edge_chunk_size=edge_chunk_size,
            )
            struct_gains[aff_idx] = sg_new
            dyn_gains[aff_idx] = dg_new
            total_gains[aff_idx] = tg_new

        incremental_update_seconds += time.perf_counter() - inc_started
        iteration += 1
        event = {
            "iteration": iteration,
            "operation": "REMOVE",
            "edge": [u, v],
            "initial_logit": float(symmetric_logits[u, v]),
            "calibrated_prior_probability": float(expit(prior_log_odds[u, v])),
            "structure_gain": best_struct_gain,
            "dynamics_gain": best_dyn_gain,
            "total_gain": best_total_gain,
            "structure_score_before": structure_score_before,
            "structure_score_after": structure_score,
            "dynamics_score_before": dynamics_score_before,
            "dynamics_score_after": dynamics_score,
            "total_score_before": total_score_before,
            "total_score_after": total_score,
            "edge_count": active_count,
        }
        removal_history.append(event)
        if on_step is not None:
            on_step(event)

    if active_count == 0 and iteration > 0:
        stop_reason = "no_remaining_edges"

    total_runtime_seconds = time.perf_counter() - total_started
    return {
        "initial_adjacency": init_cpu.to(dtype=torch.float32),
        "after_remove_adjacency": torch.from_numpy(adjacency.astype(np.float32)),
        "initial_edge_count": initial_edge_count,
        "after_remove_edge_count": active_count,
        "initial_structure_log_prior": initial_structure_score,
        "initial_dynamics_log_marginal": initial_dynamics_score,
        "initial_total_log_score": initial_total_score,
        "after_remove_structure_log_prior": structure_score,
        "after_remove_dynamics_log_marginal": dynamics_score,
        "after_remove_total_log_score": total_score,
        "initial_edge_gains": initial_edge_gains,
        "removal_history": removal_history,
        "total_iterations": iteration,
        "initial_scoring_seconds": initial_scoring_seconds,
        "incremental_update_seconds": incremental_update_seconds,
        "total_runtime_seconds": total_runtime_seconds,
        "stop_reason": stop_reason,
    }


def bayesian_greedy_add(
    start_adjacency: torch.Tensor,
    symmetric_logits: np.ndarray,
    prior_log_odds: np.ndarray,
    evidence_transitions: BinaryTransitions,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    edge_chunk_size: int = 128,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Stage 2: Iteratively add the single missing undirected edge with largest positive total gain."""
    total_started = time.perf_counter()
    num_nodes = evidence_transitions.num_nodes
    start_cpu = start_adjacency.detach().cpu()
    start_np = start_cpu.numpy()
    _validate_refiner_inputs(
        start_np,
        symmetric_logits,
        prior_log_odds,
        num_nodes,
        alpha,
        beta,
        edge_chunk_size,
    )
    adjacency = start_np.astype(np.uint8, copy=True)
    start_edge_count = int(adjacency.sum(dtype=np.int64)) // 2

    upper_u, upper_v = np.triu_indices(num_nodes, k=1)
    upper_log_odds = prior_log_odds[upper_u, upper_v].astype(np.float64, copy=False)
    prior_base_constant = -float(np.logaddexp(0.0, upper_log_odds).sum(dtype=np.float64))

    def current_structure_score() -> float:
        present = adjacency[upper_u, upper_v] == 1
        return prior_base_constant + float(upper_log_odds[present].sum(dtype=np.float64))

    # Extract ALL canonical missing undirected pairs (i < j, A[i, j] == 0).
    miss_u, miss_v = np.nonzero(np.triu(1 - adjacency, k=1))
    cand_u = miss_u.astype(np.int64, copy=False)
    cand_v = miss_v.astype(np.int64, copy=False)
    initial_missing_count = int(cand_u.shape[0])

    init_score_started = time.perf_counter()
    adj_f64 = adjacency.astype(np.float64, copy=False)
    k_ev = np.rint(evidence_transitions.current_float @ adj_f64).astype(np.int64)
    all_nodes = np.arange(num_nodes, dtype=np.int64)
    node_dynamics_scores = batched_node_log_marginals(
        evidence_transitions,
        all_nodes,
        k_ev,
        alpha=alpha,
        beta=beta,
    )

    structure_score = current_structure_score()
    dynamics_score = float(node_dynamics_scores.sum(dtype=np.float64))
    total_score = structure_score + dynamics_score

    start_structure_score = structure_score
    start_dynamics_score = dynamics_score
    start_total_score = total_score

    struct_gains, dyn_gains, total_gains = compute_edge_bayesian_gains(
        evidence_transitions,
        k_ev,
        node_dynamics_scores,
        prior_log_odds,
        cand_u,
        cand_v,
        sign=1,
        alpha=alpha,
        beta=beta,
        edge_chunk_size=edge_chunk_size,
    )
    initial_scoring_seconds = time.perf_counter() - init_score_started

    incident: list[set[int]] = [set() for _ in range(num_nodes)]
    for cand_id in range(initial_missing_count):
        incident[int(cand_u[cand_id])].add(cand_id)
        incident[int(cand_v[cand_id])].add(cand_id)

    remaining_candidates = initial_missing_count
    current_edge_count = start_edge_count
    iteration = 0
    incremental_update_seconds = 0.0
    addition_history: list[dict[str, Any]] = []
    stop_reason = "no_missing_edges"

    while remaining_candidates > 0:
        best_id = int(np.argmax(total_gains))
        best_total_gain = float(total_gains[best_id])
        if best_total_gain <= 0.0:
            stop_reason = "no_positive_gain_edge"
            break

        inc_started = time.perf_counter()
        u = int(cand_u[best_id])
        v = int(cand_v[best_id])
        best_struct_gain = float(struct_gains[best_id])
        best_dyn_gain = float(dyn_gains[best_id])

        structure_score_before = structure_score
        dynamics_score_before = dynamics_score
        total_score_before = total_score

        adjacency[u, v] = 1
        adjacency[v, u] = 1
        total_gains[best_id] = -np.inf
        incident[u].remove(best_id)
        incident[v].remove(best_id)
        remaining_candidates -= 1
        current_edge_count += 1

        k_ev[:, u] += evidence_transitions.current[:, v]
        k_ev[:, v] += evidence_transitions.current[:, u]

        uv_nodes = np.array([u, v], dtype=np.int64)
        uv_scores = batched_node_log_marginals(
            evidence_transitions,
            uv_nodes,
            k_ev[:, uv_nodes],
            alpha=alpha,
            beta=beta,
            task_chunk_size=2,
        )
        node_dynamics_scores[u] = uv_scores[0]
        node_dynamics_scores[v] = uv_scores[1]

        structure_score = current_structure_score()
        dynamics_score = float(node_dynamics_scores.sum(dtype=np.float64))
        total_score = structure_score + dynamics_score

        affected_ids = sorted(incident[u] | incident[v])
        if affected_ids:
            aff_idx = np.asarray(affected_ids, dtype=np.int64)
            sg_new, dg_new, tg_new = compute_edge_bayesian_gains(
                evidence_transitions,
                k_ev,
                node_dynamics_scores,
                prior_log_odds,
                cand_u[aff_idx],
                cand_v[aff_idx],
                sign=1,
                alpha=alpha,
                beta=beta,
                edge_chunk_size=edge_chunk_size,
            )
            struct_gains[aff_idx] = sg_new
            dyn_gains[aff_idx] = dg_new
            total_gains[aff_idx] = tg_new

        incremental_update_seconds += time.perf_counter() - inc_started
        iteration += 1
        event = {
            "iteration": iteration,
            "operation": "ADD",
            "edge": [u, v],
            "initial_logit": float(symmetric_logits[u, v]),
            "calibrated_prior_probability": float(expit(prior_log_odds[u, v])),
            "structure_gain": best_struct_gain,
            "dynamics_gain": best_dyn_gain,
            "total_gain": best_total_gain,
            "structure_score_before": structure_score_before,
            "structure_score_after": structure_score,
            "dynamics_score_before": dynamics_score_before,
            "dynamics_score_after": dynamics_score,
            "total_score_before": total_score_before,
            "total_score_after": total_score,
            "edge_count": current_edge_count,
        }
        addition_history.append(event)
        if on_step is not None:
            on_step(event)

    if remaining_candidates == 0 and iteration > 0:
        stop_reason = "no_remaining_candidates"

    total_runtime_seconds = time.perf_counter() - total_started
    return {
        "start_adjacency": start_cpu.to(dtype=torch.float32),
        "final_adjacency": torch.from_numpy(adjacency.astype(np.float32)),
        "start_edge_count": start_edge_count,
        "final_edge_count": current_edge_count,
        "initial_missing_edge_count": initial_missing_count,
        "start_structure_log_prior": start_structure_score,
        "start_dynamics_log_marginal": start_dynamics_score,
        "start_total_log_score": start_total_score,
        "final_structure_log_prior": structure_score,
        "final_dynamics_log_marginal": dynamics_score,
        "final_total_log_score": total_score,
        "addition_history": addition_history,
        "total_iterations": iteration,
        "initial_scoring_seconds": initial_scoring_seconds,
        "incremental_update_seconds": incremental_update_seconds,
        "total_runtime_seconds": total_runtime_seconds,
        "stop_reason": stop_reason,
    }


def refine_graph_bayesian(
    initial_adjacency: torch.Tensor,
    symmetric_logits: np.ndarray,
    prior_log_odds: np.ndarray,
    evidence_transitions: BinaryTransitions,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    edge_chunk_size: int = 128,
    on_remove_step: Callable[[dict[str, Any]], None] | None = None,
    on_add_step: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run one complete Greedy REMOVE stage followed by one complete Greedy ADD stage."""
    total_started = time.perf_counter()
    remove_result = bayesian_greedy_remove(
        initial_adjacency,
        symmetric_logits,
        prior_log_odds,
        evidence_transitions,
        alpha=alpha,
        beta=beta,
        edge_chunk_size=edge_chunk_size,
        on_step=on_remove_step,
    )
    add_result = bayesian_greedy_add(
        remove_result["after_remove_adjacency"],
        symmetric_logits,
        prior_log_odds,
        evidence_transitions,
        alpha=alpha,
        beta=beta,
        edge_chunk_size=edge_chunk_size,
        on_step=on_add_step,
    )
    return {
        "initial_adjacency": remove_result["initial_adjacency"],
        "after_remove_adjacency": remove_result["after_remove_adjacency"],
        "final_adjacency": add_result["final_adjacency"],
        "remove_result": remove_result,
        "add_result": add_result,
        "remove_stage_runtime_seconds": remove_result["total_runtime_seconds"],
        "add_stage_runtime_seconds": add_result["total_runtime_seconds"],
        "total_runtime_seconds": time.perf_counter() - total_started,
    }
