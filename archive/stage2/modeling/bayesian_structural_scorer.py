"""Bayesian structural prior, Beta-Bernoulli dynamics marginal likelihood, and joint scoring.

The joint objective S_total(A) = S_structure(A) + S_dynamics(A) is an approximate
log-posterior structural score built from two explicit working approximations:
  1. An independent Bernoulli edge prior calibrated via Platt scaling on Stage-1
     multiscale logits Z_ij = (initial_logits_ij + initial_logits_ji) / 2.
  2. A node-wise local transition model P(x_i(t+1)=1 | x_i(t)=s, k_i(t)=k) with
     independent Beta(alpha, beta) priors integrated analytically over the merged
     Bayesian Evidence Set (Fit 40% + Selection 20% complete Query trajectories).

It is an approximate joint structural score (up to graph-independent constants),
not an exact posterior under the unknown true generative dynamics.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Iterable

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, expit
import torch


def _cpu_array(value) -> np.ndarray:
    """Convert a CPU tensor or array-like object into a NumPy array."""
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError("NumPy CPU scoring requires CPU tensors; transfer before Stage-2")
        return value.detach().numpy()
    return np.asarray(value)


def validate_adjacency(adjacency: torch.Tensor) -> None:
    """Validate a symmetric binary zero-diagonal square PyTorch adjacency matrix."""
    if (
        adjacency.ndim != 2
        or adjacency.shape[0] != adjacency.shape[1]
        or not torch.equal(adjacency, adjacency.T)
        or bool(adjacency.diagonal().any())
        or not bool(((adjacency == 0) | (adjacency == 1)).all())
    ):
        raise ValueError("expected a symmetric binary square adjacency with zero diagonal")


def validate_binary_adjacency_np(adjacency: np.ndarray, num_nodes: int | None = None) -> None:
    """Validate a symmetric binary zero-diagonal square NumPy adjacency matrix."""
    if (
        adjacency.ndim != 2
        or adjacency.shape[0] != adjacency.shape[1]
        or (num_nodes is not None and adjacency.shape[0] != num_nodes)
        or not np.array_equal(adjacency, adjacency.T)
        or np.any(np.diag(adjacency) != 0)
        or not np.all((adjacency == 0) | (adjacency == 1))
    ):
        raise ValueError(
            "expected a binary symmetric zero-diagonal [N, N] adjacency matrix"
        )


def symmetrize_stage1_logits(initial_logits: torch.Tensor | np.ndarray) -> np.ndarray:
    """Compute symmetric zero-diagonal float64 Stage-1 logits Z = (L + L.T) / 2."""
    raw = _cpu_array(initial_logits).astype(np.float64, copy=False)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or raw.shape[0] < 2:
        raise ValueError("initial_logits must be a square [N, N] matrix with N >= 2")
    if not np.isfinite(raw).all():
        raise ValueError("initial_logits must contain only finite values")
    symmetric = 0.5 * (raw + raw.T)
    np.fill_diagonal(symmetric, 0.0)
    symmetric.setflags(write=False)
    return symmetric


def initial_adjacency(logits: torch.Tensor, threshold: float) -> torch.Tensor:
    """Build the Stage-1 hard initial graph A0 = (sigmoid((L + L.T)/2) >= threshold)."""
    if not 0.0 <= threshold <= 1.0 or not bool(torch.isfinite(logits).all()):
        raise ValueError("finite logits and threshold in [0, 1] are required")
    adjacency = (torch.sigmoid((logits + logits.T) / 2.0) >= threshold).float()
    adjacency.fill_diagonal_(0.0)
    validate_adjacency(adjacency)
    return adjacency


def split_query_rollouts(
    query: torch.Tensor,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, list[int]]]:
    """Split complete [R, N, T+1, 1] Query rollouts into 40/20/20/20 disjoint sets.

    Trajectories are partitioned whole so individual rollouts are never split
    and transitions never cross rollout boundaries.
    """
    if query.ndim != 4 or query.shape[-1] != 1 or query.shape[2] < 2 or len(query) < 5:
        raise ValueError(
            "Query split requires at least five complete rollouts with shape [R, N, T+1, 1]"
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
class BinaryTransitions:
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
    def from_rollouts(cls, query: torch.Tensor | np.ndarray, device=None) -> BinaryTransitions:
        if device is not None and torch.device(device).type != "cpu":
            raise ValueError("BinaryTransitions storage is NumPy CPU only")
        states = _cpu_array(query)
        if states.ndim != 4 or states.shape[-1] != 1 or states.shape[2] < 2:
            raise ValueError("binary rollouts must have shape [R, N, T+1, 1]")
        states = states[..., 0]
        if not np.all((states == 0) | (states == 1)):
            raise ValueError("binary transition scoring requires {0, 1} node states")
        rollout_count = int(states.shape[0])
        num_nodes = int(states.shape[1])
        steps_per_rollout = int(states.shape[2]) - 1
        if rollout_count < 1 or num_nodes < 2 or steps_per_rollout < 1:
            raise ValueError("rollouts must contain at least one trajectory, two nodes, and one step")
        # Slice along the time axis inside each trajectory before flattening so no transition crosses rollouts.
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

    @classmethod
    def concat(cls, parts: Iterable[BinaryTransitions]) -> BinaryTransitions:
        """Merge disjoint rollout transition sets without creating cross-rollout transitions."""
        items = list(parts)
        if not items:
            raise ValueError("at least one BinaryTransitions instance is required")
        num_nodes = items[0].num_nodes
        steps = items[0].steps_per_rollout
        if any(item.num_nodes != num_nodes or item.steps_per_rollout != steps for item in items):
            raise ValueError("all transition sets must share num_nodes and steps_per_rollout")
        current = np.concatenate([item.current for item in items], axis=0).astype(np.int64, copy=False)
        following = np.concatenate([item.following for item in items], axis=0).astype(np.int64, copy=False)
        current_float = np.concatenate([item.current_float for item in items], axis=0).astype(np.float64, copy=False)
        for array in (current, following, current_float):
            array.setflags(write=False)
        return cls(
            current=current,
            following=following,
            current_float=current_float,
            rollout_count=sum(item.rollout_count for item in items),
            steps_per_rollout=steps,
        )


@dataclass(frozen=True)
class PlattPriorCalibration:
    """Frozen global Platt scaling p_ij = sigmoid(a * Z_ij + b) fitted on validation data."""

    a: float
    b: float
    validation_sample_count: int
    validation_graph_count: int
    validation_node_counts: tuple[int, ...]
    total_undirected_pairs: int
    positive_edge_count: int
    negative_edge_count: int
    positive_edge_density: float
    uncalibrated_bce: float
    calibrated_bce: float
    optimizer_iterations: int
    calibration_seconds: float
    chunk_size: int

    def __post_init__(self) -> None:
        if not (math.isfinite(self.a) and math.isfinite(self.b) and self.a > 0.0):
            raise ValueError("Platt calibration requires finite parameters with monotonic slope a > 0")

    def log_odds_matrix(self, symmetric_logits: np.ndarray) -> np.ndarray:
        """Compute frozen prior_log_odds_ij = a * Z_ij + b with zero diagonal."""
        log_odds = self.a * symmetric_logits.astype(np.float64, copy=False) + self.b
        np.fill_diagonal(log_odds, 0.0)
        log_odds.setflags(write=False)
        return log_odds

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibration_method": "Platt Scaling (unweighted binary cross-entropy on validation upper triangle)",
            "formula": "p_ij = sigmoid(a * Z_ij + b), i < j",
            "a": self.a,
            "b": self.b,
            "monotonic_increasing": self.a > 0.0,
            "validation_split": "validation",
            "shared_across_all_dynamics": True,
            "class_reweighting": False,
            "validation_sample_count": self.validation_sample_count,
            "validation_graph_count": self.validation_graph_count,
            "validation_node_counts": list(self.validation_node_counts),
            "total_undirected_pairs": self.total_undirected_pairs,
            "positive_edge_count": self.positive_edge_count,
            "negative_edge_count": self.negative_edge_count,
            "positive_edge_density": self.positive_edge_density,
            "uncalibrated_bce": self.uncalibrated_bce,
            "calibrated_bce": self.calibrated_bce,
            "optimizer_iterations": self.optimizer_iterations,
            "calibration_seconds": self.calibration_seconds,
            "chunk_size": self.chunk_size,
        }


def fit_platt_scaling_chunks(
    logit_chunks: list[np.ndarray],
    label_chunks: list[np.ndarray],
    *,
    validation_sample_count: int,
    validation_graph_count: int,
    validation_node_counts: Iterable[int],
    chunk_size: int = 262144,
    min_slope: float = 1e-6,
) -> PlattPriorCalibration:
    """Fit global Platt scaling p = sigmoid(a * Z + b) with a > 0 via chunked unweighted BCE."""
    started = time.perf_counter()
    if len(logit_chunks) != len(label_chunks) or not logit_chunks:
        raise ValueError("nonempty matching logit_chunks and label_chunks are required")
    if chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")

    total_pairs = 0
    positive_edges = 0
    for z_arr, y_arr in zip(logit_chunks, label_chunks):
        if z_arr.ndim != 1 or y_arr.ndim != 1 or z_arr.shape != y_arr.shape:
            raise ValueError("each calibration chunk must be matching 1-D upper-triangle vectors")
        if not np.isfinite(z_arr).all():
            raise ValueError("validation logits contain non-finite values")
        if not np.all((y_arr == 0) | (y_arr == 1)):
            raise ValueError("validation edge labels must be binary {0, 1}")
        total_pairs += int(y_arr.size)
        positive_edges += int(y_arr.sum(dtype=np.int64))

    if total_pairs == 0 or positive_edges == 0 or positive_edges == total_pairs:
        raise ValueError("validation calibration requires both positive and negative undirected pairs")
    negative_edges = total_pairs - positive_edges

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a_val = float(params[0])
        b_val = float(params[1])
        loss_sum = 0.0
        grad_a_sum = 0.0
        grad_b_sum = 0.0
        for z_chunk, y_chunk in zip(logit_chunks, label_chunks):
            for start in range(0, z_chunk.size, chunk_size):
                z_sub = z_chunk[start:start + chunk_size].astype(np.float64, copy=False)
                y_sub = y_chunk[start:start + chunk_size].astype(np.float64, copy=False)
                u = a_val * z_sub + b_val
                # Stable BCE: log(1 + exp(u)) - y * u = logaddexp(0, u) - y * u.
                loss_sum += float((np.logaddexp(0.0, u) - y_sub * u).sum(dtype=np.float64))
                residual = expit(u) - y_sub
                grad_a_sum += float((residual * z_sub).sum(dtype=np.float64))
                grad_b_sum += float(residual.sum(dtype=np.float64))
        inv_n = 1.0 / total_pairs
        return loss_sum * inv_n, np.array([grad_a_sum * inv_n, grad_b_sum * inv_n], dtype=np.float64)

    uncalibrated_bce, _ = loss_and_grad(np.array([1.0, 0.0], dtype=np.float64))
    result = minimize(
        loss_and_grad,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(min_slope, None), (None, None)],
        options={"ftol": 1e-13, "gtol": 1e-11, "maxiter": 300},
    )
    a_hat = float(result.x[0])
    b_hat = float(result.x[1])
    if not result.success or not (math.isfinite(a_hat) and math.isfinite(b_hat) and a_hat > 0.0):
        raise RuntimeError(f"Platt scaling calibration failed to converge cleanly: {result.message}")
    calibrated_bce = float(result.fun)

    return PlattPriorCalibration(
        a=a_hat,
        b=b_hat,
        validation_sample_count=validation_sample_count,
        validation_graph_count=validation_graph_count,
        validation_node_counts=tuple(sorted(set(int(n) for n in validation_node_counts))),
        total_undirected_pairs=total_pairs,
        positive_edge_count=positive_edges,
        negative_edge_count=negative_edges,
        positive_edge_density=positive_edges / total_pairs,
        uncalibrated_bce=uncalibrated_bce,
        calibrated_bce=calibrated_bce,
        optimizer_iterations=int(result.nit),
        calibration_seconds=time.perf_counter() - started,
        chunk_size=chunk_size,
    )


def compute_structure_log_prior(
    adjacency: np.ndarray | torch.Tensor,
    prior_log_odds: np.ndarray,
) -> float:
    """Compute exact S_structure(A) = sum_{i<j} [A_ij * log(p_ij) + (1 - A_ij) * log(1 - p_ij)].

    Uses the numerically stable identity on upper triangle i < j:
        A_ij * log(sigmoid(l_ij)) + (1 - A_ij) * log(1 - sigmoid(l_ij))
        = A_ij * l_ij - logaddexp(0.0, l_ij)
    which avoids log(0) or overflow for any log-odds magnitude.
    """
    adj = _cpu_array(adjacency)
    num_nodes = int(prior_log_odds.shape[0])
    validate_binary_adjacency_np(adj, num_nodes)
    upper_u, upper_v = np.triu_indices(num_nodes, k=1)
    l_upper = prior_log_odds[upper_u, upper_v].astype(np.float64, copy=False)
    a_upper = adj[upper_u, upper_v].astype(np.float64, copy=False)
    return float((a_upper * l_upper - np.logaddexp(0.0, l_upper)).sum(dtype=np.float64))


def batched_node_log_marginals(
    evidence: BinaryTransitions,
    node_ids: np.ndarray,
    evidence_k: np.ndarray,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    task_chunk_size: int = 256,
) -> np.ndarray:
    """Compute node-level Beta-Bernoulli log-marginal-likelihoods for a batch of node tasks.

    For each task column b (corresponding to node_ids[b] and active neighbor counts
    evidence_k[:, b] on the 60% Bayesian Evidence Set):
        S_b = sum_{s, k: n0+n1 > 0} [betaln(n1 + alpha, n0 + beta) - betaln(alpha, beta)]
    Unobserved (s, k) cells contribute strictly 0.0, and no binomial combinatorics factor
    is added because observations are ordered time-series transitions.
    """
    if not (math.isfinite(alpha) and math.isfinite(beta) and alpha > 0.0 and beta > 0.0):
        raise ValueError("Beta prior parameters alpha and beta must be finite and positive")
    total_tasks = int(node_ids.shape[0])
    if total_tasks == 0:
        return np.empty(0, dtype=np.float64)
    if task_chunk_size < 1:
        raise ValueError("task_chunk_size must be a positive integer")

    num_nodes = evidence.num_nodes
    prior_betaln = float(betaln(alpha, beta))
    scores = np.empty(total_tasks, dtype=np.float64)

    for start in range(0, total_tasks, task_chunk_size):
        end = min(start + task_chunk_size, total_tasks)
        chunk_nodes = node_ids[start:end]
        chunk_k = evidence_k[:, start:end]
        batch_size = end - start

        if int(chunk_k.min()) < 0:
            raise ValueError("active neighbor counts must be nonnegative")
        max_k = int(chunk_k.max())
        if max_k >= num_nodes:
            raise ValueError("active neighbor count must be strictly less than num_nodes")
        k_stride = max_k + 1

        ev_s = evidence.current[:, chunk_nodes]
        ev_y = evidence.following[:, chunk_nodes]

        # Each task b in 0..batch_size-1 owns an isolated block of 4 * k_stride int64 bins.
        b_offsets = np.arange(batch_size, dtype=np.int64)[None, :] * (2 * k_stride)
        bins = (b_offsets + ev_s * k_stride + chunk_k) * 2 + ev_y
        counts = np.bincount(
            bins.ravel(),
            minlength=4 * batch_size * k_stride,
        ).reshape(batch_size, 2, k_stride, 2)

        n0 = counts[:, :, :, 0]
        n1 = counts[:, :, :, 1]
        occupied = (n0 + n1) > 0
        cell_scores = np.zeros((batch_size, 2, k_stride), dtype=np.float64)
        if np.any(occupied):
            occ_n1 = n1[occupied].astype(np.float64)
            occ_n0 = n0[occupied].astype(np.float64)
            cell_scores[occupied] = betaln(occ_n1 + alpha, occ_n0 + beta) - prior_betaln
        scores[start:end] = cell_scores.sum(axis=(1, 2), dtype=np.float64)

    return scores


def compute_dynamics_log_marginal(
    adjacency: np.ndarray | torch.Tensor,
    evidence: BinaryTransitions,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    node_chunk_size: int = 128,
) -> float:
    """Compute full-graph S_dynamics(A) = sum_i S_i(A) on the Bayesian Evidence Set."""
    adj = _cpu_array(adjacency)
    validate_binary_adjacency_np(adj, evidence.num_nodes)
    adj_f64 = adj.astype(np.float64, copy=False)
    k_ev = np.rint(evidence.current_float @ adj_f64).astype(np.int64)
    all_nodes = np.arange(evidence.num_nodes, dtype=np.int64)
    node_scores = batched_node_log_marginals(
        evidence,
        all_nodes,
        k_ev,
        alpha=alpha,
        beta=beta,
        task_chunk_size=node_chunk_size,
    )
    return float(node_scores.sum(dtype=np.float64))


def compute_edge_bayesian_gains(
    evidence: BinaryTransitions,
    k_evidence: np.ndarray,
    node_dynamics_scores: np.ndarray,
    prior_log_odds: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    *,
    sign: int,
    alpha: float = 1.0,
    beta: float = 1.0,
    edge_chunk_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized joint gains (structure_gains, dynamics_gains, total_gains) for REMOVE (-1) or ADD (+1).

    All gains are defined as (score_after - score_before), so positive values strictly
    increase the Bayesian joint score S_total(A) = S_structure(A) + S_dynamics(A).
    """
    if sign not in (-1, 1):
        raise ValueError("sign must be -1 (REMOVE) or +1 (ADD)")
    num_edges = int(edge_u.shape[0])
    if num_edges == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty
    if edge_chunk_size < 1:
        raise ValueError("edge_chunk_size must be a positive integer")

    # Structural prior delta: +(a * Z_uv + b) for ADD, -(a * Z_uv + b) for REMOVE.
    raw_log_odds = prior_log_odds[edge_u, edge_v].astype(np.float64, copy=False)
    structure_gains = raw_log_odds.copy() if sign == 1 else -raw_log_odds

    dynamics_gains = np.empty(num_edges, dtype=np.float64)
    for start in range(0, num_edges, edge_chunk_size):
        end = min(start + edge_chunk_size, num_edges)
        u_chunk = edge_u[start:end]
        v_chunk = edge_v[start:end]
        chunk_len = end - start

        endpoint_nodes = np.concatenate((u_chunk, v_chunk))
        if sign == -1:
            cand_k = np.concatenate(
                (
                    k_evidence[:, u_chunk] - evidence.current[:, v_chunk],
                    k_evidence[:, v_chunk] - evidence.current[:, u_chunk],
                ),
                axis=1,
            )
        else:
            cand_k = np.concatenate(
                (
                    k_evidence[:, u_chunk] + evidence.current[:, v_chunk],
                    k_evidence[:, v_chunk] + evidence.current[:, u_chunk],
                ),
                axis=1,
            )
        new_scores = batched_node_log_marginals(
            evidence,
            endpoint_nodes,
            cand_k,
            alpha=alpha,
            beta=beta,
            task_chunk_size=2 * edge_chunk_size,
        )
        score_u_new = new_scores[:chunk_len]
        score_v_new = new_scores[chunk_len:]
        # Paired differences preserve exact 0.0 when an edge edit does not alter active counts.
        dynamics_gains[start:end] = (
            (score_u_new - node_dynamics_scores[u_chunk])
            + (score_v_new - node_dynamics_scores[v_chunk])
        )

    total_gains = structure_gains + dynamics_gains
    return structure_gains, dynamics_gains, total_gains


def compute_observational_laplace_nll(
    adjacency: np.ndarray | torch.Tensor,
    fit_transitions: BinaryTransitions,
    eval_transitions: BinaryTransitions,
    *,
    node_chunk_size: int = 64,
) -> float:
    """Compute legacy point-estimate Laplace NLL strictly for independent comparison reporting.

    Fits each node's Laplace CPT P_i(1 | s, k) = (C_i(s, k, 1) + 1) / (C_i(s, k) + 2)
    on the 40% Fit Set, averages transition NLL per node on eval_transitions (Search,
    Selection, or Independent), and sums over all nodes. Never used in optimization.
    """
    if fit_transitions.num_nodes != eval_transitions.num_nodes:
        raise ValueError("fit_transitions and eval_transitions must have matching num_nodes")
    if node_chunk_size < 1:
        raise ValueError("node_chunk_size must be a positive integer")
    num_nodes = fit_transitions.num_nodes
    adj = _cpu_array(adjacency)
    validate_binary_adjacency_np(adj, num_nodes)
    adj_f64 = adj.astype(np.float64, copy=False)

    node_losses = np.empty(num_nodes, dtype=np.float64)
    for start in range(0, num_nodes, node_chunk_size):
        end = min(start + node_chunk_size, num_nodes)
        nodes = np.arange(start, end, dtype=np.int64)
        batch_size = end - start
        sub_adj_t = adj_f64[start:end].T
        fit_k = np.rint(fit_transitions.current_float @ sub_adj_t).astype(np.int64)
        eval_k = np.rint(eval_transitions.current_float @ sub_adj_t).astype(np.int64)

        max_k = max(int(fit_k.max()), int(eval_k.max()))
        k_stride = max_k + 1
        fit_s = fit_transitions.current[:, nodes]
        fit_y = fit_transitions.following[:, nodes]
        eval_s = eval_transitions.current[:, nodes]
        eval_y = eval_transitions.following[:, nodes]

        b_offsets = np.arange(batch_size, dtype=np.int64)[None, :] * (2 * k_stride)
        fit_bins = (b_offsets + fit_s * k_stride + fit_k) * 2 + fit_y
        counts = np.bincount(
            fit_bins.ravel(),
            minlength=4 * batch_size * k_stride,
        ).reshape(batch_size, 2, k_stride, 2)

        c0 = counts[:, :, :, 0].astype(np.float64)
        c1 = counts[:, :, :, 1].astype(np.float64)
        denom = c0 + c1 + 2.0
        log_p1 = np.log((c1 + 1.0) / denom)
        log_p0 = np.log((c0 + 1.0) / denom)

        col_idx = np.arange(batch_size, dtype=np.int64)[None, :]
        eval_log_p1 = log_p1[col_idx, eval_s, eval_k]
        eval_log_p0 = log_p0[col_idx, eval_s, eval_k]
        transition_nll = -np.where(eval_y == 1, eval_log_p1, eval_log_p0)
        node_losses[start:end] = transition_nll.mean(axis=0, dtype=np.float64)

    return float(node_losses.sum(dtype=np.float64))
