"""Stage 2 Topological Sliding Window Refiner (single-round edge pruning)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from evaluation.evaluate_small_structural import autocast_context
from modeling.multiscale_initializer import (
    DEFAULT_SCALES,
    WINDOW_BATCH_SIZES,
    build_full_coverage_windows,
)
from modeling.small_structural import RESCENESmallStructuralModel


CUDA_SDPA_MAX_BATCH = 65_535

STRATEGY_NAMES: tuple[str, ...] = (
    "k20_only",
    "majority_voting",
    "unanimous_voting",
    "mean_logit_fusion",
)


@dataclass
class TopologicalRefinementResult:
    """Outputs of single-round topological sliding window re-scoring and pruning."""

    num_nodes: int
    threshold: float
    edges: np.ndarray  # [M, 2] int64 with u < v
    p0_fused: np.ndarray  # [M] float64
    window_found: dict[int, np.ndarray]  # scale -> [M] bool
    unable_to_construct_window: np.ndarray  # [M] bool
    z_new: dict[int, np.ndarray]  # scale -> [M] float64 (NaN if window unavailable)
    p_new: dict[int, np.ndarray]  # scale -> [M] float64 (NaN if window unavailable)
    z_fused_new: np.ndarray  # [M] float64 (NaN if window unavailable)
    p_fused_new: np.ndarray  # [M] float64 (NaN if window unavailable)
    delete_decisions: dict[str, np.ndarray]  # strategy -> [M] bool


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Numerically stable float64 sigmoid."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0.0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_x = np.exp(arr[neg])
    out[neg] = exp_x / (1.0 + exp_x)
    return out


def _sort_nodes_by_score_desc(nodes: np.ndarray, scores: np.ndarray) -> list[int]:
    """Sort node indices by descending score, breaking ties by ascending node ID."""
    if nodes.size <= 1:
        return [int(n) for n in nodes]
    # lexsort sorts by the last key first: primary=-score, secondary=+node_id.
    order = np.lexsort((nodes, -scores))
    return [int(nodes[idx]) for idx in order]


def build_edge_candidate_order(
    u: int,
    v: int,
    adj_bool: np.ndarray,
    two_hop_bool: np.ndarray,
    p0_f64: np.ndarray,
) -> list[int]:
    """Build unified 4-tier priority ranking of all non-endpoint nodes for edge (u, v)."""
    a_u = adj_bool[u]
    a_v = adj_bool[v]

    # Tier 1: common 1-hop neighbors in A0 (excludes u, v since diag(A0) == 0).
    tier1_mask = a_u & a_v
    # Tier 2: remaining 1-hop neighbors of u or v in A0.
    tier2_mask = a_u ^ a_v
    tier2_mask[u] = False
    tier2_mask[v] = False
    # Tier 3: 2-hop neighbors of u or v excluding u, v, tier1, tier2.
    tier12_mask = tier1_mask | tier2_mask
    tier3_mask = (two_hop_bool[u] | two_hop_bool[v]) & (~tier12_mask)
    tier3_mask[u] = False
    tier3_mask[v] = False
    # Tier 4: all remaining nodes.
    tier4_mask = ~(tier12_mask | tier3_mask)
    tier4_mask[u] = False
    tier4_mask[v] = False

    candidates: list[int] = []

    tier1_nodes = np.flatnonzero(tier1_mask)
    if tier1_nodes.size:
        tier1_scores = p0_f64[u, tier1_nodes] + p0_f64[v, tier1_nodes]
        candidates.extend(_sort_nodes_by_score_desc(tier1_nodes, tier1_scores))

    for mask in (tier2_mask, tier3_mask, tier4_mask):
        nodes = np.flatnonzero(mask)
        if nodes.size:
            scores = np.maximum(p0_f64[u, nodes], p0_f64[v, nodes])
            candidates.extend(_sort_nodes_by_score_desc(nodes, scores))

    return candidates


def select_distinct_window(
    u: int,
    v: int,
    candidates: list[int],
    scale: int,
    stage1_window_sets: set[frozenset[int]],
) -> tuple[int, ...] | None:
    """Build a scale-K window containing (u, v) whose node set differs from Stage 1."""
    need_others = scale - 2
    if len(candidates) < need_others:
        return None

    prefix = candidates[:need_others]
    base_window = (u, v, *prefix)
    if frozenset(base_window) not in stage1_window_sets:
        return base_window

    extras = candidates[need_others:]
    if not extras:
        return None

    # First replace the lowest-priority non-endpoint slot; if every extra still collides,
    # walk backwards to higher-priority non-endpoint slots without ever removing u or v.
    for slot in range(need_others - 1, -1, -1):
        head = prefix[:slot]
        tail = prefix[slot + 1 :]
        for replacement in extras:
            trial = (u, v, *head, replacement, *tail)
            if frozenset(trial) not in stage1_window_sets:
                return trial

    return None


def recover_stage1_window_sets(
    lagged_correlation: torch.Tensor,
    scales: tuple[int, ...] = DEFAULT_SCALES,
) -> dict[int, set[frozenset[int]]]:
    """Recover exact Stage 1 window node sets from cached lagged_correlation."""
    window_sets: dict[int, set[frozenset[int]]] = {}
    for scale in scales:
        windows, _, _ = build_full_coverage_windows(lagged_correlation, scale)
        window_sets[scale] = {frozenset(window) for window in windows}
    return window_sets


def clamp_window_batch_sizes(
    window_batch_sizes: dict[int, int],
    *,
    num_rollouts: int,
    num_steps: int,
    device: torch.device,
    scales: tuple[int, ...] = DEFAULT_SCALES,
) -> dict[int, int]:
    """Clamp CUDA window batches below the 65,535 SDPA gridDim limit."""
    resolved = {scale: int(window_batch_sizes[scale]) for scale in scales}
    if any(value <= 0 for value in resolved.values()):
        raise ValueError("all window batch sizes must be positive")
    if device.type == "cuda":
        for scale in scales:
            max_safe = max(
                1,
                CUDA_SDPA_MAX_BATCH // (num_rollouts * max(scale, num_steps + 1)),
            )
            if resolved[scale] > max_safe:
                resolved[scale] = max_safe
    return resolved


class TopologicalSlidingWindowRefiner(nn.Module):
    """Frozen Stage 1 model re-scoring A0 edges using A0-derived topological windows."""

    def __init__(
        self,
        small_model_config: dict[str, Any],
        pretrained_state_dict: dict[str, torch.Tensor],
        scales: tuple[int, ...] = DEFAULT_SCALES,
    ) -> None:
        super().__init__()
        if tuple(scales) != DEFAULT_SCALES:
            raise ValueError(f"scales must be {DEFAULT_SCALES}")
        self.scales = tuple(scales)
        self.kernel = RESCENESmallStructuralModel(**small_model_config)
        self.kernel.load_state_dict(pretrained_state_dict, strict=True)
        self.kernel.requires_grad_(False)
        self.kernel.eval()

    def train(self, mode: bool = True) -> TopologicalSlidingWindowRefiner:
        super().train(False)
        self.kernel.requires_grad_(False)
        self.kernel.eval()
        return self

    def _predict_target_edges_for_scale(
        self,
        inference_x: torch.Tensor,
        windows: list[tuple[int, ...]],
        window_batch_size: int,
        amp_dtype: torch.dtype | None,
    ) -> np.ndarray:
        """Batch-evaluate windows on GPU/CPU and extract target edge (0, 1) logits in float32."""
        num_windows = len(windows)
        if num_windows == 0:
            return np.empty(0, dtype=np.float64)

        device = inference_x.device
        all_indices = torch.tensor(windows, dtype=torch.long, device=device)
        edge_logits = torch.empty(num_windows, dtype=torch.float32, device=device)

        with torch.inference_mode():
            for start in range(0, num_windows, window_batch_size):
                end = min(start + window_batch_size, num_windows)
                batch_indices = all_indices[start:end]
                # Each window places target endpoints (u, v) at local positions (0, 1).
                local_x = (
                    inference_x[:, batch_indices, :, :]
                    .permute(1, 0, 2, 3, 4)
                    .contiguous()
                )
                with autocast_context(device, amp_dtype):
                    local_logits = self.kernel(local_x)
                edge_logits[start:end] = local_logits[:, 0, 1].float()

        return edge_logits.cpu().numpy().astype(np.float64, copy=False)

    def refine(
        self,
        *,
        initial_logits: torch.Tensor,
        lagged_correlation: torch.Tensor,
        inference_x: torch.Tensor,
        threshold: float,
        window_batch_sizes: dict[int, int] = WINDOW_BATCH_SIZES,
        amp_dtype: torch.dtype | None = None,
    ) -> TopologicalRefinementResult:
        """Run single-round topological window construction, GPU scoring, and 4 pruning rules."""
        num_nodes = int(initial_logits.shape[0])
        if num_nodes < max(self.scales):
            raise ValueError(
                f"graph has N={num_nodes} < max scale {max(self.scales)}"
            )

        # Build symmetric, zero-diagonal P0 and A0 on CPU.
        logits_cpu = initial_logits.detach().cpu().to(dtype=torch.float32)
        logits_cpu = 0.5 * (logits_cpu + logits_cpu.transpose(0, 1))
        logits_cpu.fill_diagonal_(0.0)
        p0_f64 = torch.sigmoid(logits_cpu).numpy().astype(np.float64, copy=False)
        np.fill_diagonal(p0_f64, 0.0)

        upper_u, upper_v = np.triu_indices(num_nodes, k=1)
        upper_p0 = p0_f64[upper_u, upper_v]
        active_mask = upper_p0 >= float(threshold)
        edge_u = upper_u[active_mask].astype(np.int64, copy=False)
        edge_v = upper_v[active_mask].astype(np.int64, copy=False)
        num_edges = int(edge_u.size)

        edges = (
            np.stack([edge_u, edge_v], axis=1)
            if num_edges > 0
            else np.empty((0, 2), dtype=np.int64)
        )
        p0_edges = upper_p0[active_mask].astype(np.float64, copy=False)

        if num_edges == 0:
            empty_bool = np.zeros(0, dtype=bool)
            empty_f64 = np.empty(0, dtype=np.float64)
            return TopologicalRefinementResult(
                num_nodes=num_nodes,
                threshold=float(threshold),
                edges=edges,
                p0_fused=p0_edges,
                window_found={scale: empty_bool.copy() for scale in self.scales},
                unable_to_construct_window=empty_bool.copy(),
                z_new={scale: empty_f64.copy() for scale in self.scales},
                p_new={scale: empty_f64.copy() for scale in self.scales},
                z_fused_new=empty_f64.copy(),
                p_fused_new=empty_f64.copy(),
                delete_decisions={name: empty_bool.copy() for name in STRATEGY_NAMES},
            )

        # Undirected, zero-diagonal A0 and its 2-hop reachability matrix (fixed for all edges).
        adj_bool = np.zeros((num_nodes, num_nodes), dtype=bool)
        adj_bool[edge_u, edge_v] = True
        adj_bool[edge_v, edge_u] = True
        adj_int = adj_bool.astype(np.int32)
        two_hop_bool = (adj_int @ adj_int) > 0
        np.fill_diagonal(two_hop_bool, False)

        # Recover Stage 1 window node sets from cached lagged_correlation.
        stage1_sets = recover_stage1_window_sets(
            lagged_correlation.detach().cpu().to(dtype=torch.float32),
            scales=self.scales,
        )

        # Construct distinct K10/K15/K20 windows for every initial edge on CPU.
        window_found = {scale: np.zeros(num_edges, dtype=bool) for scale in self.scales}
        windows_by_scale: dict[int, list[tuple[int, ...]]] = {
            scale: [] for scale in self.scales
        }
        valid_edge_indices: list[int] = []
        unable_mask = np.zeros(num_edges, dtype=bool)

        for idx in range(num_edges):
            u = int(edge_u[idx])
            v = int(edge_v[idx])
            candidates = build_edge_candidate_order(u, v, adj_bool, two_hop_bool, p0_f64)

            edge_windows: dict[int, tuple[int, ...] | None] = {}
            all_found = True
            for scale in self.scales:
                win = select_distinct_window(u, v, candidates, scale, stage1_sets[scale])
                edge_windows[scale] = win
                if win is not None:
                    window_found[scale][idx] = True
                else:
                    all_found = False

            if all_found:
                valid_edge_indices.append(idx)
                for scale in self.scales:
                    win = edge_windows[scale]
                    assert win is not None
                    windows_by_scale[scale].append(win)
            else:
                unable_mask[idx] = True

        # Transfer dynamics tensor to target device once and run batched forward per scale.
        device = next(self.kernel.parameters()).device
        x_device = inference_x.to(device, non_blocking=(device.type == "cuda"))
        effective_batches = clamp_window_batch_sizes(
            window_batch_sizes,
            num_rollouts=int(x_device.shape[0]),
            num_steps=int(x_device.shape[2]) - 1,
            device=device,
            scales=self.scales,
        )

        z_new = {scale: np.full(num_edges, np.nan, dtype=np.float64) for scale in self.scales}
        p_new = {scale: np.full(num_edges, np.nan, dtype=np.float64) for scale in self.scales}

        if valid_edge_indices:
            valid_idx_arr = np.asarray(valid_edge_indices, dtype=np.int64)
            for scale in self.scales:
                scale_logits = self._predict_target_edges_for_scale(
                    x_device,
                    windows_by_scale[scale],
                    effective_batches[scale],
                    amp_dtype,
                )
                z_new[scale][valid_idx_arr] = scale_logits
                p_new[scale][valid_idx_arr] = _sigmoid_np(scale_logits)

        z_fused_new = (z_new[10] + z_new[15] + z_new[20]) / 3.0
        p_fused_new = np.full(num_edges, np.nan, dtype=np.float64)
        valid_mask = ~unable_mask
        if bool(valid_mask.any()):
            p_fused_new[valid_mask] = _sigmoid_np(z_fused_new[valid_mask])

        # Apply all 4 deletion rules independently on the same original A0.
        # Edges unable to construct distinct windows are always kept unchanged (False).
        thr = float(threshold)
        below_10 = valid_mask & (p_new[10] < thr)
        below_15 = valid_mask & (p_new[15] < thr)
        below_20 = valid_mask & (p_new[20] < thr)
        below_count = (
            below_10.astype(np.int8)
            + below_15.astype(np.int8)
            + below_20.astype(np.int8)
        )

        delete_decisions: dict[str, np.ndarray] = {
            "k20_only": below_20,
            "majority_voting": valid_mask & (below_count >= 2),
            "unanimous_voting": valid_mask & (below_count == 3),
            "mean_logit_fusion": valid_mask & (p_fused_new < thr),
        }

        return TopologicalRefinementResult(
            num_nodes=num_nodes,
            threshold=thr,
            edges=edges,
            p0_fused=p0_edges,
            window_found=window_found,
            unable_to_construct_window=unable_mask,
            z_new=z_new,
            p_new=p_new,
            z_fused_new=z_fused_new,
            p_fused_new=p_fused_new,
            delete_decisions=delete_decisions,
        )
