"""Frozen full-coverage multiscale initialization with the small structural kernel."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from modeling.small_structural import RESCENESmallStructuralModel


DEFAULT_SCALES = (10, 15, 20)
WINDOW_BATCH_SIZES = {10: 48, 15: 40, 20: 28}


def lagged_correlation(x: torch.Tensor) -> torch.Tensor:
    """Aggregate absolute one-step lagged correlation within rollouts only."""
    if x.ndim != 4 or x.shape[-1] != 1:
        raise ValueError("x must have shape [R, N, T, 1]")
    if x.shape[2] < 2:
        raise ValueError("lagged correlation requires at least two states")

    states = x[..., 0]
    num_nodes = int(states.shape[1])
    previous = states[:, :, :-1].permute(1, 0, 2).reshape(num_nodes, -1)
    following = states[:, :, 1:].permute(1, 0, 2).reshape(num_nodes, -1)
    previous = previous - previous.mean(dim=1, keepdim=True)
    following = following - following.mean(dim=1, keepdim=True)
    numerator = previous @ following.transpose(0, 1)
    denominator = torch.sqrt(
        previous.square().sum(dim=1, keepdim=True)
        * following.square().sum(dim=1, keepdim=True).transpose(0, 1)
    )
    directed = torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(torch.finfo(x.dtype).eps),
        torch.zeros_like(numerator),
    ).abs()
    scores = 0.5 * (directed + directed.transpose(0, 1))
    diagonal = torch.eye(num_nodes, dtype=torch.bool, device=x.device)
    scores = scores.masked_fill(diagonal, 0.0)
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("lagged correlation produced non-finite values")
    return scores


def _rank_nodes(scores: torch.Tensor, excluded: set[int]) -> list[int]:
    return sorted(
        (node for node in range(int(scores.shape[0])) if node not in excluded),
        key=lambda node: (-float(scores[node]), node),
    )


def build_full_coverage_windows(
    lagged_scores: torch.Tensor,
    window_size: int,
) -> tuple[list[tuple[int, ...]], torch.Tensor, dict[str, float | int]]:
    """Build deterministic priority windows and rescue every uncovered pair."""
    if lagged_scores.ndim != 2 or lagged_scores.shape[0] != lagged_scores.shape[1]:
        raise ValueError("lagged_scores must be square")
    num_nodes = int(lagged_scores.shape[0])
    if not 2 <= window_size <= num_nodes:
        raise ValueError("window_size must satisfy 2 <= K <= N")
    if not bool(torch.isfinite(lagged_scores).all()):
        raise ValueError("lagged_scores must be finite")
    if not torch.allclose(lagged_scores, lagged_scores.transpose(0, 1)):
        raise ValueError("lagged_scores must be symmetric")

    routing_scores = lagged_scores.detach().cpu()
    windows: list[tuple[int, ...]] = []
    window_sets: set[frozenset[int]] = set()
    coverage = torch.zeros((num_nodes, num_nodes), dtype=torch.long)
    uncovered_pairs = ~torch.eye(num_nodes, dtype=torch.bool)

    def add_window(nodes: tuple[int, ...]) -> bool:
        if len(nodes) != window_size or len(set(nodes)) != window_size:
            raise RuntimeError("window contains duplicate or missing nodes")
        key = frozenset(nodes)
        if key in window_sets:
            return False
        window_sets.add(key)
        windows.append(nodes)
        indices = torch.tensor(nodes, dtype=torch.long)
        coverage[indices[:, None], indices[None, :]] += 1
        uncovered_pairs[indices[:, None], indices[None, :]] = False
        return True

    for anchor in range(num_nodes):
        context = _rank_nodes(routing_scores[anchor], {anchor})
        add_window((anchor, *context[: window_size - 1]))
    anchor_window_count = len(windows)

    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    uncovered_pairs_after_anchor = int(
        uncovered_pairs[upper[0], upper[1]].sum().item()
    )
    while True:
        uncovered = uncovered_pairs[upper[0], upper[1]]
        if not bool(uncovered.any()):
            break
        uncovered_position = int(torch.nonzero(uncovered, as_tuple=False)[0, 0])
        first = int(upper[0, uncovered_position])
        second = int(upper[1, uncovered_position])
        selected = [first, second]
        seed_scores = torch.maximum(
            routing_scores[first],
            routing_scores[second],
        )
        while len(selected) < window_size:
            new_pair_counts = uncovered_pairs[:, selected].sum(dim=1)
            selected_indices = torch.tensor(selected, dtype=torch.long)
            new_pair_counts[selected_indices] = -1
            best_new_pair_count = int(new_pair_counts.max().item())
            eligible = new_pair_counts == best_new_pair_count
            eligible_scores = seed_scores.masked_fill(~eligible, -torch.inf)
            best_routing_score = eligible_scores.max()
            chosen = int(
                torch.nonzero(
                    eligible & (eligible_scores == best_routing_score),
                    as_tuple=False,
                )[0, 0]
            )
            selected.append(chosen)
        if not add_window(tuple(selected)):
            raise RuntimeError("greedy rescue produced a duplicate window")

    if bool((coverage[upper[0], upper[1]] < 1).any()):
        raise RuntimeError(f"K={window_size} routing left uncovered node pairs")
    off_diagonal_coverage = coverage[upper[0], upper[1]].to(torch.float32)
    statistics: dict[str, float | int] = {
        "window_count": len(windows),
        "anchor_window_count": anchor_window_count,
        "rescue_window_count": len(windows) - anchor_window_count,
        "uncovered_pairs_after_anchor": uncovered_pairs_after_anchor,
        "naive_rescue_window_upper_bound": uncovered_pairs_after_anchor,
        "coverage_min": int(off_diagonal_coverage.min().item()),
        "coverage_mean": float(off_diagonal_coverage.mean().item()),
        "coverage_max": int(off_diagonal_coverage.max().item()),
    }
    return windows, coverage, statistics


class FrozenMultiscaleKernelInitializer(nn.Module):
    """Run one permanently frozen small structural kernel over all window scales."""

    def __init__(
        self,
        small_model_config: dict[str, Any],
        pretrained_state_dict: dict[str, torch.Tensor],
        scales: tuple[int, ...] = DEFAULT_SCALES,
    ) -> None:
        super().__init__()
        if pretrained_state_dict is None:
            raise ValueError("pretrained_state_dict is required")
        if tuple(scales) != DEFAULT_SCALES:
            raise ValueError(f"scales must be {DEFAULT_SCALES}")
        self.scales = tuple(scales)
        self.kernel = RESCENESmallStructuralModel(**small_model_config)
        self.kernel.load_state_dict(pretrained_state_dict, strict=True)
        self.kernel.requires_grad_(False)
        self.kernel.eval()

    def train(self, mode: bool = True) -> FrozenMultiscaleKernelInitializer:
        super().train(False)
        self.kernel.requires_grad_(False)
        self.kernel.eval()
        return self

    def _predict_scale(
        self,
        x: torch.Tensor,
        lagged_scores: torch.Tensor,
        scale: int,
        window_batch_size: int,
        amp_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, ...]]]:
        num_nodes = int(x.shape[1])
        windows, coverage, _ = build_full_coverage_windows(lagged_scores, scale)
        logit_sum = x.new_zeros(num_nodes * num_nodes)
        use_amp = amp_dtype is not None and x.device.type == "cuda"
        for start in range(0, len(windows), window_batch_size):
            window_batch = windows[start : start + window_batch_size]
            window_indices = torch.tensor(
                window_batch,
                dtype=torch.long,
                device=x.device,
            )
            local_x = x[:, window_indices, :, :].permute(1, 0, 2, 3, 4).contiguous()
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    local_logits = self.kernel(local_x)
                local_logits = local_logits.float()
            else:
                local_logits = self.kernel(local_x)
            global_indices = (
                window_indices[:, :, None] * num_nodes
                + window_indices[:, None, :]
            ).reshape(-1)
            logit_sum = logit_sum.scatter_add(
                0,
                global_indices,
                local_logits.reshape(-1),
            )

        if bool((coverage <= 0).any()):
            raise RuntimeError(f"K={scale} coverage contains zero-count positions")
        counts = coverage.to(device=x.device, dtype=x.dtype).reshape(-1)
        logits = (logit_sum / counts).reshape(num_nodes, num_nodes)
        logits = 0.5 * (logits + logits.transpose(0, 1))
        diagonal = torch.eye(num_nodes, dtype=torch.bool, device=x.device)
        logits = logits.masked_fill(diagonal, 0.0)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError(f"K={scale} produced non-finite logits")
        return logits, coverage, windows

    def forward(
        self,
        x: torch.Tensor,
        window_batch_sizes: dict[int, int] = WINDOW_BATCH_SIZES,
        amp_dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        if x.ndim != 4 or x.shape[-1] != 1:
            raise ValueError("x must have shape [R, N, T, 1]")
        if int(x.shape[1]) < max(self.scales):
            raise ValueError("graph is smaller than the largest kernel scale")
        if set(window_batch_sizes) != set(self.scales):
            raise ValueError(
                f"window_batch_sizes must contain exactly {self.scales}"
            )
        if any(
            not isinstance(window_batch_sizes[scale], int)
            or window_batch_sizes[scale] <= 0
            for scale in self.scales
        ):
            raise ValueError("window batch sizes must be positive integers")

        with torch.no_grad():
            routing_scores = lagged_correlation(x)
            scale_logits: dict[int, torch.Tensor] = {}
            coverage: dict[int, torch.Tensor] = {}
            windows: dict[int, list[tuple[int, ...]]] = {}
            for scale in self.scales:
                scale_logits[scale], coverage[scale], windows[scale] = (
                    self._predict_scale(
                        x,
                        routing_scores,
                        scale,
                        window_batch_sizes[scale],
                        amp_dtype=amp_dtype,
                    )
                )
            initial_logits = torch.stack(
                [scale_logits[scale] for scale in self.scales],
                dim=0,
            ).mean(dim=0)
            initial_logits = 0.5 * (
                initial_logits + initial_logits.transpose(0, 1)
            )
            diagonal = torch.eye(
                int(x.shape[1]),
                dtype=torch.bool,
                device=x.device,
            )
            initial_logits = initial_logits.masked_fill(diagonal, 0.0)
        return {
            "lagged_correlation": routing_scores,
            "scale_logits": scale_logits,
            "coverage": coverage,
            "windows": windows,
            "initial_logits": initial_logits,
        }
