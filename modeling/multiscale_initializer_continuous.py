"""Frozen continuous small-graph kernel used at fixed large-graph scales."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from modeling.multiscale_initializer import (
    DEFAULT_SCALES,
    WINDOW_BATCH_SIZES,
    build_full_coverage_windows,
)
from modeling.small_structural_continuous import (
    RESCENEContinuousSmallStructuralModel,
)


LOCAL_NORMALIZATION_EPSILON = 1.0e-6


def _normalize_local_windows(local_x: torch.Tensor) -> torch.Tensor:
    """Z-score each window's real delta channels without using artificial t0."""
    if local_x.ndim != 5 or local_x.shape[-1] != 4:
        raise ValueError("local_x must have shape [W, R, K, T, 4]")
    if local_x.shape[3] < 2:
        raise ValueError("local_x must contain t0 and at least one real delta")

    normalized = local_x.clone()
    real_deltas = normalized[:, :, :, 1:, :]
    valid_channels = torch.any(real_deltas != 0, dim=(1, 2, 3))
    valid_channels[:, 0] = True
    channel_mean = real_deltas.mean(dim=(1, 2, 3), keepdim=True)
    channel_std = real_deltas.std(
        dim=(1, 2, 3),
        correction=0,
        keepdim=True,
    )
    channel_scale = channel_std.clamp_min(LOCAL_NORMALIZATION_EPSILON)
    normalized = torch.where(
        valid_channels[:, None, None, None, :],
        (normalized - channel_mean) / channel_scale,
        torch.zeros_like(normalized),
    )
    normalized[:, :, :, 0, :] = 0.0
    if not bool(torch.isfinite(normalized).all()):
        raise ValueError("local window normalization produced non-finite values")
    return normalized


def lagged_correlation(x: torch.Tensor) -> torch.Tensor:
    """Average absolute one-step lagged correlation over real channels."""
    if x.ndim != 4 or x.shape[-1] != 4:
        raise ValueError("x must have shape [R, N, T, 4]")
    if x.shape[2] < 3:
        raise ValueError("lagged correlation requires at least two real deltas")

    valid_channels = torch.any(x != 0, dim=(0, 1, 2))
    valid_channels[0] = True
    channel_scores = []
    num_nodes = int(x.shape[1])
    for channel in torch.nonzero(valid_channels, as_tuple=False).flatten():
        states = x[..., int(channel)]
        previous = states[:, :, 1:-1].permute(1, 0, 2).reshape(num_nodes, -1)
        following = states[:, :, 2:].permute(1, 0, 2).reshape(num_nodes, -1)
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
        channel_scores.append(0.5 * (directed + directed.transpose(0, 1)))

    scores = torch.stack(channel_scores, dim=0).mean(dim=0)
    diagonal = torch.eye(num_nodes, dtype=torch.bool, device=x.device)
    scores = scores.masked_fill(diagonal, 0.0)
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("lagged correlation produced non-finite values")
    return scores


class FrozenContinuousMultiscaleKernelInitializer(nn.Module):
    """Apply one permanently frozen continuous kernel to all windows."""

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
        self.kernel = RESCENEContinuousSmallStructuralModel(
            **small_model_config
        )
        self.kernel.load_state_dict(pretrained_state_dict, strict=True)
        self.kernel.requires_grad_(False)
        self.kernel.eval()

    def train(
        self, mode: bool = True
    ) -> FrozenContinuousMultiscaleKernelInitializer:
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
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, ...]]]:
        num_nodes = int(x.shape[1])
        windows, coverage, _ = build_full_coverage_windows(
            lagged_scores, scale
        )
        logit_sum = x.new_zeros(num_nodes * num_nodes)
        for start in range(0, len(windows), window_batch_size):
            window_batch = windows[start : start + window_batch_size]
            window_indices = torch.tensor(
                window_batch, dtype=torch.long, device=x.device
            )
            local_x = torch.stack(
                [x[:, indices, :, :] for indices in window_indices], dim=0
            )
            local_x = _normalize_local_windows(local_x)
            local_logits = self.kernel(local_x)
            global_indices = (
                window_indices[:, :, None] * num_nodes
                + window_indices[:, None, :]
            ).reshape(-1)
            logit_sum = logit_sum.scatter_add(
                0, global_indices, local_logits.reshape(-1)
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
    ) -> dict[str, Any]:
        if x.ndim != 4 or x.shape[-1] != 4:
            raise ValueError("x must have shape [R, N, T, 4]")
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
                    )
                )
            initial_logits = torch.stack(
                [scale_logits[scale] for scale in self.scales], dim=0
            ).mean(dim=0)
            initial_logits = 0.5 * (
                initial_logits + initial_logits.transpose(0, 1)
            )
            diagonal = torch.eye(
                int(x.shape[1]), dtype=torch.bool, device=x.device
            )
            initial_logits = initial_logits.masked_fill(diagonal, 0.0)
        return {
            "scale_logits": scale_logits,
            "lagged_correlation": routing_scores,
            "initial_logits": initial_logits,
            "coverage": coverage,
            "windows": windows,
        }
