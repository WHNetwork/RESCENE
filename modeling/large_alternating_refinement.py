"""Frozen multiscale initialization and shared large-graph refinement."""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from modeling.large_multiscale_structural import (
    DEFAULT_SCALES,
    build_full_coverage_windows,
    lagged_correlation,
)
from modeling.v4_supervised_structural import (
    RESCENEV4SupervisedStructuralModel,
)

WINDOW_BATCH_SIZES = {10: 48, 15: 40, 20: 28}


class FrozenMultiscaleKernelInitializer(nn.Module):
    """Convolve three permanently frozen V4 kernels over every node pair."""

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
        base_kernel = RESCENEV4SupervisedStructuralModel(**small_model_config)
        base_kernel.load_state_dict(pretrained_state_dict, strict=True)
        self.scales = tuple(scales)
        self.kernels = nn.ModuleDict(
            {
                str(scale): copy.deepcopy(base_kernel)
                for scale in self.scales
            }
        )
        for kernel in self.kernels.values():
            kernel.requires_grad_(False)
            kernel.eval()

    def train(self, mode: bool = True) -> FrozenMultiscaleKernelInitializer:
        super().train(False)
        for kernel in self.kernels.values():
            kernel.requires_grad_(False)
            kernel.eval()
        return self

    def _predict_scale(
        self,
        x: torch.Tensor,
        lagged_scores: torch.Tensor,
        scale: int,
        window_batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, ...]]]:
        num_nodes = int(x.shape[1])
        windows, coverage, _ = build_full_coverage_windows(lagged_scores, scale)
        logit_sum = x.new_zeros(num_nodes * num_nodes)
        kernel = self.kernels[str(scale)]
        for start in range(0, len(windows), window_batch_size):
            window_batch = windows[start : start + window_batch_size]
            window_indices = torch.tensor(
                window_batch,
                dtype=torch.long,
                device=x.device,
            )
            local_x = torch.stack(
                [x[:, indices, :, :] for indices in window_indices],
                dim=0,
            )
            local_logits = kernel(local_x)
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
        window_batch_sizes: dict[int, int],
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
            scale_logits = {}
            coverage = {}
            windows = {}
            for scale in self.scales:
                (
                    scale_logits[scale],
                    coverage[scale],
                    windows[scale],
                ) = self._predict_scale(
                    x,
                    routing_scores,
                    scale,
                    window_batch_sizes[scale],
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


class SharedLargeGraphRefiner(nn.Module):
    """Node-count-independent, permutation-equivariant pairwise refiner."""

    CALIBRATION_STEPS = 32
    CALIBRATION_STEP_SIZE = 4.0

    def __init__(
        self,
        pair_hidden_dim: int = 64,
        head_hidden_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if pair_hidden_dim <= 0 or head_hidden_dim <= 0:
            raise ValueError("refiner dimensions must be positive")
        self.pair_hidden_dim = pair_hidden_dim
        self.head_hidden_dim = head_hidden_dim
        self.pair_encoder = nn.Sequential(
            nn.Linear(4, pair_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pair_hidden_dim, pair_hidden_dim),
            nn.GELU(),
        )
        self.output_head = nn.Sequential(
            nn.Linear(pair_hidden_dim * 4, head_hidden_dim),
            nn.GELU(),
            nn.Linear(head_hidden_dim, 1),
        )
        self.calibration_head = nn.Sequential(
            nn.Linear(8, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )
        nn.init.zeros_(self.output_head[-1].weight)
        nn.init.zeros_(self.output_head[-1].bias)
        nn.init.zeros_(self.calibration_head[-1].weight)
        with torch.no_grad():
            self.calibration_head[-1].bias.copy_(
                torch.tensor([math.log(math.expm1(0.1)), 0.0])
            )

    def forward(
        self,
        z10: torch.Tensor,
        z15: torch.Tensor,
        z20: torch.Tensor,
        lagged_correlation: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        inputs = (z10, z15, z20, lagged_correlation)
        if any(value.ndim != 2 for value in inputs):
            raise ValueError("refiner inputs must be square [N, N] matrices")
        shape = z10.shape
        if shape[0] != shape[1] or any(value.shape != shape for value in inputs):
            raise ValueError("refiner inputs must have matching square shapes")
        if not all(bool(torch.isfinite(value).all()) for value in inputs):
            raise ValueError("refiner inputs must be finite")

        num_nodes = int(shape[0])
        diagonal = torch.eye(num_nodes, dtype=torch.bool, device=z10.device)
        base_logits = (z10 + z15 + z20) / 3.0
        base_logits = 0.5 * (base_logits + base_logits.transpose(0, 1))
        base_logits = base_logits.masked_fill(diagonal, 0.0)
        base_adjacency = torch.sigmoid(base_logits).masked_fill(diagonal, 0.0)

        off_diagonal = ~diagonal
        base_values = base_adjacency[off_diagonal]
        lagged_values = lagged_correlation[off_diagonal]
        soft_degree = base_adjacency.sum(dim=1)
        initial_mean_soft_degree = base_adjacency.sum() / num_nodes
        graph_features = torch.stack(
            (
                initial_mean_soft_degree,
                soft_degree.std(),
                torch.quantile(base_values, 0.50),
                torch.quantile(base_values, 0.75),
                torch.quantile(base_values, 0.90),
                torch.quantile(base_values, 0.95),
                lagged_values.mean(),
                lagged_values.std(),
            )
        )
        raw_alpha, delta_log_degree = self.calibration_head(graph_features).unbind()
        alpha = F.softplus(raw_alpha)
        delta_log_degree = torch.clamp(delta_log_degree, -4.0, 4.0)
        degree_scale = torch.exp(delta_log_degree)
        target_mean_soft_degree = torch.clamp(
            initial_mean_soft_degree * degree_scale,
            1.0e-4,
            num_nodes - 1 - 1.0e-4,
        )

        pair_features = torch.stack(inputs, dim=-1)
        pair_embeddings = self.pair_encoder(pair_features)
        row_context = pair_embeddings.mean(dim=1, keepdim=True)
        column_context = pair_embeddings.mean(dim=0, keepdim=True)
        global_context = pair_embeddings.mean(dim=(0, 1), keepdim=True)
        head_features = torch.cat(
            (
                pair_embeddings,
                row_context.expand(-1, num_nodes, -1),
                column_context.expand(num_nodes, -1, -1),
                global_context.expand(num_nodes, num_nodes, -1),
            ),
            dim=-1,
        )
        delta_logits = self.output_head(head_features).squeeze(-1)
        delta_logits = 0.5 * (delta_logits + delta_logits.transpose(0, 1))
        delta_logits = delta_logits.masked_fill(diagonal, 0.0)
        pair_refined_logits = base_logits + alpha * delta_logits
        calibration_bias = pair_refined_logits.new_zeros(())
        for _ in range(self.CALIBRATION_STEPS):
            calibrated_adjacency = torch.sigmoid(pair_refined_logits + calibration_bias)
            calibrated_adjacency = calibrated_adjacency.masked_fill(diagonal, 0.0)
            current_mean_soft_degree = calibrated_adjacency.sum() / num_nodes
            current_density = current_mean_soft_degree / (num_nodes - 1)
            target_density = target_mean_soft_degree / (num_nodes - 1)
            calibration_bias = calibration_bias + self.CALIBRATION_STEP_SIZE * (
                target_density - current_density
            )

        refined_logits = pair_refined_logits + calibration_bias
        refined_logits = 0.5 * (refined_logits + refined_logits.transpose(0, 1))
        refined_logits = refined_logits.masked_fill(diagonal, 0.0)
        refined_adjacency = torch.sigmoid(refined_logits).masked_fill(diagonal, 0.0)
        refined_mean_soft_degree = refined_adjacency.sum() / num_nodes
        return {
            "logits": refined_logits,
            "adjacency": refined_adjacency,
            "base_logits": base_logits,
            "delta_logits": delta_logits,
            "alpha": alpha,
            "delta_log_degree": delta_log_degree,
            "degree_scale": degree_scale,
            "initial_mean_soft_degree": initial_mean_soft_degree,
            "target_mean_soft_degree": target_mean_soft_degree,
            "refined_mean_soft_degree": refined_mean_soft_degree,
            "calibration_bias": calibration_bias,
        }


class SharedOneLayerGCN(nn.Module):
    """One standard dense GCN layer for next-step dynamics prediction.

    Given the TCN node features and the soft adjacency matrix, it adds an
    identity self loop, applies the standard symmetric degree
    normalization

        A_norm = D^{-1/2} (A + I) D^{-1/2},

    performs a single neighbor aggregation, and maps the aggregated TCN
    node features with one trainable linear map (with bias) directly to
    per-node next-step prediction logits. The adjacency multiplication
    direction matches the dense GIN it replaces (no transposition), the
    output shape and call interface match the original decoder, and the
    output is logits (no sigmoid is applied inside).
    """

    def __init__(self, hidden_dim: int = 128) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        self.hidden_dim = hidden_dim
        self.linear = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        temporal_hidden: torch.Tensor,
        soft_adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """Predict next-state logits [R, T-1, N] from [R, N, T, D]."""
        if temporal_hidden.ndim != 4:
            raise ValueError("temporal_hidden must have shape [R, N, T, D]")
        _, num_nodes, time_steps, hidden_dim = temporal_hidden.shape
        if hidden_dim != self.hidden_dim:
            raise ValueError("temporal hidden dimension does not match GCN")
        if soft_adjacency.shape != (num_nodes, num_nodes):
            raise ValueError("soft_adjacency shape does not match node count")
        identity = torch.eye(
            num_nodes,
            dtype=soft_adjacency.dtype,
            device=soft_adjacency.device,
        )
        adjacency = soft_adjacency + identity
        degree = adjacency.sum(dim=1)
        degree_inv_sqrt = degree.pow(-0.5)
        normalized = (
            degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]
        )
        prev_hidden = temporal_hidden[:, :, :-1, :].permute(0, 2, 1, 3)
        aggregated = torch.einsum(
            "ij,...jd->...id",
            normalized,
            prev_hidden,
        )
        return self.linear(aggregated).squeeze(-1)
