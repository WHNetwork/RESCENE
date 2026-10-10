"""Shared residual large-graph refinement with degree calibration."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class SharedLargeGraphRefiner(nn.Module):
    """Node-count-independent, permutation-equivariant pairwise refiner."""

    CALIBRATION_STEPS = 32
    CALIBRATION_STEP_SIZE = 4.0

    def __init__(
        self,
        pair_hidden_dim: int = 64,
        head_hidden_dim: int = 128,
        dropout: float = 0.0,
        alpha_max: float | None = None,
    ) -> None:
        super().__init__()
        if pair_hidden_dim <= 0 or head_hidden_dim <= 0:
            raise ValueError("refiner dimensions must be positive")
        if alpha_max is not None and alpha_max <= 0.0:
            raise ValueError("alpha_max must be positive when provided")
        self.pair_hidden_dim = pair_hidden_dim
        self.head_hidden_dim = head_hidden_dim
        self.alpha_max = alpha_max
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
        if self.alpha_max is None:
            alpha = F.softplus(raw_alpha)
        else:
            alpha = self.alpha_max * torch.sigmoid(raw_alpha)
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

        first_linear = self.output_head[0]
        pair_weight, row_weight, column_weight, global_weight = (
            first_linear.weight.split(self.pair_hidden_dim, dim=1)
        )
        hidden = F.linear(
            pair_embeddings,
            pair_weight,
            first_linear.bias,
        )
        hidden += F.linear(row_context, row_weight, None)
        hidden += F.linear(column_context, column_weight, None)
        hidden += F.linear(global_context, global_weight, None)
        hidden = F.gelu(hidden)
        delta_logits = self.output_head[2](hidden).squeeze(-1)
        delta_logits = 0.5 * (delta_logits + delta_logits.transpose(0, 1))
        delta_logits = delta_logits.masked_fill(diagonal, 0.0)
        pair_refined_logits = base_logits + alpha * delta_logits
        calibration_bias = pair_refined_logits.new_zeros(())
        for _ in range(self.CALIBRATION_STEPS):
            calibrated_adjacency = torch.sigmoid(
                pair_refined_logits + calibration_bias
            )
            calibrated_adjacency = calibrated_adjacency.masked_fill(
                diagonal,
                0.0,
            )
            current_mean_soft_degree = calibrated_adjacency.sum() / num_nodes
            current_density = current_mean_soft_degree / (num_nodes - 1)
            target_density = target_mean_soft_degree / (num_nodes - 1)
            calibration_bias = calibration_bias + self.CALIBRATION_STEP_SIZE * (
                target_density - current_density
            )

        refined_logits = pair_refined_logits + calibration_bias
        refined_logits = 0.5 * (
            refined_logits + refined_logits.transpose(0, 1)
        )
        refined_logits = refined_logits.masked_fill(diagonal, 0.0)
        refined_adjacency = torch.sigmoid(refined_logits).masked_fill(
            diagonal,
            0.0,
        )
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
