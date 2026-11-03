"""Empirical-only refiner with full-data quantiles beyond PyTorch's size limit.

Parameters and state_dict keys are inherited unchanged. The large-graph forward
below is copied from modeling/large_refiner.py; only quantile computation differs.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from modeling.large_refiner import SharedLargeGraphRefiner

QUANTILE_LIMIT = 1 << 24


def _calibration_quantiles(values: torch.Tensor) -> torch.Tensor:
    """Exact full-data linear quantiles; no sampling or averaging chunk quantiles."""
    sorted_values = torch.sort(values.flatten()).values
    # Float64 ranks avoid loss of integer-index precision above 2**24.
    q = torch.tensor((0.50, 0.75, 0.90, 0.95), dtype=torch.float64, device=values.device)
    ranks = q * (sorted_values.numel() - 1)
    below = ranks.floor().to(torch.long)
    above = ranks.ceil().to(torch.long)
    weights = (ranks - below).to(values.dtype)
    result = torch.lerp(sorted_values[below], sorted_values[above], weights)
    # Match torch.quantile, which propagates NaN rather than ignoring it.
    return result.masked_fill(torch.isnan(values).any(), float("nan"))


class EmpiricalLargeGraphRefiner(SharedLargeGraphRefiner):
    """Same pretrained refiner, with a size-compatible quantile implementation."""

    def forward(
        self,
        z10: torch.Tensor,
        z15: torch.Tensor,
        z20: torch.Tensor,
        lagged_correlation: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Small graphs retain the original execution path, including validation.
        if z10.ndim == 2 and z10.shape[0] * (z10.shape[0] - 1) <= QUANTILE_LIMIT:
            return super().forward(z10, z15, z20, lagged_correlation)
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
                *_calibration_quantiles(base_values).unbind(),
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
