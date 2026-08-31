"""Shared graph-conditioned liquid dynamics predictor."""

from __future__ import annotations

import torch
from ncps.torch import CfC
from torch import nn


class LiquidGraphDynamicsPredictor(nn.Module):
    """Perform next-step state prediction conditioned on a soft graph adjacency."""

    def __init__(self, input_dim: int = 1, hidden_dim: int = 128) -> None:
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.cfc = CfC(
            input_size=2 * input_dim,
            units=hidden_dim,
            return_sequences=True,
            batch_first=True,
        )
        self.output_head = nn.Linear(hidden_dim, input_dim)

    def forward(
        self,
        x: torch.Tensor,
        soft_adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """Return next-step predictions conditioned on the shared soft graph."""
        if x.ndim != 4:
            raise ValueError("x must have shape [R, N, T, D]")
        if soft_adjacency.ndim != 2:
            raise ValueError("soft_adjacency must have shape [N, N]")

        rollouts, num_nodes, time_steps, input_dim = x.shape
        if soft_adjacency.shape != (num_nodes, num_nodes):
            raise ValueError("soft_adjacency shape does not match node count")
        if input_dim != self.input_dim:
            raise ValueError("x channel dimension does not match input_dim")
        if time_steps < 2:
            raise ValueError("x must contain at least two states")
        if not bool(torch.isfinite(x).all()):
            raise ValueError("x must contain only finite values")
        if not bool(torch.isfinite(soft_adjacency).all()):
            raise ValueError("soft_adjacency must contain only finite values")

        diagonal = torch.eye(
            num_nodes,
            dtype=torch.bool,
            device=soft_adjacency.device,
        )
        adjacency = soft_adjacency.masked_fill(diagonal, 0.0)
        degree = adjacency.sum(dim=1).clamp_min(1e-8)
        degree_inv_sqrt = degree.pow(-0.5)
        normalized_adjacency = (
            degree_inv_sqrt[:, None]
            * adjacency
            * degree_inv_sqrt[None, :]
        )

        current_x = x[:, :, :-1, :]
        neighbor_x = torch.einsum(
            "ij,rjtd->ritd",
            normalized_adjacency,
            current_x,
        )
        liquid_input = torch.cat([current_x, neighbor_x], dim=-1).reshape(
            rollouts * num_nodes,
            time_steps - 1,
            2 * input_dim,
        )

        sequence_hidden, _ = self.cfc(liquid_input)
        predictions = self.output_head(sequence_hidden).reshape(
            rollouts,
            num_nodes,
            time_steps - 1,
            input_dim,
        )
        predictions = predictions.permute(0, 2, 1, 3)
        if self.input_dim == 1:
            return predictions.squeeze(-1)
        return predictions
