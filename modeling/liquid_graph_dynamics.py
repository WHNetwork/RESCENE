"""Shared CfC temporal encoder for node dynamics."""

from __future__ import annotations

import torch
from ncps.torch import CfC
from torch import nn


class SharedDynamicsCfC(nn.Module):
    """Causally encode every node history with one shared CfC."""

    def __init__(self, input_dim: int = 1, hidden_dim: int = 128) -> None:
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("CfC dimensions must be positive")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.cfc = CfC(
            input_size=input_dim,
            units=hidden_dim,
            return_sequences=True,
            batch_first=True,
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode [R, N, T, D] as temporal representations [R, N, T, H]."""
        if x.ndim != 4:
            raise ValueError("x must have shape [R, N, T, D]")
        rollouts, num_nodes, time_steps, input_dim = x.shape
        if input_dim != self.input_dim:
            raise ValueError("x channel dimension does not match input_dim")
        if time_steps < 2:
            raise ValueError("x must contain at least two states")
        node_sequences = x.reshape(
            rollouts * num_nodes,
            time_steps,
            input_dim,
        )
        sequence_hidden, _ = self.cfc(node_sequences)
        return sequence_hidden.reshape(
            rollouts,
            num_nodes,
            time_steps,
            self.hidden_dim,
        )
