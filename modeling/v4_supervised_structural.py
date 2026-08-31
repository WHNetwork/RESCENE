"""V4 supervised structural inference with node-first attention."""

from __future__ import annotations

import math

import torch
from torch import nn

from modeling.components import (
    CausalTCNBlock,
    _sinusoidal_position_encoding,
)


class RESCENEV4SupervisedStructuralModel(nn.Module):
    """Predict structure with node-first attention and mean pair aggregation."""

    def __init__(
        self,
        input_dim: int = 1,
        d_model: int = 64,
        n_heads: int = 4,
        tcn_layers: int = 2,
        temporal_layers: int = 1,
        node_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or d_model <= 0:
            raise ValueError("input_dim and d_model must be positive")
        if n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by a positive n_heads")
        if tcn_layers <= 0 or temporal_layers <= 0 or node_layers <= 0:
            raise ValueError("all layer counts must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.input_dim = input_dim
        self.d_model = d_model
        self.input_projection = nn.Conv1d(input_dim, d_model, kernel_size=1)
        self.tcn = nn.ModuleList(
            CausalTCNBlock(d_model, dilation=2**layer_index, dropout=dropout)
            for layer_index in range(tcn_layers)
        )

        node_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.node_transformer = nn.TransformerEncoder(
            node_layer,
            num_layers=node_layers,
            norm=nn.LayerNorm(d_model),
        )
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(
            temporal_layer,
            num_layers=temporal_layers,
            norm=nn.LayerNorm(d_model),
        )

        self.query_projection = nn.Linear(d_model, d_model, bias=False)
        self.key_projection = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map [B, R, N, T, C] trajectories to [B, N, N] edge logits."""
        if x.ndim != 5:
            raise ValueError("x must have shape [batch, rollouts, nodes, time, channels]")
        batch_size, rollouts, num_nodes, time_steps, input_dim = x.shape
        if num_nodes < 2:
            raise ValueError("x must contain at least two nodes")
        if time_steps < 2:
            raise ValueError("x must contain at least two time steps")
        if input_dim != self.input_dim:
            raise ValueError("x channel dimension does not match input_dim")

        tokens = x.reshape(
            batch_size * rollouts * num_nodes,
            time_steps,
            input_dim,
        ).transpose(1, 2)
        tokens = self.input_projection(tokens)
        for block in self.tcn:
            tokens = block(tokens)
        tokens = tokens.transpose(1, 2).reshape(
            batch_size,
            rollouts,
            num_nodes,
            time_steps,
            self.d_model,
        )

        node_tokens = tokens.permute(0, 1, 3, 2, 4).reshape(
            batch_size * rollouts * time_steps,
            num_nodes,
            self.d_model,
        )
        node_tokens = self.node_transformer(node_tokens)
        tokens = node_tokens.reshape(
            batch_size,
            rollouts,
            time_steps,
            num_nodes,
            self.d_model,
        ).permute(0, 1, 3, 2, 4)

        temporal_tokens = tokens.reshape(
            batch_size * rollouts * num_nodes,
            time_steps,
            self.d_model,
        )
        temporal_tokens = temporal_tokens + _sinusoidal_position_encoding(
            time_steps,
            self.d_model,
            temporal_tokens.device,
            temporal_tokens.dtype,
        )
        causal_mask = torch.triu(
            torch.ones(
                time_steps,
                time_steps,
                dtype=torch.bool,
                device=x.device,
            ),
            diagonal=1,
        )
        temporal_tokens = self.temporal_transformer(
            temporal_tokens,
            mask=causal_mask,
        )
        tokens = temporal_tokens.reshape(
            batch_size,
            rollouts,
            num_nodes,
            time_steps,
            self.d_model,
        )

        structural_tokens = tokens.permute(0, 1, 3, 2, 4)
        queries = self.query_projection(structural_tokens)
        keys = self.key_projection(structural_tokens)
        pair_scores = torch.matmul(queries, keys.transpose(-1, -2)) / math.sqrt(
            self.d_model
        )
        pair_scores = 0.5 * (pair_scores + pair_scores.transpose(-1, -2))
        pair_scores = pair_scores[:, :, 1:, :, :]
        pair_scores = pair_scores.mean(dim=2)
        pair_scores = pair_scores.mean(dim=1)
        diagonal = torch.eye(num_nodes, dtype=torch.bool, device=x.device)
        return pair_scores.masked_fill(diagonal, 0.0)
