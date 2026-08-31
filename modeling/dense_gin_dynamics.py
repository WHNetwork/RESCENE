"""Shared temporal dynamics encoder and dense two-layer GIN predictor."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from modeling.components import CausalTCNBlock


class SharedDynamicsTCN(nn.Module):
    """Causally encode each node history without structural-kernel parameter sharing."""

    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 128,
        tcn_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0 or tcn_layers <= 0:
            raise ValueError("dynamics TCN dimensions and layer count must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.input_projection = nn.Conv1d(input_dim, hidden_dim, kernel_size=1)
        self.tcn = nn.ModuleList(
            CausalTCNBlock(
                hidden_dim,
                dilation=2**layer_index,
                dropout=dropout,
            )
            for layer_index in range(tcn_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode [R, N, T, C] as causal representations [R, N, T, D]."""
        if x.ndim != 4:
            raise ValueError("x must have shape [R, N, T, C]")
        rollouts, num_nodes, time_steps, input_dim = x.shape
        if time_steps < 2:
            raise ValueError("x must contain at least two states")
        if input_dim != self.input_dim:
            raise ValueError("x channel dimension does not match input_dim")
        hidden = x.reshape(
            rollouts * num_nodes,
            time_steps,
            input_dim,
        ).transpose(1, 2)
        hidden = self.input_projection(hidden)
        for block in self.tcn:
            hidden = block(hidden)
        return hidden.transpose(1, 2).reshape(
            rollouts,
            num_nodes,
            time_steps,
            self.hidden_dim,
        )


class DenseGINLayer(nn.Module):
    """Dense soft-adjacency GIN message passing with learnable epsilon."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(()))
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        soft_adjacency: torch.Tensor,
    ) -> torch.Tensor:
        messages = torch.einsum("ij,...jd->...id", soft_adjacency, hidden)
        return self.mlp((1.0 + self.eps) * hidden + messages)


class SharedDenseGIN(nn.Module):
    """One shared two-layer predictor for every observed dynamics family."""

    def __init__(self, hidden_dim: int = 128, num_layers: int = 2) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if num_layers != 2:
            raise ValueError("the first large-graph version requires two GIN layers")
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleList(
            DenseGINLayer(hidden_dim) for _ in range(num_layers)
        )
        self.output_projection = nn.Linear(hidden_dim, 1)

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
            raise ValueError("temporal hidden dimension does not match DenseGIN")
        if soft_adjacency.shape != (num_nodes, num_nodes):
            raise ValueError("soft_adjacency shape does not match node count")
        hidden = temporal_hidden[:, :, :-1, :].permute(0, 2, 1, 3)
        for layer in self.layers:
            hidden = layer(hidden, soft_adjacency)
        return self.output_projection(hidden).squeeze(-1)


def dynamics_prediction_loss(
    next_state_logits: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Mean BCE over every rollout, valid within-rollout transition, and node."""
    if x.ndim != 4 or x.shape[-1] != 1:
        raise ValueError("x must have shape [R, N, T, 1]")
    targets = x[:, :, 1:, 0].permute(0, 2, 1)
    if next_state_logits.shape != targets.shape:
        raise ValueError("next-state logits and targets have different shapes")
    return F.binary_cross_entropy_with_logits(next_state_logits, targets)
