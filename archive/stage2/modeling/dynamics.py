"""Shared temporal encoders and one-layer graph dynamics prediction."""

from __future__ import annotations

import torch
from ncps.torch import CfC
from torch import nn
from torch.nn import functional as F

from modeling.components import CausalTCNBlock


class SharedDynamicsTCN(nn.Module):
    """Causally encode each node history with a shared TCN."""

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
        """Encode [R, N, T, C] as causal representations [R, N, T, H]."""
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


class SharedOneLayerGCN(nn.Module):
    """Apply one shared normalized graph aggregation and a linear output map."""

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
        """Predict next-state logits [R, T-1, N] from [R, N, T, H]."""
        if temporal_hidden.ndim != 4:
            raise ValueError("temporal_hidden must have shape [R, N, T, H]")
        _, num_nodes, _, hidden_dim = temporal_hidden.shape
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
        degree_inv_sqrt = adjacency.sum(dim=1).pow(-0.5)
        normalized = (
            degree_inv_sqrt[:, None]
            * adjacency
            * degree_inv_sqrt[None, :]
        )
        previous_hidden = temporal_hidden[:, :, :-1, :].permute(0, 2, 1, 3)
        aggregated = torch.einsum(
            "ij,...jd->...id",
            normalized,
            previous_hidden,
        )
        return self.linear(aggregated).squeeze(-1)


def dynamics_prediction_loss(
    next_state_logits: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Mean BCE over rollouts, valid within-rollout transitions, and nodes."""
    if x.ndim != 4 or x.shape[-1] != 1:
        raise ValueError("x must have shape [R, N, T, 1]")
    targets = x[:, :, 1:, 0].permute(0, 2, 1)
    if next_state_logits.shape != targets.shape:
        raise ValueError("next-state logits and targets have different shapes")
    return F.binary_cross_entropy_with_logits(next_state_logits, targets)


def next_step_accuracy(
    next_state_logits: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Return binary next-step accuracy for display and evaluation only."""
    if x.ndim != 4 or x.shape[-1] != 1:
        raise ValueError("x must have shape [R, N, T, 1]")
    targets = x[:, :, 1:, 0].permute(0, 2, 1)
    if next_state_logits.shape != targets.shape:
        raise ValueError("next-state logits and targets have different shapes")
    predictions = torch.sigmoid(next_state_logits) >= 0.5
    return (predictions == (targets >= 0.5)).float().mean()
