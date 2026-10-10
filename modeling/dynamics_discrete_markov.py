"""Shared one-step Markov GCN dynamics for discrete large graphs."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SharedDiscreteMarkovGCN(nn.Module):
    """Predict binary next-state logits from only the current state and graph."""

    def __init__(self, input_dim: int = 1, hidden_dim: int = 128) -> None:
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.node_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.output_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        current_state: torch.Tensor,
        soft_adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """Return next-state logits [R, T, N] for states [R, T, N, C]."""
        if current_state.ndim != 4:
            raise ValueError("current_state must have shape [R, T, N, C]")
        _, _, num_nodes, input_dim = current_state.shape
        if input_dim != self.input_dim:
            raise ValueError("current_state channel dimension does not match input_dim")
        if soft_adjacency.shape != (num_nodes, num_nodes):
            raise ValueError("soft_adjacency shape does not match node count")

        diagonal = torch.eye(
            num_nodes,
            dtype=torch.bool,
            device=soft_adjacency.device,
        )
        adjacency = soft_adjacency.masked_fill(diagonal, 0.0)
        soft_degree = adjacency.sum(dim=1)

        self_hidden = self.node_encoder(current_state)
        neighbor_hidden = torch.einsum(
            "ij,rtjh->rtih",
            adjacency,
            self_hidden,
        )
        degree_feature = soft_degree.view(1, 1, num_nodes, 1).expand(
            current_state.shape[0],
            current_state.shape[1],
            num_nodes,
            1,
        )
        fused = torch.cat(
            (self_hidden, neighbor_hidden, degree_feature),
            dim=-1,
        )
        return self.output_mlp(fused).squeeze(-1)


def discrete_markov_dynamics_loss(
    next_state_logits: torch.Tensor,
    next_state: torch.Tensor,
) -> torch.Tensor:
    """Mean BCEWithLogits over one-step transitions and nodes."""
    if next_state.ndim != 4 or next_state.shape[-1] != 1:
        raise ValueError("next_state must have shape [R, T, N, 1]")
    targets = next_state[..., 0]
    if next_state_logits.shape != targets.shape:
        raise ValueError("next-state logits and targets have different shapes")
    return F.binary_cross_entropy_with_logits(next_state_logits, targets)


def discrete_markov_next_step_accuracy(
    next_state_logits: torch.Tensor,
    next_state: torch.Tensor,
) -> torch.Tensor:
    """Return binary one-step accuracy for display and evaluation only."""
    if next_state.ndim != 4 or next_state.shape[-1] != 1:
        raise ValueError("next_state must have shape [R, T, N, 1]")
    targets = next_state[..., 0]
    if next_state_logits.shape != targets.shape:
        raise ValueError("next-state logits and targets have different shapes")
    predictions = torch.sigmoid(next_state_logits) >= 0.5
    return (predictions == (targets >= 0.5)).float().mean()
