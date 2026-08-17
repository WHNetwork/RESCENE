"""Size-agnostic one-hop graph energy model for RESCENE Stage 3."""

from __future__ import annotations

import torch
from torch import nn

from modeling.v3_langevin_ebm import CausalTCNBlock


class RESCENEGraphEBM(nn.Module):
    """Map trajectories and a binary undirected adjacency to total energy."""

    def __init__(
        self,
        input_dim: int = 1,
        d_model: int = 64,
        tcn_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or d_model <= 0 or tcn_layers <= 0:
            raise ValueError("input_dim, d_model, and tcn_layers must be positive")
        if dropout != 0.0:
            raise ValueError("v4 graph EBM dropout must be exactly 0")

        self.input_dim = input_dim
        self.d_model = d_model
        self.input_projection = nn.Conv1d(input_dim, d_model, kernel_size=1)
        self.tcn = nn.ModuleList(
            CausalTCNBlock(
                d_model=d_model,
                dilation=2**layer_index,
                dropout=0.0,
            )
            for layer_index in range(tcn_layers)
        )
        self.message_projection = nn.Linear(d_model, d_model)
        self.energy_head = nn.Sequential(
            nn.Linear(2 * d_model + 1, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    @staticmethod
    def logits_to_soft_adjacency(
        edge_logits: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        if edge_logits.ndim != 3 or edge_logits.shape[-2] != edge_logits.shape[-1]:
            raise ValueError("edge_logits must have shape [batch, nodes, nodes]")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        symmetric_logits = 0.5 * (
            edge_logits + edge_logits.transpose(-1, -2)
        )
        adjacency = torch.sigmoid(symmetric_logits / temperature)
        diagonal = torch.eye(
            edge_logits.shape[-1],
            dtype=torch.bool,
            device=edge_logits.device,
        )
        return adjacency.masked_fill(diagonal, 0.0)

    @staticmethod
    def logits_to_straight_through_adjacency(
        edge_logits: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Return hard-binary forward values with sigmoid surrogate gradients."""
        if edge_logits.ndim != 3 or edge_logits.shape[-2] != edge_logits.shape[-1]:
            raise ValueError("edge_logits must have shape [batch, nodes, nodes]")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        symmetric_logits = 0.5 * (
            edge_logits + edge_logits.transpose(-1, -2)
        )
        soft_adjacency = torch.sigmoid(symmetric_logits / temperature)
        hard_adjacency = (soft_adjacency >= 0.5).to(soft_adjacency.dtype)
        adjacency = hard_adjacency + (
            soft_adjacency - soft_adjacency.detach()
        )
        diagonal = torch.eye(
            edge_logits.shape[-1],
            dtype=torch.bool,
            device=edge_logits.device,
        )
        return adjacency.masked_fill(diagonal, 0.0)

    def _one_hop_messages(
        self,
        node_features: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """Compute m_{r,i,t} = sum_j A_ij W_message h_{r,j,t}."""
        projected = self.message_projection(node_features)
        return torch.einsum("bij,brjtd->britd", adjacency, projected)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        """Return total graph energy for a binary or straight-through binary adjacency."""
        if x.ndim != 5:
            raise ValueError("x must have shape [batch, rollouts, nodes, time, channels]")
        if adjacency.ndim != 3:
            raise ValueError("adjacency must have shape [batch, nodes, nodes]")
        batch_size, rollouts, num_nodes, time_steps, input_dim = x.shape
        if adjacency.shape != (batch_size, num_nodes, num_nodes):
            raise ValueError("adjacency batch and node dimensions must match x")
        if time_steps < 2:
            raise ValueError("x must contain at least two time steps")
        if input_dim != self.input_dim:
            raise ValueError("x channel dimension does not match input_dim")
        diagonal_mask = torch.eye(
            num_nodes, dtype=torch.bool, device=adjacency.device
        )
        off_diagonal = adjacency.masked_select(~diagonal_mask)
        if not bool(((off_diagonal == 0) | (off_diagonal == 1)).all().item()):
            raise ValueError("adjacency off-diagonal values must be binary (0 or 1)")
        if not torch.equal(adjacency, adjacency.transpose(-1, -2)):
            raise ValueError("adjacency must be symmetric")
        if bool((torch.diagonal(adjacency, dim1=-2, dim2=-1) != 0).any().item()):
            raise ValueError("adjacency diagonal must be zero")

        temporal = x.reshape(
            batch_size * rollouts * num_nodes,
            time_steps,
            input_dim,
        ).transpose(1, 2)
        temporal = self.input_projection(temporal)
        for block in self.tcn:
            temporal = block(temporal)
        node_features = temporal.transpose(1, 2).reshape(
            batch_size,
            rollouts,
            num_nodes,
            time_steps,
            self.d_model,
        )

        messages = self._one_hop_messages(node_features, adjacency)
        degree = adjacency.sum(dim=-1)[:, None, :, None, None].expand(
            batch_size, rollouts, num_nodes, time_steps, 1
        )
        node_energy = self.energy_head(
            torch.cat((node_features, messages, degree), dim=-1)
        ).squeeze(-1)
        rollout_time_energy = node_energy.sum(dim=2)
        return rollout_time_energy.mean(dim=(1, 2))
