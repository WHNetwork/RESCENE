"""Shared pairwise Markov dynamics prediction for continuous large graphs."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class SharedContinuousPairwiseDynamics(nn.Module):
    """Predict one-step deltas with adjacency-gated pairwise messages."""

    def __init__(
        self,
        hidden_dim: int = 128,
        output_dim: int = 4,
        pair_chunk_size: int = 64,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or output_dim != 4:
            raise ValueError("hidden_dim must be positive and output_dim must be 4")
        if pair_chunk_size <= 0:
            raise ValueError("pair_chunk_size must be positive")
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.pair_chunk_size = pair_chunk_size
        self.pair_mlp = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.output_mlp = nn.Sequential(
            nn.Linear(4 + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def _aggregate_target_chunk(
        self,
        target_state: torch.Tensor,
        source_state: torch.Tensor,
        adjacency_chunk: torch.Tensor,
    ) -> torch.Tensor:
        num_observations, target_count, _ = target_state.shape
        num_sources = source_state.shape[1]
        target_pairs = target_state[:, :, None, :].expand(
            num_observations, target_count, num_sources, 4
        )
        source_pairs = source_state[:, None, :, :].expand(
            num_observations, target_count, num_sources, 4
        )
        pair_state = torch.cat((target_pairs, source_pairs), dim=-1)
        pair_messages = self.pair_mlp(pair_state)
        return (
            pair_messages * adjacency_chunk[None, :, :, None]
        ).sum(dim=2)

    def forward(
        self,
        state: torch.Tensor,
        soft_adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """Predict normalized deltas [R, T, N, 4] from current states."""
        if state.ndim != 4 or state.shape[-1] != 4:
            raise ValueError("state must have shape [R, T, N, 4]")
        rollouts, time_steps, num_nodes, _ = state.shape
        if soft_adjacency.shape != (num_nodes, num_nodes):
            raise ValueError("soft_adjacency shape does not match node count")

        diagonal = torch.eye(
            num_nodes,
            dtype=torch.bool,
            device=soft_adjacency.device,
        )
        adjacency = soft_adjacency.masked_fill(diagonal, 0.0)
        observations = state.reshape(rollouts * time_steps, num_nodes, 4)
        observation_predictions = []
        for observation_index in range(observations.shape[0]):
            source_state = observations[observation_index : observation_index + 1]
            target_predictions = []
            for target_start in range(0, num_nodes, self.pair_chunk_size):
                target_end = min(target_start + self.pair_chunk_size, num_nodes)
                target_state = source_state[:, target_start:target_end]
                adjacency_chunk = adjacency[target_start:target_end]
                if torch.is_grad_enabled():
                    aggregated = checkpoint(
                        self._aggregate_target_chunk,
                        target_state,
                        source_state,
                        adjacency_chunk,
                        use_reentrant=False,
                    )
                else:
                    aggregated = self._aggregate_target_chunk(
                        target_state,
                        source_state,
                        adjacency_chunk,
                    )
                node_input = torch.cat((target_state, aggregated), dim=-1)
                target_predictions.append(self.output_mlp(node_input))
            observation_predictions.append(
                torch.cat(target_predictions, dim=1)
            )
        prediction = torch.cat(observation_predictions, dim=0)
        return prediction.reshape(rollouts, time_steps, num_nodes, 4)


def continuous_dynamics_prediction_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    num_channels: int,
) -> torch.Tensor:
    """Mean squared next-delta error over the real state channels."""
    if target.ndim != 4 or target.shape[-1] != 4:
        raise ValueError("target must have shape [R, T, N, 4]")
    if num_channels not in {1, 4}:
        raise ValueError("num_channels must be 1 or 4")
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes do not match")
    return F.mse_loss(
        prediction[..., :num_channels],
        target[..., :num_channels],
    )
