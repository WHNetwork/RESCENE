"""Differentiable, node-count-independent graph energy model for RESCENE v3."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _sinusoidal_position_encoding(
    length: int,
    d_model: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create an unbounded sinusoidal time encoding with shape [1, length, D]."""
    positions = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / d_model)
    )
    angles = positions * frequencies.unsqueeze(0)
    encoding = torch.zeros(length, d_model, device=device, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(angles)
    encoding[:, 1::2] = torch.cos(angles[:, : d_model // 2])
    return encoding.to(dtype=dtype).unsqueeze(0)


class CausalTCNBlock(nn.Module):
    """Residual temporal convolution block using strictly left padding."""

    def __init__(self, d_model: int, dilation: int, dropout: float) -> None:
        super().__init__()
        kernel_size = 3
        self.left_padding = dilation * (kernel_size - 1)
        self.conv1 = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        self.conv2 = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.output_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def _causal_convolution(
        self,
        inputs: torch.Tensor,
        convolution: nn.Conv1d,
    ) -> torch.Tensor:
        return convolution(F.pad(inputs, (self.left_padding, 0)))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs
        hidden = self._causal_convolution(inputs, self.conv1)
        hidden = self.norm1(hidden.transpose(1, 2)).transpose(1, 2)
        hidden = self.dropout(F.gelu(hidden))
        hidden = self._causal_convolution(hidden, self.conv2)
        hidden = self.norm2(hidden.transpose(1, 2)).transpose(1, 2)
        hidden = self.dropout(F.gelu(hidden))
        return self.output_norm((residual + hidden).transpose(1, 2)).transpose(1, 2)


class GraphConditionedObjectBlock(nn.Module):
    """Self-attention over nodes with differentiable adjacency-gated messages."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5

        self.qkv_projection = nn.Linear(d_model, 3 * d_model)
        self.output_projection = nn.Linear(d_model, d_model, bias=False)
        self.attention_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )
        self.ffn_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        tokens: torch.Tensor,
        soft_adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """Transform [M, N, D] tokens using matching [M, N, N] soft graphs."""
        num_slices, num_nodes, d_model = tokens.shape
        qkv = self.qkv_projection(tokens).reshape(
            num_slices,
            num_nodes,
            3,
            self.n_heads,
            self.head_dim,
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        queries, keys, values = qkv.unbind(dim=0)

        attention_logits = torch.matmul(queries, keys.transpose(-2, -1))
        attention_probabilities = torch.softmax(
            attention_logits * self.scale,
            dim=-1,
        )
        attention_probabilities = self.attention_dropout(attention_probabilities)

        # G_ij = P_ij * A_ij. Deliberately do not renormalize after gating.
        graph_gates = soft_adjacency.unsqueeze(1)
        gated_probabilities = attention_probabilities * graph_gates
        messages = torch.matmul(gated_probabilities, values)
        messages = messages.transpose(1, 2).reshape(num_slices, num_nodes, d_model)
        messages = self.residual_dropout(self.output_projection(messages))

        tokens = self.attention_norm(tokens + messages)
        ffn_output = self.residual_dropout(self.ffn(tokens))
        return self.ffn_norm(tokens + ffn_output)


class RESCENELangevinEBM(nn.Module):
    """Continuous graph-logit energy E_theta(Z, X) for variable-size networks."""

    def __init__(
        self,
        input_dim: int = 1,
        d_model: int = 128,
        n_heads: int = 4,
        tcn_layers: int = 3,
        temporal_layers: int = 2,
        object_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or d_model <= 0:
            raise ValueError("input_dim and d_model must be positive")
        if n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by a positive n_heads")
        if tcn_layers <= 0 or temporal_layers <= 0 or object_layers <= 0:
            raise ValueError("all layer counts must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.input_dim = input_dim
        self.d_model = d_model

        self.past_projection = nn.Conv1d(input_dim, d_model, kernel_size=1)
        self.tcn = nn.ModuleList(
            CausalTCNBlock(
                d_model=d_model,
                dilation=2**layer_index,
                dropout=dropout,
            )
            for layer_index in range(tcn_layers)
        )

        temporal_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.temporal_transformer = nn.TransformerEncoder(
            temporal_layer,
            num_layers=temporal_layers,
            norm=nn.LayerNorm(d_model),
        )

        self.object_transformer = nn.ModuleList(
            GraphConditionedObjectBlock(
                d_model=d_model,
                n_heads=n_heads,
                dropout=dropout,
            )
            for _ in range(object_layers)
        )

        self.future_projection = nn.Linear(input_dim, d_model)
        self.energy_head = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    @staticmethod
    def edge_logits_to_soft_adjacency(
        edge_logits: torch.Tensor,
        adjacency_temperature: float = 1.0,
    ) -> torch.Tensor:
        """Map [B, N, N] logits to symmetric, zero-diagonal soft adjacency."""
        if edge_logits.ndim != 3 or edge_logits.shape[-2] != edge_logits.shape[-1]:
            raise ValueError("edge_logits must have shape [batch, nodes, nodes]")
        if adjacency_temperature <= 0:
            raise ValueError("adjacency_temperature must be positive")

        symmetric_logits = 0.5 * (
            edge_logits + edge_logits.transpose(-1, -2)
        )
        soft_adjacency = torch.sigmoid(
            symmetric_logits / adjacency_temperature
        )
        num_nodes = edge_logits.shape[-1]
        off_diagonal = ~torch.eye(
            num_nodes,
            dtype=torch.bool,
            device=edge_logits.device,
        )
        return soft_adjacency * off_diagonal.to(dtype=soft_adjacency.dtype)

    def forward(
        self,
        x: torch.Tensor,
        edge_logits: torch.Tensor,
        adjacency_temperature: float = 1.0,
    ) -> torch.Tensor:
        """Return one normalized scalar energy for each graph/trajectory sample."""
        if x.ndim != 5:
            raise ValueError("x must have shape [batch, rollouts, nodes, time, channels]")
        if edge_logits.ndim != 3:
            raise ValueError("edge_logits must have shape [batch, nodes, nodes]")

        batch_size, num_rollouts, num_nodes, num_steps, input_dim = x.shape
        if edge_logits.shape != (batch_size, num_nodes, num_nodes):
            raise ValueError("edge_logits batch and node dimensions must match x")
        if num_steps < 2:
            raise ValueError("x must contain at least two time steps")
        if input_dim != self.input_dim:
            raise ValueError("x channel dimension does not match input_dim")
        if adjacency_temperature <= 0:
            raise ValueError("adjacency_temperature must be positive")

        past = x[..., :-1, :]
        future = x[..., 1:, :]
        num_transitions = num_steps - 1

        # Shared causal TCN over every (batch, rollout, node) past sequence.
        temporal_tokens = past.reshape(
            batch_size * num_rollouts * num_nodes,
            num_transitions,
            input_dim,
        ).transpose(1, 2)
        temporal_tokens = self.past_projection(temporal_tokens)
        for block in self.tcn:
            temporal_tokens = block(temporal_tokens)
        temporal_tokens = temporal_tokens.transpose(1, 2)

        # Shared causal self-attention along the transition-time axis.
        temporal_tokens = temporal_tokens + _sinusoidal_position_encoding(
            num_transitions,
            self.d_model,
            temporal_tokens.device,
            temporal_tokens.dtype,
        )
        causal_mask = torch.triu(
            torch.ones(
                num_transitions,
                num_transitions,
                dtype=torch.bool,
                device=x.device,
            ),
            diagonal=1,
        )
        temporal_tokens = self.temporal_transformer(
            temporal_tokens,
            mask=causal_mask,
        )
        temporal_tokens = temporal_tokens.reshape(
            batch_size,
            num_rollouts,
            num_nodes,
            num_transitions,
            self.d_model,
        )

        # Shared graph-conditioned attention over nodes at each rollout/time slice.
        object_tokens = temporal_tokens.permute(0, 1, 3, 2, 4).reshape(
            batch_size * num_rollouts * num_transitions,
            num_nodes,
            self.d_model,
        )
        soft_adjacency = self.edge_logits_to_soft_adjacency(
            edge_logits,
            adjacency_temperature,
        )
        object_adjacency = soft_adjacency[:, None, None, :, :].expand(
            batch_size,
            num_rollouts,
            num_transitions,
            num_nodes,
            num_nodes,
        ).reshape(
            batch_size * num_rollouts * num_transitions,
            num_nodes,
            num_nodes,
        )
        for block in self.object_transformer:
            object_tokens = block(object_tokens, object_adjacency)
        graph_context = object_tokens.reshape(
            batch_size,
            num_rollouts,
            num_transitions,
            num_nodes,
            self.d_model,
        ).permute(0, 1, 3, 2, 4)

        future_embedding = self.future_projection(future)
        energy_features = torch.cat(
            (
                graph_context,
                future_embedding,
                graph_context - future_embedding,
                graph_context * future_embedding,
            ),
            dim=-1,
        )
        local_energy = self.energy_head(energy_features).squeeze(-1)

        # Normalize jointly over rollout, node, and transition axes.
        return local_energy.sum(dim=2).mean(dim=(1, 2))
