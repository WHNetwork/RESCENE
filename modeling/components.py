"""Shared modeling components for the active RESCENE structural model."""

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
