"""Frozen multiscale initialization and per-graph logit refinement."""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn

from modeling.large_multiscale_structural import (
    DEFAULT_SCALES,
    build_full_coverage_windows,
    lagged_correlation,
)
from modeling.v4_supervised_structural import (
    RESCENEV4SupervisedStructuralModel,
)


class FrozenMultiscaleKernelInitializer(nn.Module):
    """Convolve three permanently frozen V4 kernels over every node pair."""

    def __init__(
        self,
        small_model_config: dict[str, Any],
        pretrained_state_dict: dict[str, torch.Tensor],
        scales: tuple[int, ...] = DEFAULT_SCALES,
    ) -> None:
        super().__init__()
        if pretrained_state_dict is None:
            raise ValueError("pretrained_state_dict is required")
        if tuple(scales) != DEFAULT_SCALES:
            raise ValueError(f"scales must be {DEFAULT_SCALES}")
        base_kernel = RESCENEV4SupervisedStructuralModel(**small_model_config)
        base_kernel.load_state_dict(pretrained_state_dict, strict=True)
        self.scales = tuple(scales)
        self.kernels = nn.ModuleDict(
            {
                str(scale): copy.deepcopy(base_kernel)
                for scale in self.scales
            }
        )
        for kernel in self.kernels.values():
            kernel.requires_grad_(False)
            kernel.eval()

    def train(self, mode: bool = True) -> FrozenMultiscaleKernelInitializer:
        super().train(False)
        for kernel in self.kernels.values():
            kernel.requires_grad_(False)
            kernel.eval()
        return self

    def _predict_scale(
        self,
        x: torch.Tensor,
        lagged_scores: torch.Tensor,
        scale: int,
        window_batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, ...]]]:
        num_nodes = int(x.shape[1])
        windows, coverage = build_full_coverage_windows(lagged_scores, scale)
        logit_sum = x.new_zeros(num_nodes * num_nodes)
        kernel = self.kernels[str(scale)]
        for start in range(0, len(windows), window_batch_size):
            window_batch = windows[start : start + window_batch_size]
            window_indices = torch.tensor(
                window_batch,
                dtype=torch.long,
                device=x.device,
            )
            local_x = torch.stack(
                [x[:, indices, :, :] for indices in window_indices],
                dim=0,
            )
            local_logits = kernel(local_x)
            global_indices = (
                window_indices[:, :, None] * num_nodes
                + window_indices[:, None, :]
            ).reshape(-1)
            logit_sum = logit_sum.scatter_add(
                0,
                global_indices,
                local_logits.reshape(-1),
            )

        if bool((coverage <= 0).any()):
            raise RuntimeError(f"K={scale} coverage contains zero-count positions")
        counts = coverage.to(device=x.device, dtype=x.dtype).reshape(-1)
        logits = (logit_sum / counts).reshape(num_nodes, num_nodes)
        logits = 0.5 * (logits + logits.transpose(0, 1))
        diagonal = torch.eye(num_nodes, dtype=torch.bool, device=x.device)
        logits = logits.masked_fill(diagonal, 0.0)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError(f"K={scale} produced non-finite logits")
        return logits, coverage, windows

    def forward(
        self,
        x: torch.Tensor,
        window_batch_size: int,
    ) -> dict[str, Any]:
        if x.ndim != 4 or x.shape[-1] != 1:
            raise ValueError("x must have shape [R, N, T, 1]")
        if int(x.shape[1]) < max(self.scales):
            raise ValueError("graph is smaller than the largest kernel scale")
        if window_batch_size <= 0:
            raise ValueError("window_batch_size must be positive")

        with torch.no_grad():
            routing_scores = lagged_correlation(x)
            scale_logits = {}
            coverage = {}
            windows = {}
            for scale in self.scales:
                (
                    scale_logits[scale],
                    coverage[scale],
                    windows[scale],
                ) = self._predict_scale(
                    x,
                    routing_scores,
                    scale,
                    window_batch_size,
                )
            initial_logits = torch.stack(
                [scale_logits[scale] for scale in self.scales],
                dim=0,
            ).mean(dim=0)
            initial_logits = 0.5 * (
                initial_logits + initial_logits.transpose(0, 1)
            )
            diagonal = torch.eye(
                int(x.shape[1]),
                dtype=torch.bool,
                device=x.device,
            )
            initial_logits = initial_logits.masked_fill(diagonal, 0.0)
        return {
            "lagged_correlation": routing_scores,
            "scale_logits": scale_logits,
            "coverage": coverage,
            "windows": windows,
            "initial_logits": initial_logits,
        }


class LargeAlternatingRefinement(nn.Module):
    """Hold and optimize the logits of one large graph."""

    def __init__(self, initial_logits: torch.Tensor) -> None:
        super().__init__()
        if initial_logits.ndim != 2:
            raise ValueError("initial_logits must be a square matrix")
        if initial_logits.shape[0] != initial_logits.shape[1]:
            raise ValueError("initial_logits must be square")
        if not bool(torch.isfinite(initial_logits).all()):
            raise ValueError("initial_logits must be finite")
        initial_logits = initial_logits.detach().clone()
        self.register_buffer("initial_graph_logits", initial_logits.clone())
        self.graph_logits = nn.Parameter(initial_logits)

    def logits(self, initial: bool = False) -> torch.Tensor:
        values = self.initial_graph_logits if initial else self.graph_logits
        values = 0.5 * (values + values.transpose(0, 1))
        diagonal = torch.eye(
            int(values.shape[0]),
            dtype=torch.bool,
            device=values.device,
        )
        return values.masked_fill(diagonal, 0.0)

    def forward(self, initial: bool = False) -> torch.Tensor:
        adjacency = torch.sigmoid(
            self.initial_graph_logits if initial else self.graph_logits
        )
        adjacency = 0.5 * (adjacency + adjacency.transpose(0, 1))
        diagonal = torch.eye(
            int(adjacency.shape[0]),
            dtype=torch.bool,
            device=adjacency.device,
        )
        return adjacency.masked_fill(diagonal, 0.0)
