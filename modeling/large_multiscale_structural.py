"""Full-pair multiscale structural routing over pretrained small-graph kernels."""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn

from modeling.v3_supervised_structural import RESCENESupervisedStructuralModel


DEFAULT_SCALES = (10, 15, 20)
WINDOW_ROUTING_VERSION = "greedy_uncovered_pair_packing_v1"
SCALE_FUSION_CONFIG = {
    "d_model": 32,
    "n_heads": 4,
    "num_layers": 2,
    "dim_feedforward": 128,
    "dropout": 0.1,
}


def lagged_correlation(x: torch.Tensor) -> torch.Tensor:
    """Aggregate absolute one-step lagged correlation within rollouts only."""
    if x.ndim != 4 or x.shape[-1] != 1:
        raise ValueError("x must have shape [R, N, T, 1]")
    if x.shape[2] < 2:
        raise ValueError("lagged correlation requires at least two states")

    states = x[..., 0]
    num_nodes = int(states.shape[1])
    previous = states[:, :, :-1].permute(1, 0, 2).reshape(num_nodes, -1)
    following = states[:, :, 1:].permute(1, 0, 2).reshape(num_nodes, -1)
    previous = previous - previous.mean(dim=1, keepdim=True)
    following = following - following.mean(dim=1, keepdim=True)
    numerator = previous @ following.transpose(0, 1)
    denominator = torch.sqrt(
        previous.square().sum(dim=1, keepdim=True)
        * following.square().sum(dim=1, keepdim=True).transpose(0, 1)
    )
    directed = torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(torch.finfo(x.dtype).eps),
        torch.zeros_like(numerator),
    ).abs()
    scores = 0.5 * (directed + directed.transpose(0, 1))
    diagonal = torch.eye(num_nodes, dtype=torch.bool, device=x.device)
    scores = scores.masked_fill(diagonal, 0.0)
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("lagged correlation produced non-finite values")
    return scores


def _rank_nodes(scores: torch.Tensor, excluded: set[int]) -> list[int]:
    return sorted(
        (node for node in range(int(scores.shape[0])) if node not in excluded),
        key=lambda node: (-float(scores[node]), node),
    )


def build_full_coverage_windows(
    lagged_scores: torch.Tensor,
    window_size: int,
) -> tuple[list[tuple[int, ...]], torch.Tensor, dict[str, float | int]]:
    """Build deterministic priority windows and rescue every uncovered pair."""
    if lagged_scores.ndim != 2 or lagged_scores.shape[0] != lagged_scores.shape[1]:
        raise ValueError("lagged_scores must be square")
    num_nodes = int(lagged_scores.shape[0])
    if not 2 <= window_size <= num_nodes:
        raise ValueError("window_size must satisfy 2 <= K <= N")
    if not bool(torch.isfinite(lagged_scores).all()):
        raise ValueError("lagged_scores must be finite")
    if not torch.allclose(lagged_scores, lagged_scores.transpose(0, 1)):
        raise ValueError("lagged_scores must be symmetric")

    routing_scores = lagged_scores.detach().cpu()
    windows: list[tuple[int, ...]] = []
    window_sets: set[frozenset[int]] = set()
    coverage = torch.zeros((num_nodes, num_nodes), dtype=torch.long)
    uncovered_pairs = ~torch.eye(num_nodes, dtype=torch.bool)

    def add_window(nodes: tuple[int, ...]) -> bool:
        if len(nodes) != window_size or len(set(nodes)) != window_size:
            raise RuntimeError("window contains duplicate or missing nodes")
        key = frozenset(nodes)
        if key in window_sets:
            return False
        window_sets.add(key)
        windows.append(nodes)
        indices = torch.tensor(nodes, dtype=torch.long)
        coverage[indices[:, None], indices[None, :]] += 1
        uncovered_pairs[indices[:, None], indices[None, :]] = False
        return True

    for anchor in range(num_nodes):
        context = _rank_nodes(routing_scores[anchor], {anchor})
        add_window((anchor, *context[: window_size - 1]))
    anchor_window_count = len(windows)

    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    uncovered_pairs_after_anchor = int(
        uncovered_pairs[upper[0], upper[1]].sum().item()
    )
    while True:
        uncovered = uncovered_pairs[upper[0], upper[1]]
        if not bool(uncovered.any()):
            break
        uncovered_position = int(torch.nonzero(uncovered, as_tuple=False)[0, 0])
        first = int(upper[0, uncovered_position])
        second = int(upper[1, uncovered_position])
        selected = [first, second]
        seed_scores = torch.maximum(
            routing_scores[first],
            routing_scores[second],
        )
        while len(selected) < window_size:
            new_pair_counts = uncovered_pairs[:, selected].sum(dim=1)
            selected_indices = torch.tensor(selected, dtype=torch.long)
            new_pair_counts[selected_indices] = -1
            best_new_pair_count = int(new_pair_counts.max().item())
            eligible = new_pair_counts == best_new_pair_count
            eligible_scores = seed_scores.masked_fill(
                ~eligible,
                -torch.inf,
            )
            best_routing_score = eligible_scores.max()
            chosen = int(
                torch.nonzero(
                    eligible & (eligible_scores == best_routing_score),
                    as_tuple=False,
                )[0, 0]
            )
            selected.append(chosen)
        if not add_window(tuple(selected)):
            raise RuntimeError("greedy rescue produced a duplicate window")

    if bool((coverage[upper[0], upper[1]] < 1).any()):
        raise RuntimeError(f"K={window_size} routing left uncovered node pairs")
    off_diagonal_coverage = coverage[upper[0], upper[1]].to(torch.float32)
    statistics: dict[str, float | int] = {
        "window_count": len(windows),
        "anchor_window_count": anchor_window_count,
        "rescue_window_count": len(windows) - anchor_window_count,
        "uncovered_pairs_after_anchor": uncovered_pairs_after_anchor,
        "naive_rescue_window_upper_bound": uncovered_pairs_after_anchor,
        "coverage_min": int(off_diagonal_coverage.min().item()),
        "coverage_mean": float(off_diagonal_coverage.mean().item()),
        "coverage_max": int(off_diagonal_coverage.max().item()),
    }
    return windows, coverage, statistics


class ScaleFusionTransformer(nn.Module):
    """Fuse the K10/K15/K20 logits independently for every node pair."""

    def __init__(
        self,
        d_model: int = 32,
        n_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.scalar_projection = nn.Linear(1, d_model)
        self.scale_embedding = nn.Parameter(torch.empty(3, d_model))
        nn.init.normal_(self.scale_embedding, mean=0.0, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )
        self.output_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)

    def forward(
        self,
        stacked_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[int, int, int]]:
        if stacked_logits.ndim != 3 or stacked_logits.shape[0] != 3:
            raise ValueError("stacked_logits must have shape [3, N, N]")
        if stacked_logits.shape[1] != stacked_logits.shape[2]:
            raise ValueError("scale logits must be square")
        num_nodes = int(stacked_logits.shape[1])
        pair_scalars = stacked_logits.permute(1, 2, 0).reshape(
            num_nodes * num_nodes,
            3,
            1,
        )
        pair_tokens = self.scalar_projection(pair_scalars)
        pair_tokens = pair_tokens + self.scale_embedding.unsqueeze(0)
        encoded_tokens = self.transformer(pair_tokens)
        pooled = encoded_tokens.mean(dim=1)
        delta_logits = self.output_head(pooled).reshape(num_nodes, num_nodes)
        return delta_logits, tuple(pair_tokens.shape)


class LargeMultiscaleStructuralModel(nn.Module):
    """Three frozen pretrained kernels followed by trainable scale fusion."""

    def __init__(
        self,
        small_model_config: dict[str, Any],
        pretrained_state_dict: dict[str, torch.Tensor],
        scales: tuple[int, ...] = DEFAULT_SCALES,
    ) -> None:
        super().__init__()
        if pretrained_state_dict is None:
            raise ValueError(
                "pretrained_state_dict is required for frozen structural kernels"
            )
        if tuple(scales) != DEFAULT_SCALES:
            raise ValueError(f"first version requires scales={DEFAULT_SCALES}")
        base_kernel = RESCENESupervisedStructuralModel(**small_model_config)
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
        self.scale_fusion = ScaleFusionTransformer(**SCALE_FUSION_CONFIG)

    def train(self, mode: bool = True) -> LargeMultiscaleStructuralModel:
        super().train(mode)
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
        if window_batch_size <= 0:
            raise ValueError("window_batch_size must be positive")
        num_nodes = int(x.shape[1])
        windows, coverage, _ = build_full_coverage_windows(lagged_scores, scale)
        logit_sum = x.new_zeros(num_nodes * num_nodes)
        kernel = self.kernels[str(scale)]
        windows_tensor = torch.as_tensor(
            windows,
            dtype=torch.long,
            device=x.device,
        )
        for start in range(0, len(windows), window_batch_size):
            window_indices = windows_tensor[start : start + window_batch_size]
            batch_windows = int(window_indices.shape[0])
            selected = x.index_select(
                dim=1,
                index=window_indices.reshape(-1),
            )
            local_x = selected.reshape(
                int(x.shape[0]),
                batch_windows,
                scale,
                int(x.shape[2]),
                int(x.shape[3]),
            ).permute(1, 0, 2, 3, 4)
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
        global_logits = (logit_sum / counts).reshape(
            num_nodes,
            num_nodes,
        )
        global_logits = 0.5 * (
            global_logits + global_logits.transpose(0, 1)
        )
        diagonal = torch.eye(num_nodes, dtype=torch.bool, device=x.device)
        global_logits = global_logits.masked_fill(diagonal, 0.0)
        if not bool(torch.isfinite(global_logits).all()):
            raise RuntimeError(f"K={scale} global logits are non-finite")
        return global_logits, coverage, windows

    def forward(
        self,
        x: torch.Tensor,
        window_batch_size: int,
    ) -> dict[str, Any]:
        if x.ndim != 4 or x.shape[-1] != 1:
            raise ValueError("x must have shape [R, N, T, 1]")
        if int(x.shape[1]) < max(self.scales):
            raise ValueError("graph is smaller than the largest structural scale")

        scale_logits: dict[int, torch.Tensor] = {}
        coverage: dict[int, torch.Tensor] = {}
        windows: dict[int, list[tuple[int, ...]]] = {}
        with torch.no_grad():
            lagged_scores = lagged_correlation(x)
            for scale in self.scales:
                (
                    scale_logits[scale],
                    coverage[scale],
                    windows[scale],
                ) = self._predict_scale(
                    x,
                    lagged_scores,
                    scale,
                    window_batch_size,
                )

        stacked_logits = torch.stack(
            [scale_logits[scale] for scale in self.scales],
            dim=0,
        )
        base_logits = stacked_logits.mean(dim=0)
        delta_logits, scale_token_shape = self.scale_fusion(stacked_logits)
        fused_logits = base_logits + delta_logits
        fused_logits = 0.5 * (
            fused_logits + fused_logits.transpose(0, 1)
        )
        diagonal = torch.eye(
            int(x.shape[1]),
            dtype=torch.bool,
            device=x.device,
        )
        fused_logits = fused_logits.masked_fill(diagonal, 0.0)
        soft_adjacency = torch.sigmoid(fused_logits).masked_fill(diagonal, 0.0)
        return {
            "lagged_correlation": lagged_scores,
            "scale_logits": scale_logits,
            "coverage": coverage,
            "windows": windows,
            "base_logits": base_logits,
            "delta_logits": delta_logits,
            "scale_token_shape": scale_token_shape,
            "fused_logits": fused_logits,
            "soft_adjacency": soft_adjacency,
        }


def coverage_statistics(coverage: torch.Tensor) -> dict[str, float]:
    num_nodes = int(coverage.shape[0])
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    values = coverage[upper[0], upper[1]].to(torch.float32)
    return {
        "min": float(values.min()),
        "mean": float(values.mean()),
        "max": float(values.max()),
    }
