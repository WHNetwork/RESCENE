"""Multiscale structural refinement and dense-GIN dynamics prediction."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
from torch import nn

from data_generation.analyze_v2_structure_identifiability import (
    _lag_correlation_scores,
)
from modeling.v3_supervised_structural import (
    CausalTCNBlock,
    RESCENESupervisedStructuralModel,
)


DEFAULT_SCALES = (10, 15, 20)


def _require_trajectory_batch(x: torch.Tensor, input_dim: int) -> None:
    if x.ndim != 5:
        raise ValueError("x must have shape [batch, rollouts, nodes, time, channels]")
    if x.shape[3] < 2:
        raise ValueError("x must contain at least two time steps")
    if x.shape[-1] != input_dim:
        raise ValueError("x channel dimension does not match input_dim")


def _lagged_scores_for_batch(x: torch.Tensor) -> torch.Tensor:
    """Reuse the established NumPy lagged-correlation score definition."""
    score_batches = []
    for batch_index in range(x.shape[0]):
        rollouts = (
            x[batch_index, ..., 0]
            .detach()
            .permute(0, 2, 1)
            .cpu()
            .numpy()
        )
        scores, _ = _lag_correlation_scores(rollouts)
        score_batches.append(torch.from_numpy(scores.astype(np.float32, copy=False)))
    return torch.stack(score_batches).to(device=x.device, dtype=x.dtype)


def build_candidate_mask(
    lagged_scores: torch.Tensor,
    candidate_per_node: int = 30,
) -> torch.Tensor:
    """Build the symmetric union of per-node top-scoring directed candidates."""
    if lagged_scores.ndim != 3 or lagged_scores.shape[-2] != lagged_scores.shape[-1]:
        raise ValueError("lagged_scores must have shape [batch, nodes, nodes]")
    if candidate_per_node <= 0:
        raise ValueError("candidate_per_node must be positive")
    batch_size, num_nodes, _ = lagged_scores.shape
    diagonal = torch.eye(num_nodes, dtype=torch.bool, device=lagged_scores.device)
    if num_nodes - 1 <= candidate_per_node:
        return (~diagonal).unsqueeze(0).expand(batch_size, -1, -1).clone()
    ranked_scores = lagged_scores.masked_fill(diagonal, -torch.inf)
    selected = torch.topk(
        ranked_scores,
        k=candidate_per_node,
        dim=-1,
        largest=True,
        sorted=True,
    ).indices
    directed = torch.zeros_like(lagged_scores, dtype=torch.bool)
    directed.scatter_(dim=-1, index=selected, value=True)
    candidate_mask = directed | directed.transpose(-1, -2)
    return candidate_mask.masked_fill(diagonal, False)


def _local_groups_for_scale(
    scores: torch.Tensor,
    candidate_mask: torch.Tensor,
    scale: int,
) -> list[list[int]]:
    """Create anchor-centered chunk windows covering every candidate edge."""
    num_nodes = int(scores.shape[0])
    effective_scale = min(scale, num_nodes)
    if effective_scale <= 0:
        raise ValueError("local scale must be positive")
    groups: list[list[int]] = []
    capacity = effective_scale - 1
    for anchor in range(num_nodes):
        candidate_nodes = torch.nonzero(
            candidate_mask[anchor], as_tuple=False
        ).flatten()
        if candidate_nodes.numel() == 0:
            groups.append([anchor])
            continue
        order = torch.argsort(
            scores[anchor, candidate_nodes], descending=True, stable=True
        )
        ranked_candidates = candidate_nodes[order].tolist()
        if capacity == 0:
            groups.append([anchor])
            continue
        for start in range(0, len(ranked_candidates), capacity):
            window = ranked_candidates[start : start + capacity]
            if len(window) < capacity:
                present = set(window)
                for node in ranked_candidates:
                    if node not in present:
                        window.append(node)
                        present.add(node)
                    if len(window) == capacity:
                        break
            group = [anchor, *window]
            if len(group) != len(set(group)):
                raise RuntimeError("local node group contains a duplicate node")
            groups.append(group)
    covered = torch.zeros_like(candidate_mask)
    for group in groups:
        nodes = torch.tensor(group, dtype=torch.long, device=candidate_mask.device)
        covered[nodes[:, None], nodes[None, :]] = True
    if bool((candidate_mask & ~covered).any().item()):
        raise RuntimeError("local groups do not cover every candidate edge")
    return groups


class RESCENEMultiscaleStructuralRefiner(nn.Module):
    """Refine shared-v3 multiscale logits through an adjacency-logit residual."""

    def __init__(
        self,
        structural_model: RESCENESupervisedStructuralModel,
        scales: tuple[int, int, int] = DEFAULT_SCALES,
        candidate_per_node: int = 30,
        fusion_hidden: int = 16,
        local_group_batch_size: int = 64,
    ) -> None:
        super().__init__()
        if len(scales) != 3 or any(scale <= 0 for scale in scales):
            raise ValueError("scales must contain exactly three positive values")
        if candidate_per_node <= 0 or fusion_hidden <= 0:
            raise ValueError("candidate_per_node and fusion_hidden must be positive")
        if local_group_batch_size <= 0:
            raise ValueError("local_group_batch_size must be positive")
        if candidate_per_node < max(scales) - 1:
            raise ValueError(
                "candidate_per_node must be at least max(scales) - 1 so local groups "
                "have a fixed scale-specific size on large graphs"
            )
        self.structural_model = structural_model
        self.scales = tuple(int(scale) for scale in scales)
        self.candidate_per_node = candidate_per_node
        self.local_group_batch_size = local_group_batch_size
        self.correction_head = nn.Sequential(
            nn.Linear(3, fusion_hidden),
            nn.GELU(),
            nn.Linear(fusion_hidden, 1),
        )
        nn.init.zeros_(self.correction_head[-1].weight)
        nn.init.zeros_(self.correction_head[-1].bias)
        self.structural_model.eval()
        for parameter in self.structural_model.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> RESCENEMultiscaleStructuralRefiner:
        super().train(mode)
        self.structural_model.eval()
        return self

    def correction_parameters(self) -> Iterable[nn.Parameter]:
        return self.correction_head.parameters()

    def _predict_scale(
        self,
        x: torch.Tensor,
        lagged_scores: torch.Tensor,
        candidate_mask: torch.Tensor,
        scale: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, num_nodes, _, _ = x.shape
        logit_sum = x.new_zeros(batch_size, num_nodes, num_nodes)
        logit_count = x.new_zeros(batch_size, num_nodes, num_nodes)
        local_inputs: list[torch.Tensor] = []
        metadata: list[tuple[int, list[int]]] = []
        for batch_index in range(batch_size):
            groups = _local_groups_for_scale(
                lagged_scores[batch_index], candidate_mask[batch_index], scale
            )
            for group in groups:
                nodes = torch.tensor(group, dtype=torch.long, device=x.device)
                local_inputs.append(x[batch_index].index_select(1, nodes))
                metadata.append((batch_index, group))
        with torch.no_grad():
            for start in range(0, len(local_inputs), self.local_group_batch_size):
                stop = min(start + self.local_group_batch_size, len(local_inputs))
                local_batch = torch.stack(local_inputs[start:stop])
                local_logits = self.structural_model(local_batch)
                for offset, logits in enumerate(local_logits):
                    batch_index, group = metadata[start + offset]
                    nodes = torch.tensor(group, dtype=torch.long, device=x.device)
                    rows = nodes[:, None].expand(-1, nodes.numel()).reshape(-1)
                    columns = nodes[None, :].expand(nodes.numel(), -1).reshape(-1)
                    values = logits.reshape(-1)
                    valid = candidate_mask[batch_index, rows, columns]
                    rows = rows[valid]
                    columns = columns[valid]
                    values = values[valid]
                    logit_sum[batch_index].index_put_(
                        (rows, columns), values, accumulate=True
                    )
                    logit_count[batch_index].index_put_(
                        (rows, columns), torch.ones_like(values), accumulate=True
                    )
        scale_validity = logit_count > 0
        scale_logits = torch.where(
            scale_validity,
            logit_sum / logit_count.clamp_min(1.0),
            torch.zeros_like(logit_sum),
        )
        return scale_logits, scale_validity

    def forward(self, x: torch.Tensor) -> dict[str, Any]:
        _require_trajectory_batch(x, self.structural_model.input_dim)
        lagged_scores = _lagged_scores_for_batch(x)
        candidate_mask = build_candidate_mask(
            lagged_scores, candidate_per_node=self.candidate_per_node
        )
        scale_outputs = [
            self._predict_scale(x, lagged_scores, candidate_mask, scale)
            for scale in self.scales
        ]
        scale_logits = torch.stack([value[0] for value in scale_outputs], dim=-1)
        scale_validity = torch.stack([value[1] for value in scale_outputs], dim=-1)
        coverage = scale_validity.any(dim=-1)
        if bool((candidate_mask & ~coverage).any().item()):
            raise RuntimeError("candidate edge has no valid multiscale prediction")
        validity_float = scale_validity.to(scale_logits.dtype)
        valid_scale_count = validity_float.sum(dim=-1)
        initial_logits = (
            (scale_logits * validity_float).sum(dim=-1)
            / valid_scale_count.clamp_min(1.0)
        )
        initial_logits = 0.5 * (
            initial_logits + initial_logits.transpose(-1, -2)
        )
        fusion_evidence = scale_logits * validity_float
        fusion_evidence = fusion_evidence * (
            float(len(self.scales)) / valid_scale_count.clamp_min(1.0)
        ).unsqueeze(-1)
        delta_logits = self.correction_head(fusion_evidence).squeeze(-1)
        delta_logits = 0.5 * (delta_logits + delta_logits.transpose(-1, -2))
        candidate_float = candidate_mask.to(x.dtype)
        delta_logits = delta_logits * candidate_float
        refined_logits = initial_logits + delta_logits
        diagonal = torch.eye(x.shape[2], dtype=torch.bool, device=x.device)
        initial_logits = initial_logits.masked_fill(diagonal, 0.0)
        refined_logits = refined_logits.masked_fill(diagonal, 0.0)
        delta_logits = delta_logits.masked_fill(diagonal, 0.0)
        initial_adjacency = torch.sigmoid(initial_logits) * candidate_float
        refined_adjacency = torch.sigmoid(refined_logits) * candidate_float
        return {
            "lagged_scores": lagged_scores,
            "candidate_mask": candidate_mask,
            "scale_logits": scale_logits,
            "scale_validity": scale_validity,
            "initial_logits": initial_logits,
            "delta_logits": delta_logits,
            "refined_logits": refined_logits,
            "initial_adjacency": initial_adjacency,
            "refined_adjacency": refined_adjacency,
        }


class _DenseGINLayer(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.update = nn.Sequential(
            nn.Linear(3 * d_model + 1, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, hidden: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        message_sum = torch.einsum("bij,brjtd->britd", adjacency, hidden)
        degree = adjacency.sum(dim=-1)[:, None, :, None, None]
        message_mean = message_sum / degree.clamp_min(1.0)
        degree_feature = degree.expand(
            hidden.shape[0], hidden.shape[1], hidden.shape[2], hidden.shape[3], 1
        )
        return self.update(
            torch.cat((hidden, message_sum, message_mean, degree_feature), dim=-1)
        )


class RESCENEDenseGINDynamicsPredictor(nn.Module):
    """Predict binary next states using exactly two residual dense-GIN layers."""

    def __init__(
        self,
        input_dim: int = 1,
        d_model: int = 64,
        tcn_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or d_model <= 0 or tcn_layers <= 0:
            raise ValueError("input_dim, d_model, and tcn_layers must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.input_dim = input_dim
        self.d_model = d_model
        self.input_projection = nn.Conv1d(input_dim, d_model, kernel_size=1)
        self.tcn = nn.ModuleList(
            CausalTCNBlock(d_model, dilation=2**index, dropout=dropout)
            for index in range(tcn_layers)
        )
        self.gin1 = _DenseGINLayer(d_model, dropout)
        self.gin2 = _DenseGINLayer(d_model, dropout)
        self.output_head = nn.Linear(d_model, 1)

    @staticmethod
    def _validate_adjacency(adjacency: torch.Tensor, batch: int, nodes: int) -> None:
        if adjacency.shape != (batch, nodes, nodes):
            raise ValueError("adjacency must have shape [batch, nodes, nodes]")
        if not bool(torch.isfinite(adjacency).all().item()):
            raise ValueError("adjacency must be finite")
        if not torch.equal(adjacency, adjacency.transpose(-1, -2)):
            raise ValueError("adjacency must be symmetric")
        if bool((torch.diagonal(adjacency, dim1=-2, dim2=-1) != 0).any().item()):
            raise ValueError("adjacency diagonal must be zero")
        if bool(((adjacency < 0) | (adjacency > 1)).any().item()):
            raise ValueError("adjacency values must lie in [0, 1]")

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        _require_trajectory_batch(x, self.input_dim)
        batch_size, rollouts, num_nodes, time_steps, _ = x.shape
        self._validate_adjacency(adjacency, batch_size, num_nodes)
        temporal = x.reshape(
            batch_size * rollouts * num_nodes, time_steps, self.input_dim
        ).transpose(1, 2)
        temporal = self.input_projection(temporal)
        for block in self.tcn:
            temporal = block(temporal)
        hidden = temporal.transpose(1, 2).reshape(
            batch_size, rollouts, num_nodes, time_steps, self.d_model
        )
        hidden = hidden[:, :, :, :-1, :]
        hidden1 = hidden + self.gin1(hidden, adjacency)
        hidden2 = hidden1 + self.gin2(hidden1, adjacency)
        return self.output_head(hidden2).squeeze(-1)
