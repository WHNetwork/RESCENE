"""Continuous large-stage initialization cache protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from data_loading.large_graph_continuous import LargeGraphContinuousDataset


DATASET_VERSION = "large_continuous_v1"
KERNEL_MODEL_VERSION = "small_structural_continuous_v1"
INPUT_REPRESENTATION = "delta_4d_zero_padded"
NORMALIZATION = "sample_channel_zscore"
KERNEL_SCALES = (10, 15, 20)
INITIALIZER_OBSERVATION_BUDGET = 1000
SELECTED_SUPPORT_ROLLOUTS = 100
NUM_STEPS_PER_ROLLOUT = 10
CACHE_TENSOR_FIELDS = (
    "z10",
    "z15",
    "z20",
    "lagged_correlation",
    "initial_logits",
)


def initialization_cache_path(
    cache_root: Path,
    dataset: LargeGraphContinuousDataset,
    sample_index: int,
) -> Path:
    metadata = dataset.sample_metadata(sample_index)
    relative = Path(str(metadata["relative_path"]))
    return Path(cache_root).resolve() / relative.with_suffix("") / (
        f"{metadata['dynamics']}.pt"
    )


def _checkpoint_display_path(kernel_checkpoint: Path) -> str:
    resolved = Path(kernel_checkpoint).resolve()
    project_root = Path(__file__).resolve().parents[1]
    try:
        return resolved.relative_to(project_root).as_posix()
    except ValueError:
        return str(resolved)


def initialization_cache_metadata(
    dataset: LargeGraphContinuousDataset,
    sample_index: int,
    kernel_checkpoint: Path,
) -> dict[str, Any]:
    if dataset.support_observation_budget != INITIALIZER_OBSERVATION_BUDGET:
        raise ValueError("initializer cache requires observation budget 1000")
    if dataset.selected_support_rollouts != SELECTED_SUPPORT_ROLLOUTS:
        raise ValueError("initializer cache requires 100 support rollouts")
    if dataset.num_steps_per_rollout != NUM_STEPS_PER_ROLLOUT:
        raise ValueError("initializer cache requires 10 transitions per rollout")
    sample = dataset.sample_metadata(sample_index)
    if sample["dataset_version"] != DATASET_VERSION:
        raise ValueError(f"dataset_version must be {DATASET_VERSION!r}")
    return {
        "relative_path": sample["relative_path"],
        "dynamics": sample["dynamics"],
        "num_nodes": sample["num_nodes"],
        "source_num_nodes": sample["source_num_nodes"],
        "dataset_version": DATASET_VERSION,
        "kernel_checkpoint": _checkpoint_display_path(kernel_checkpoint),
        "kernel_model_version": KERNEL_MODEL_VERSION,
        "input_representation": INPUT_REPRESENTATION,
        "normalization": NORMALIZATION,
        "initializer_observation_budget": INITIALIZER_OBSERVATION_BUDGET,
        "selected_support_rollouts": SELECTED_SUPPORT_ROLLOUTS,
        "num_steps_per_rollout": NUM_STEPS_PER_ROLLOUT,
        "kernel_scales": list(KERNEL_SCALES),
    }


def _validated_tensors(
    values: dict[str, Any],
    num_nodes: int,
    path: Path,
) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for field in CACHE_TENSOR_FIELDS:
        value = values.get(field)
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"cache field {field} is not a tensor: {path}")
        if value.shape != (num_nodes, num_nodes):
            raise ValueError(
                f"cache field {field} has shape {tuple(value.shape)}, "
                f"expected {(num_nodes, num_nodes)}: {path}"
            )
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"cache field {field} is non-finite: {path}")
        if not torch.allclose(
            value, value.transpose(0, 1), rtol=1.0e-5, atol=1.0e-6
        ):
            raise ValueError(f"cache field {field} is not symmetric: {path}")
        if bool((torch.diagonal(value) != 0).any()):
            raise ValueError(f"cache field {field} diagonal is not zero: {path}")
        tensors[field] = value.detach().cpu()
    expected = (tensors["z10"] + tensors["z15"] + tensors["z20"]) / 3.0
    if not torch.allclose(
        tensors["initial_logits"], expected, rtol=1.0e-5, atol=1.0e-6
    ):
        raise ValueError(f"initial_logits is not the scale-logit mean: {path}")
    return tensors


def load_initialization_cache(
    cache_root: Path,
    dataset: LargeGraphContinuousDataset,
    sample_index: int,
    kernel_checkpoint: Path,
) -> dict[str, torch.Tensor]:
    path = initialization_cache_path(cache_root, dataset, sample_index)
    if not path.is_file():
        raise FileNotFoundError(f"initializer cache is missing: {path}")
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(loaded, dict):
        raise TypeError(f"initializer cache must be a dictionary: {path}")
    expected_metadata = initialization_cache_metadata(
        dataset, sample_index, kernel_checkpoint
    )
    for field, expected in expected_metadata.items():
        if loaded.get(field) != expected:
            raise ValueError(
                f"initializer cache metadata mismatch for {field}: {path}"
            )
    return _validated_tensors(
        loaded, int(expected_metadata["num_nodes"]), path
    )


def save_initialization_cache(
    cache_root: Path,
    dataset: LargeGraphContinuousDataset,
    sample_index: int,
    kernel_checkpoint: Path,
    tensors: dict[str, torch.Tensor],
) -> Path:
    path = initialization_cache_path(cache_root, dataset, sample_index)
    metadata = initialization_cache_metadata(
        dataset, sample_index, kernel_checkpoint
    )
    validated = _validated_tensors(
        tensors, int(metadata["num_nodes"]), path
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            **metadata,
            **{field: value.clone() for field, value in validated.items()},
        },
        path,
    )
    return path
