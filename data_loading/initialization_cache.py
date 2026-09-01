"""Read and write the single large-initialization cache protocol."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from data_loading.large_dynamics import LargeDiscreteDynamicsDataset


KERNEL_MODEL_VERSION = "small_structural_node_time_mean_obs1000"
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


@lru_cache(maxsize=None)
def _resolved_file_sha256(resolved_path: str) -> str:
    digest = hashlib.sha256()
    with Path(resolved_path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    """Return a cached SHA256 identity for one resolved checkpoint file."""
    return _resolved_file_sha256(str(Path(path).resolve()))


def initialization_cache_path(
    cache_root: Path,
    dataset: LargeDiscreteDynamicsDataset,
    sample_index: int,
) -> Path:
    """Return the unique cache path for one graph/dynamics sample."""
    metadata = dataset.sample_metadata(sample_index)
    relative = Path(str(metadata["relative_path"]))
    return Path(cache_root).resolve() / relative.with_suffix("") / (
        f"{metadata['dynamics']}.pt"
    )


def initialization_cache_metadata(
    dataset: LargeDiscreteDynamicsDataset,
    sample_index: int,
    kernel_checkpoint: Path,
) -> dict[str, Any]:
    """Build the exact metadata required by the current cache protocol."""
    if dataset.support_observation_budget != INITIALIZER_OBSERVATION_BUDGET:
        raise ValueError(
            "initializer cache requires an observation budget of 1000"
        )
    if dataset.selected_support_rollouts != SELECTED_SUPPORT_ROLLOUTS:
        raise ValueError("initializer cache requires exactly 100 support rollouts")
    if dataset.num_steps_per_rollout != NUM_STEPS_PER_ROLLOUT:
        raise ValueError("initializer cache requires 10 transitions per rollout")
    sample = dataset.sample_metadata(sample_index)
    resolved_checkpoint = Path(kernel_checkpoint).resolve()
    project_root = Path(__file__).resolve().parents[1]
    try:
        checkpoint_display_path = resolved_checkpoint.relative_to(
            project_root
        ).as_posix()
    except ValueError:
        checkpoint_display_path = resolved_checkpoint.name
    return {
        "relative_path": sample["relative_path"],
        "dataset_version": sample["dataset_version"],
        "dataset_seed": sample["dataset_seed"],
        "split": sample["split"],
        "dynamics": sample["dynamics"],
        "graph_family": sample["graph_family"],
        "source_num_nodes": sample["source_num_nodes"],
        "num_nodes": sample["num_nodes"],
        "target_mean_degree": sample["target_mean_degree"],
        "graph_seed": sample["graph_seed"],
        "permutation_seed": sample["permutation_seed"],
        "pair_id": sample["pair_id"],
        "replicate_id": sample["replicate_id"],
        "dynamics_parameter_seed": sample["dynamics_parameter_seed"],
        "dynamics_trajectory_seed": sample["dynamics_trajectory_seed"],
        "initializer_trajectory_pool": "support",
        "initializer_observation_budget": INITIALIZER_OBSERVATION_BUDGET,
        "selected_support_rollouts": SELECTED_SUPPORT_ROLLOUTS,
        "num_steps_per_rollout": NUM_STEPS_PER_ROLLOUT,
        "kernel_model_version": KERNEL_MODEL_VERSION,
        "kernel_scales": list(KERNEL_SCALES),
        "kernel_checkpoint_sha256": file_sha256(resolved_checkpoint),
        "kernel_checkpoint_relative_path": checkpoint_display_path,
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
            raise TypeError(f"initializer cache field {field} is not a tensor: {path}")
        if value.shape != (num_nodes, num_nodes):
            raise ValueError(
                f"initializer cache field {field} has shape {tuple(value.shape)}, "
                f"expected {(num_nodes, num_nodes)}: {path}"
            )
        if not bool(torch.isfinite(value).all()):
            raise ValueError(
                f"initializer cache field {field} contains non-finite values: {path}"
            )
        if not torch.allclose(
            value,
            value.transpose(0, 1),
            rtol=1.0e-5,
            atol=1.0e-6,
        ):
            raise ValueError(
                f"initializer cache field {field} is not symmetric: {path}"
            )
        if bool((torch.diagonal(value) != 0).any()):
            raise ValueError(
                f"initializer cache field {field} diagonal is not zero: {path}"
            )
        tensors[field] = value.detach().cpu()
    expected_initial_logits = (
        tensors["z10"] + tensors["z15"] + tensors["z20"]
    ) / 3.0
    if not torch.allclose(
        tensors["initial_logits"],
        expected_initial_logits,
        rtol=1.0e-5,
        atol=1.0e-6,
    ):
        raise ValueError(
            f"initial_logits is not the mean of z10/z15/z20: {path}"
        )
    return tensors


def load_initialization_cache(
    cache_root: Path,
    dataset: LargeDiscreteDynamicsDataset,
    sample_index: int,
    kernel_checkpoint: Path,
) -> dict[str, torch.Tensor]:
    """Load and fully validate one existing cache entry."""
    path = initialization_cache_path(cache_root, dataset, sample_index)
    if not path.is_file():
        raise FileNotFoundError(f"initializer cache is missing: {path}")
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(loaded, dict):
        raise TypeError(f"initializer cache must contain a dictionary: {path}")
    expected_metadata = initialization_cache_metadata(
        dataset,
        sample_index,
        kernel_checkpoint,
    )
    for field, expected in expected_metadata.items():
        if field not in loaded or loaded[field] != expected:
            raise ValueError(
                f"initializer cache metadata mismatch for {field}: {path}"
            )
    return _validated_tensors(
        loaded,
        int(expected_metadata["num_nodes"]),
        path,
    )


def save_initialization_cache(
    cache_root: Path,
    dataset: LargeDiscreteDynamicsDataset,
    sample_index: int,
    kernel_checkpoint: Path,
    tensors: dict[str, torch.Tensor],
) -> Path:
    """Save one entry using only the current cache protocol."""
    path = initialization_cache_path(cache_root, dataset, sample_index)
    metadata = initialization_cache_metadata(
        dataset,
        sample_index,
        kernel_checkpoint,
    )
    validated = _validated_tensors(
        tensors,
        int(metadata["num_nodes"]),
        path,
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
