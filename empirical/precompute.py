"""Precompute frozen empirical initialization, reusing both cache protocols."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loading import initialization_cache as discrete_cache
from data_loading import initialization_cache_continuous as continuous_cache
from data_loading.initialization_cache import file_sha256
from data_loading.large_dynamics import LargeDiscreteDynamicsDataset
from data_loading.large_graph_continuous import LargeGraphContinuousDataset
from empirical.graph_io import NETWORKS, SKIPPED_INFERENCE_NETWORKS, attach_network_metadata
from modeling.multiscale_initializer import FrozenMultiscaleKernelInitializer
from modeling.multiscale_initializer_continuous import FrozenContinuousMultiscaleKernelInitializer
from training.precompute_large_initialization_continuous import _validate_kernel_checkpoint

DEFAULT_KERNEL_CHECKPOINTS = {
    "discrete": PROJECT_ROOT / "runs" / "small_structural_obs1000" / "best.pt",
    "continuous": PROJECT_ROOT / "runs" / "small_structural_continuous_obs1000" / "best.pt",
}


def _cache_module(dataset: Any) -> Any:
    return continuous_cache if isinstance(dataset, LargeGraphContinuousDataset) else discrete_cache


def _empirical_cache_metadata(dataset: Any, sample_index: int, kernel_checkpoint: Path) -> dict:
    sample = dataset.sample_metadata(sample_index)
    # Existing discrete hashing utility; identities only, never inference inputs.
    # Continuous native cache metadata alone cannot detect a replaced kernel/NPZ.
    return {
        "empirical_network_name": sample["network_name"],
        "empirical_sample_sha256": file_sha256(dataset.data_root / str(sample["relative_path"])),
        "empirical_kernel_sha256": file_sha256(kernel_checkpoint),
        "empirical_dataset_seed": sample["dataset_seed"],
        "empirical_trajectory_seed": sample["dynamics_trajectory_seed"],
    }


def load_empirical_initialization_cache(cache_root: Path, dataset: Any,
                                      sample_index: int, kernel_checkpoint: Path) -> dict:
    module = _cache_module(dataset)
    path = module.initialization_cache_path(cache_root, dataset, sample_index)
    values = module.load_initialization_cache(cache_root, dataset, sample_index, kernel_checkpoint)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    for field, expected in _empirical_cache_metadata(dataset, sample_index, kernel_checkpoint).items():
        if loaded.get(field) != expected:
            raise ValueError(f"empirical initializer cache metadata mismatch for {field}: {path}")
    return values


def save_empirical_initialization_cache(cache_root: Path, dataset: Any,
                                      sample_index: int, kernel_checkpoint: Path, tensors: dict) -> Path:
    module = _cache_module(dataset)
    path = module.initialization_cache_path(cache_root, dataset, sample_index)
    if path.exists():
        raise FileExistsError(f"initializer cache already exists: {path}")
    metadata = _empirical_cache_metadata(dataset, sample_index, kernel_checkpoint)
    path = module.save_initialization_cache(cache_root, dataset, sample_index, kernel_checkpoint, tensors)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload.update(metadata)
    torch.save(payload, path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("discrete", "continuous"), required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--cache-root", "--output-dir", type=Path)
    parser.add_argument("--kernel-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--network", choices=NETWORKS)
    args = parser.parse_args()
    data_root = args.data_root or PROJECT_ROOT / "empirical" / "data" / args.mode
    cache_root = args.cache_root or PROJECT_ROOT / "empirical" / "cache" / args.mode
    kernel_checkpoint = args.kernel_checkpoint or DEFAULT_KERNEL_CHECKPOINTS[args.mode]
    kernel_checkpoint = kernel_checkpoint.expanduser()
    if not kernel_checkpoint.is_absolute():
        kernel_checkpoint = PROJECT_ROOT / kernel_checkpoint
    kernel_checkpoint = kernel_checkpoint.resolve()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    checkpoint = torch.load(kernel_checkpoint, map_location="cpu", weights_only=False)
    if args.mode == "continuous":
        _validate_kernel_checkpoint(checkpoint)
        dataset_class = LargeGraphContinuousDataset
        initializer_class = FrozenContinuousMultiscaleKernelInitializer
        from modeling.multiscale_initializer_continuous import WINDOW_BATCH_SIZES
    else:
        for field in ("model_version", "model_config", "model_state_dict"):
            if field not in checkpoint:
                raise KeyError(f"kernel checkpoint is missing required key: {field}")
        if checkpoint["model_version"] != discrete_cache.KERNEL_MODEL_VERSION:
            raise ValueError(f"discrete kernel model_version must be {discrete_cache.KERNEL_MODEL_VERSION!r}")
        dataset_class = LargeDiscreteDynamicsDataset
        initializer_class = FrozenMultiscaleKernelInitializer
        from modeling.multiscale_initializer import WINDOW_BATCH_SIZES
    dataset = dataset_class("test_empirical", data_root, 1000, 1000)
    attach_network_metadata(dataset, args.network, SKIPPED_INFERENCE_NETWORKS)
    initializer = initializer_class(
        small_model_config=dict(checkpoint["model_config"]),
        pretrained_state_dict=checkpoint["model_state_dict"],
    ).to(device)
    initializer.requires_grad_(False)
    initializer.eval()
    progress = tqdm(range(len(dataset)), desc=f"Initialize empirical {args.mode}", ncols=120, ascii=True)
    with torch.no_grad():
        for sample_index in progress:
            metadata = dataset.sample_metadata(sample_index)
            module = _cache_module(dataset)
            path = module.initialization_cache_path(cache_root, dataset, sample_index)
            if path.exists():
                load_empirical_initialization_cache(cache_root, dataset, sample_index, kernel_checkpoint)
                status = "reused"
            else:
                initialization = initializer(dataset.load_support_x(sample_index).to(device), WINDOW_BATCH_SIZES)
                scales = initialization["scale_logits"]
                tensors = {
                    "z10": scales[10], "z15": scales[15], "z20": scales[20],
                    "lagged_correlation": initialization["lagged_correlation"],
                    "initial_logits": (scales[10] + scales[15] + scales[20]) / 3.0,
                }
                save_empirical_initialization_cache(cache_root, dataset, sample_index, kernel_checkpoint, tensors)
                status = "generated"
            progress.set_postfix(network=metadata["network_name"], dynamics=metadata["dynamics"], cache=status)


if __name__ == "__main__":
    main()
