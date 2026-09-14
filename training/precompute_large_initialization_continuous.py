"""Precompute continuous large-graph multiscale initialization caches."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loading.initialization_cache_continuous import (  # noqa: E402
    KERNEL_MODEL_VERSION,
    initialization_cache_path,
    load_initialization_cache,
    save_initialization_cache,
)
from data_loading.large_graph_continuous import (  # noqa: E402
    LargeGraphContinuousDataset,
)
from modeling.multiscale_initializer_continuous import (  # noqa: E402
    FrozenContinuousMultiscaleKernelInitializer,
    WINDOW_BATCH_SIZES,
)


DATA_ROOT = PROJECT_ROOT / "data_generation" / "data" / "large_continuous"
KERNEL_CHECKPOINT = (
    PROJECT_ROOT
    / "runs"
    / "small_structural_continuous_obs1000"
    / "best.pt"
)
CACHE_ROOT = PROJECT_ROOT / "runs" / "large_continuous" / "initialization_cache"
INITIALIZER_OBSERVATION_BUDGET = 1000
PRECOMPUTE_TARGETS = (
    ("train", 500),
    ("validation", 500),
    ("test_n100", 100),
    ("test_n200", 200),
    ("test_n500", 500),
    ("test_n1000", 1000),
)


def _cache_tensors(initialization: dict) -> dict[str, torch.Tensor]:
    scale_logits = initialization["scale_logits"]
    return {
        "z10": scale_logits[10],
        "z15": scale_logits[15],
        "z20": scale_logits[20],
        "lagged_correlation": initialization["lagged_correlation"],
        "initial_logits": initialization["initial_logits"],
    }


def _validate_kernel_checkpoint(checkpoint: dict) -> None:
    for field in (
        "model_version",
        "model_config",
        "model_state_dict",
        "training_configuration",
    ):
        if field not in checkpoint:
            raise KeyError(f"kernel checkpoint is missing required key: {field}")
    if checkpoint["model_version"] != KERNEL_MODEL_VERSION:
        raise ValueError(
            f"kernel model_version must be {KERNEL_MODEL_VERSION!r}"
        )
    training_configuration = checkpoint["training_configuration"]
    if training_configuration.get("input_representation") != (
        "delta_4d_zero_padded"
    ):
        raise ValueError("kernel input representation is incompatible")
    if training_configuration.get("normalization") != (
        "sample_channel_zscore"
    ):
        raise ValueError("kernel normalization is incompatible")
    if checkpoint["model_config"].get("input_dim") != 4:
        raise ValueError("kernel model_config.input_dim must be 4")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=[target for target, _ in PRECOMPUTE_TARGETS],
        default=[target for target, _ in PRECOMPUTE_TARGETS],
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    checkpoint = torch.load(
        KERNEL_CHECKPOINT, map_location="cpu", weights_only=False
    )
    _validate_kernel_checkpoint(checkpoint)
    initializer = FrozenContinuousMultiscaleKernelInitializer(
        small_model_config=dict(checkpoint["model_config"]),
        pretrained_state_dict=checkpoint["model_state_dict"],
    ).to(device)
    initializer.eval()

    for split, source_num_nodes in PRECOMPUTE_TARGETS:
        if split not in args.targets:
            continue
        dataset = LargeGraphContinuousDataset(
            split=split,
            data_root=DATA_ROOT,
            support_observation_budget=INITIALIZER_OBSERVATION_BUDGET,
            query_observation_budget=INITIALIZER_OBSERVATION_BUDGET,
            source_num_nodes_filter=source_num_nodes,
        )
        progress = tqdm(
            range(len(dataset)),
            desc=f"Initialize continuous {split} source-N{source_num_nodes}",
            ncols=120,
            dynamic_ncols=False,
            ascii=True,
            leave=True,
        )
        for sample_index in progress:
            metadata = dataset.sample_metadata(sample_index)
            path = initialization_cache_path(CACHE_ROOT, dataset, sample_index)
            if path.is_file():
                load_initialization_cache(
                    CACHE_ROOT, dataset, sample_index, KERNEL_CHECKPOINT
                )
                cache_status = "reused"
            else:
                support_x = dataset.load_support_x(sample_index).to(device)
                initialization = initializer(support_x, WINDOW_BATCH_SIZES)
                save_initialization_cache(
                    CACHE_ROOT,
                    dataset,
                    sample_index,
                    KERNEL_CHECKPOINT,
                    _cache_tensors(initialization),
                )
                cache_status = "generated"
            progress.set_postfix(
                dynamics=metadata["dynamics"],
                N=metadata["num_nodes"],
                cache=cache_status,
            )


if __name__ == "__main__":
    main()
