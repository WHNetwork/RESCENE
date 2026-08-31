"""Precompute frozen V4 multiscale initialization for all large-data splits."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loading.initialization_cache import (  # noqa: E402
    KERNEL_MODEL_VERSION,
    initialization_cache_path,
    load_initialization_cache,
    save_initialization_cache,
)
from data_loading.large_dynamics import LargeDiscreteDynamicsDataset  # noqa: E402
from modeling.multiscale_initializer import (  # noqa: E402
    FrozenMultiscaleKernelInitializer,
    WINDOW_BATCH_SIZES,
)


DATA_ROOT = PROJECT_ROOT / "data_generation" / "data" / "large_discrete"
KERNEL_CHECKPOINT = (
    PROJECT_ROOT / "runs" / "v4_supervised_structural_obs1000_mean" / "best.pt"
)
CACHE_ROOT = (
    PROJECT_ROOT
    / "runs"
    / "large_alternating_refinement"
    / "initialization_cache"
)
DEVICE = "cuda:3"
INITIALIZER_OBSERVATION_BUDGET = 1000
PRECOMPUTE_TARGETS = (
    ("train", 500),
    ("validation", 500),
    ("test_n500", 500),
    ("test_n100", 100),
    ("test_n200", 200),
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


def main() -> None:
    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    checkpoint = torch.load(KERNEL_CHECKPOINT, map_location="cpu", weights_only=False)
    for field in ("model_version", "model_config", "model_state_dict"):
        if field not in checkpoint:
            raise KeyError(f"kernel checkpoint is missing required key: {field}")
    if checkpoint["model_version"] != KERNEL_MODEL_VERSION:
        raise ValueError(
            f"kernel checkpoint model_version must be {KERNEL_MODEL_VERSION!r}"
        )
    initializer = FrozenMultiscaleKernelInitializer(
        small_model_config=dict(checkpoint["model_config"]),
        pretrained_state_dict=checkpoint["model_state_dict"],
    ).to(device)
    initializer.eval()

    for split, source_num_nodes in PRECOMPUTE_TARGETS:
        dataset = LargeDiscreteDynamicsDataset(
            split=split,
            data_root=DATA_ROOT,
            support_observation_budget=INITIALIZER_OBSERVATION_BUDGET,
            query_observation_budget=INITIALIZER_OBSERVATION_BUDGET,
            source_num_nodes_filter=source_num_nodes,
        )
        progress = tqdm(
            range(len(dataset)),
            desc=f"Initialize {split} source-N{source_num_nodes}",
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
                    CACHE_ROOT,
                    dataset,
                    sample_index,
                    KERNEL_CHECKPOINT,
                )
                progress.set_postfix(
                    dynamics=metadata["dynamics"],
                    N=metadata["num_nodes"],
                    cache="reused",
                )
                continue

            support_x = dataset.load_support_x(sample_index).to(device)
            initialization = initializer(support_x, WINDOW_BATCH_SIZES)
            save_initialization_cache(
                CACHE_ROOT,
                dataset,
                sample_index,
                KERNEL_CHECKPOINT,
                _cache_tensors(initialization),
            )
            progress.set_postfix(
                dynamics=metadata["dynamics"],
                N=metadata["num_nodes"],
                cache="generated",
            )


if __name__ == "__main__":
    main()
