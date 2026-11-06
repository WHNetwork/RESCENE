"""Precompute continuous large-graph multiscale initialization caches."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loading.initialization_cache_continuous import (  # noqa: E402
    KERNEL_MODEL_VERSION,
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
CACHE_OUTPUT_ROOT = PROJECT_ROOT / "runs" / "large_continuous"
DEVICE = "cuda"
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
    parser = argparse.ArgumentParser(
        description="Generate initialization caches in a new timestamped directory."
    )
    parser.add_argument(
        "--kernel-checkpoint",
        type=Path,
        required=True,
        help="Path to best.pt from the small-graph training run to use.",
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=CACHE_OUTPUT_ROOT,
        help="Parent directory; each run creates initialization_cache_<timestamp> inside it.",
    )
    parser.add_argument("--device", default=DEVICE)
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

    started_at = datetime.now().astimezone()
    started = perf_counter()
    kernel_checkpoint = args.kernel_checkpoint.resolve()
    data_root = args.data_root.resolve()
    checkpoint = torch.load(
        kernel_checkpoint, map_location="cpu", weights_only=False
    )
    _validate_kernel_checkpoint(checkpoint)
    initializer = FrozenContinuousMultiscaleKernelInitializer(
        small_model_config=dict(checkpoint["model_config"]),
        pretrained_state_dict=checkpoint["model_state_dict"],
    ).to(device)
    initializer.eval()

    run_stamp = started_at.strftime("%Y%m%d-%H%M%S-%f")
    cache_root = args.output_root.resolve() / f"initialization_cache_{run_stamp}"
    cache_root.mkdir(parents=True, exist_ok=False)
    targets = [
        (split, source_num_nodes)
        for split, source_num_nodes in PRECOMPUTE_TARGETS
        if split in args.targets
    ]
    configuration = {
        "created_at": started_at.isoformat(),
        "kernel_checkpoint": str(kernel_checkpoint),
        "kernel_model_version": checkpoint["model_version"],
        "data_root": str(data_root),
        "cache_root": str(cache_root),
        "device": str(device),
        "initializer_observation_budget": INITIALIZER_OBSERVATION_BUDGET,
        "initializer_trajectory_pool": "support",
        "kernel_scales": list(initializer.scales),
        "window_batch_sizes": WINDOW_BATCH_SIZES,
        "targets": [
            {"split": split, "source_num_nodes": source_num_nodes}
            for split, source_num_nodes in targets
        ],
    }
    (cache_root / "config.json").write_text(
        json.dumps(configuration, indent=2), encoding="utf-8"
    )
    print(f"[INIT] Kernel checkpoint: {kernel_checkpoint}", flush=True)
    print(f"[INIT] Cache output: {cache_root}", flush=True)

    target_summaries = []
    for split, source_num_nodes in targets:
        target_started = perf_counter()
        dataset = LargeGraphContinuousDataset(
            split=split,
            data_root=data_root,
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
            support_x = dataset.load_support_x(sample_index).to(device)
            initialization = initializer(support_x, WINDOW_BATCH_SIZES)
            save_initialization_cache(
                cache_root,
                dataset,
                sample_index,
                kernel_checkpoint,
                _cache_tensors(initialization),
            )
            progress.set_postfix(
                dynamics=metadata["dynamics"],
                N=metadata["num_nodes"],
                cache="generated",
            )
        target_summaries.append({
            "split": split,
            "source_num_nodes": source_num_nodes,
            "generated_samples": len(dataset),
            "elapsed_seconds": perf_counter() - target_started,
        })

    summary = {
        "completed_at": datetime.now().astimezone().isoformat(),
        "generated_samples": sum(row["generated_samples"] for row in target_summaries),
        "elapsed_seconds": perf_counter() - started,
        "targets": target_summaries,
    }
    (cache_root / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[INIT] Generated {summary['generated_samples']} caches in {cache_root}")


if __name__ == "__main__":
    main()
