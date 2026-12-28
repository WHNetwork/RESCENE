"""Precompute the frozen small structural predictor for all large-data splits."""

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

from data_loading.initialization_cache import (  # noqa: E402
    KERNEL_MODEL_VERSION,
    load_initialization_cache,
    save_initialization_cache,
)
from data_loading.large_dynamics import LargeDiscreteDynamicsDataset  # noqa: E402
from modeling.multiscale_initializer import (  # noqa: E402
    FrozenMultiscaleKernelInitializer,
    WINDOW_BATCH_SIZES,
)


DATA_ROOT = PROJECT_ROOT / "data_generation" / "data" / "large_discrete"
CACHE_OUTPUT_ROOT = PROJECT_ROOT / "runs" / "large_alternating_refinement"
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
        help="Parent directory; each run creates initialization_cache_<timestamp> inside it unless --cache-dir is set.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Existing or target initialization_cache directory to supplement in-place (skips already cached samples).",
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

    if args.cache_dir is not None:
        cache_root = args.cache_dir.expanduser().resolve()
        cache_root.mkdir(parents=True, exist_ok=True)
    else:
        run_stamp = started_at.strftime("%Y%m%d-%H%M%S-%f")
        cache_root = args.output_root.resolve() / f"initialization_cache_{run_stamp}"
        cache_root.mkdir(parents=True, exist_ok=False)

    target_map = dict(PRECOMPUTE_TARGETS)
    targets = [
        (split, target_map[split])
        for split in dict.fromkeys(args.targets)
    ]

    config_path = cache_root / "config.json"
    existing_targets: list[dict[str, object]] = []
    created_at_str = started_at.isoformat()
    if config_path.is_file():
        prev_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        created_at_str = str(prev_cfg.get("created_at", created_at_str))
        existing_targets = list(prev_cfg.get("targets", []))

    seen_splits = {str(item.get("split")) for item in existing_targets}
    merged_targets = list(existing_targets)
    for split, source_num_nodes in targets:
        if split not in seen_splits:
            merged_targets.append({"split": split, "source_num_nodes": source_num_nodes})
            seen_splits.add(split)

    configuration = {
        "created_at": created_at_str,
        "updated_at": started_at.isoformat(),
        "kernel_checkpoint": str(kernel_checkpoint),
        "kernel_model_version": checkpoint["model_version"],
        "data_root": str(data_root),
        "cache_root": str(cache_root),
        "device": str(device),
        "initializer_observation_budget": INITIALIZER_OBSERVATION_BUDGET,
        "initializer_trajectory_pool": "support",
        "kernel_scales": list(initializer.scales),
        "window_batch_sizes": WINDOW_BATCH_SIZES,
        "targets": merged_targets,
    }
    config_path.write_text(
        json.dumps(configuration, indent=2), encoding="utf-8"
    )
    print(f"[INIT] Kernel checkpoint: {kernel_checkpoint}", flush=True)
    print(f"[INIT] Cache output: {cache_root}", flush=True)

    target_summaries = []
    for split, source_num_nodes in targets:
        target_started = perf_counter()
        dataset = LargeDiscreteDynamicsDataset(
            split=split,
            data_root=data_root,
            support_observation_budget=INITIALIZER_OBSERVATION_BUDGET,
            query_observation_budget=INITIALIZER_OBSERVATION_BUDGET,
            source_num_nodes_filter=source_num_nodes,
        )
        generated_count = 0
        skipped_count = 0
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
            try:
                load_initialization_cache(
                    cache_root,
                    dataset,
                    sample_index,
                    kernel_checkpoint,
                )
                skipped_count += 1
                progress.set_postfix(
                    dynamics=metadata["dynamics"],
                    N=metadata["num_nodes"],
                    cache="cached",
                )
                continue
            except FileNotFoundError:
                pass

            support_x = dataset.load_support_x(sample_index).to(device)
            initialization = initializer(support_x, WINDOW_BATCH_SIZES)
            save_initialization_cache(
                cache_root,
                dataset,
                sample_index,
                kernel_checkpoint,
                _cache_tensors(initialization),
            )
            generated_count += 1
            progress.set_postfix(
                dynamics=metadata["dynamics"],
                N=metadata["num_nodes"],
                cache="generated",
            )
        if device.type == "cuda":
            torch.cuda.empty_cache()
        target_summaries.append({
            "split": split,
            "source_num_nodes": source_num_nodes,
            "total_samples": len(dataset),
            "generated_samples": generated_count,
            "skipped_cached_samples": skipped_count,
            "elapsed_seconds": perf_counter() - target_started,
        })

    summary_path = cache_root / "summary.json"
    previous_target_rows: list[dict[str, object]] = []
    if summary_path.is_file():
        prev_sum = json.loads(summary_path.read_text(encoding="utf-8"))
        updated_split_names = {row["split"] for row in target_summaries}
        previous_target_rows = [
            row for row in prev_sum.get("targets", [])
            if row.get("split") not in updated_split_names
        ]

    all_target_rows = [*previous_target_rows, *target_summaries]
    newly_generated = sum(row["generated_samples"] for row in target_summaries)
    summary = {
        "completed_at": datetime.now().astimezone().isoformat(),
        "newly_generated_samples": newly_generated,
        "generated_samples": sum(
            int(row.get("total_samples", row.get("generated_samples", 0)))
            for row in all_target_rows
        ),
        "elapsed_seconds": perf_counter() - started,
        "targets": all_target_rows,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[INIT] Newly generated {newly_generated} caches "
        f"(total ready across tracked targets: {summary['generated_samples']}) in {cache_root}",
        flush=True,
    )


if __name__ == "__main__":
    main()
