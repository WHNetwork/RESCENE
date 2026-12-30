"""Precompute and evaluate Stage 1 multiscale initialization caches on large_binary."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.binary_dynamics import BINARY_DYNAMICS  # noqa: E402
from data_loading.binary import (  # noqa: E402
    LargeBinaryDynamicsDataset,
    _deterministic_sample_seed,
)
from evaluation.evaluate_small_structural import (  # noqa: E402
    aggregate_sample_metrics,
    batch_threshold_metrics,
    compute_ranking_metrics,
    resolve_amp_dtype,
    resolve_eval_sampling,
    write_csv,
    write_json,
)
from modeling.multiscale_initializer import (  # noqa: E402
    DEFAULT_SCALES,
    FrozenMultiscaleKernelInitializer,
    WINDOW_BATCH_SIZES,
)


DATA_ROOT = PROJECT_ROOT / "data_generation" / "data" / "large_binary"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "runs" / "stage1_binary_fixed" / "best.pt"
EXPECTED_MODEL_VERSION = "stage1_binary_structural_v1"

# Ordered fast-to-slow so smaller splits finish and report first while still covering all 6 splits.
ALL_SPLITS: tuple[str, ...] = (
    "test_n100",
    "test_n200",
    "validation",
    "train",
    "test_n500",
    "test_n1000",
)

CACHE_TENSOR_FIELDS: tuple[str, ...] = (
    "z10",
    "z15",
    "z20",
    "lagged_correlation",
    "initial_logits",
)

# CUDA SDPA kernels map the batch dimension onto gridDim.y/z (max 65,535).
CUDA_SDPA_MAX_BATCH = 65_535
DEFAULT_WINDOW_BATCH_SIZES: dict[int, int] = dict(WINDOW_BATCH_SIZES)


def _cache_path(cache_root: Path, metadata: dict[str, Any]) -> Path:
    return cache_root / str(metadata["graph_dir"]) / f"{metadata['dynamics']}.pt"


def _try_load_cached_initial_logits(
    path: Path,
    *,
    num_nodes: int,
    dynamics: str,
    expected_protocol: dict[str, Any],
) -> torch.Tensor | None:
    """Return cached initial_logits if present and matching protocol; else None."""
    if not path.is_file():
        return None
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return None
    if not isinstance(loaded, dict):
        return None
    if loaded.get("dynamics") != dynamics or int(loaded.get("num_nodes", -1)) != num_nodes:
        return None
    for key, expected in expected_protocol.items():
        if loaded.get(key) != expected:
            return None
    for field in CACHE_TENSOR_FIELDS:
        tensor = loaded.get(field)
        if not isinstance(tensor, torch.Tensor) or tensor.shape != (num_nodes, num_nodes):
            return None
    return loaded["initial_logits"].to(dtype=torch.float32)


def _atomic_save_cache(path: Path, payload: dict[str, Any]) -> None:
    """Write via a temporary file + rename so interruption never leaves a corrupt cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _score_stitched_sample(
    adjacency: torch.Tensor,
    initial_logits: torch.Tensor,
    metadata: dict[str, Any],
    threshold_arr: np.ndarray,
    threshold_val: float,
) -> dict[str, Any]:
    num_nodes = int(adjacency.shape[0])
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    labels_np = adjacency[upper[0], upper[1]].numpy()
    scores_np = torch.sigmoid(initial_logits[upper[0], upper[1]]).numpy()

    ap, pr_auc, roc_auc = compute_ranking_metrics(labels_np, scores_np)
    f1_b, jaccard_b, precision_b, recall_b, pred_density_b = batch_threshold_metrics(
        labels_np[None, :],
        scores_np[None, :],
        threshold_arr,
    )
    return {
        "sample_index": int(metadata["sample_index"]),
        "graph_id": str(metadata["graph_id"]),
        "graph_dir": str(metadata["graph_dir"]),
        "dynamics": str(metadata["dynamics"]),
        "graph_family": str(metadata["graph_family"]),
        "source_num_nodes": int(metadata["source_num_nodes"]),
        "num_nodes": int(metadata["num_nodes"]),
        "target_mean_degree": int(metadata["target_mean_degree"]),
        "pair_id": int(metadata["pair_id"]),
        "selected_threshold": threshold_val,
        "average_precision": ap,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": float(precision_b[0, 0]),
        "recall": float(recall_b[0, 0]),
        "f1": float(f1_b[0, 0]),
        "jaccard": float(jaccard_b[0, 0]),
        "true_density": float(np.mean(labels_np)),
        "predicted_density": float(pred_density_b[0, 0]),
    }


def _summarize_split_records(records: list[dict[str, Any]], threshold_val: float) -> dict[str, Any]:
    dyn_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    family_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    degree_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        dyn_groups[rec["dynamics"]].append(rec)
        family_groups[rec["graph_family"]].append(rec)
        degree_groups[int(rec["target_mean_degree"])].append(rec)

    overall = aggregate_sample_metrics(records)
    overall["selected_threshold"] = threshold_val
    ordered_dynamics = [dyn for dyn in BINARY_DYNAMICS if dyn in dyn_groups]
    ordered_dynamics.extend(sorted(set(dyn_groups) - set(ordered_dynamics)))
    return {
        "overall": overall,
        "by_dynamics": {
            dyn: aggregate_sample_metrics(dyn_groups[dyn]) for dyn in ordered_dynamics
        },
        "by_graph_family": {
            fam: aggregate_sample_metrics(family_groups[fam])
            for fam in sorted(family_groups)
        },
        "by_target_mean_degree": {
            str(deg): aggregate_sample_metrics(degree_groups[deg])
            for deg in sorted(degree_groups)
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute and evaluate Stage 1 multiscale initialization caches on large_binary."
    )
    parser.add_argument("--kernel-checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Target cache directory (default: <checkpoint_dir>/large_initialization_cache).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=ALL_SPLITS,
        default=list(ALL_SPLITS),
    )
    parser.add_argument(
        "--inference-rollouts",
        type=int,
        default=None,
        help="Rollouts sampled from inference pool (defaults to checkpoint eval_sampling.rollouts, else 100).",
    )
    parser.add_argument(
        "--inference-steps",
        type=int,
        default=None,
        help="Steps per rollout (defaults to checkpoint eval_sampling.steps, else 10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sampling seed (defaults to checkpoint eval_sampling.sampling_seed, else 42).",
    )
    parser.add_argument("--window-batch-k10", type=int, default=DEFAULT_WINDOW_BATCH_SIZES[10])
    parser.add_argument("--window-batch-k15", type=int, default=DEFAULT_WINDOW_BATCH_SIZES[15])
    parser.add_argument("--window-batch-k20", type=int, default=DEFAULT_WINDOW_BATCH_SIZES[20])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp32"),
        default="bf16",
        help="Kernel forward precision on CUDA (default: bf16; automatically fp32 on CPU).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {args.device!r} was requested, but CUDA is unavailable")
    amp_dtype, precision_name = resolve_amp_dtype(args.precision, device)

    window_batch_sizes = {
        10: int(args.window_batch_k10),
        15: int(args.window_batch_k15),
        20: int(args.window_batch_k20),
    }
    if any(v <= 0 for v in window_batch_sizes.values()):
        raise ValueError("all window batch sizes must be positive")

    kernel_checkpoint = args.kernel_checkpoint.resolve()
    data_root = args.data_root.resolve()
    cache_root = (
        args.cache_dir.expanduser().resolve()
        if args.cache_dir is not None
        else kernel_checkpoint.parent / "large_initialization_cache"
    )
    cache_root.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(kernel_checkpoint, map_location="cpu", weights_only=False)
    for field in ("model_version", "model_config", "model_state_dict", "validation_selected_threshold"):
        if field not in checkpoint:
            raise KeyError(f"kernel checkpoint is missing required key: {field}")
    model_version = str(checkpoint["model_version"])
    if model_version != EXPECTED_MODEL_VERSION:
        raise ValueError(
            f"kernel checkpoint model_version={model_version!r}, expected {EXPECTED_MODEL_VERSION!r}"
        )

    inference_rollouts, inference_steps, sampling_seed, sampling_sources = resolve_eval_sampling(
        checkpoint,
        eval_rollouts=args.inference_rollouts,
        eval_steps=args.inference_steps,
        seed=args.seed,
    )
    if device.type == "cuda":
        for scale in DEFAULT_SCALES:
            max_safe = max(
                1,
                CUDA_SDPA_MAX_BATCH // (inference_rollouts * max(scale, inference_steps + 1)),
            )
            if window_batch_sizes[scale] > max_safe:
                window_batch_sizes[scale] = max_safe
    validation_threshold = float(checkpoint["validation_selected_threshold"])
    threshold_arr = np.asarray([validation_threshold], dtype=np.float64)
    checkpoint_epoch = int(checkpoint.get("epoch", -1))

    initializer = FrozenMultiscaleKernelInitializer(
        small_model_config=dict(checkpoint["model_config"]),
        pretrained_state_dict=checkpoint["model_state_dict"],
        scales=DEFAULT_SCALES,
    ).to(device)
    initializer.eval()

    splits = tuple(dict.fromkeys(args.splits))
    expected_protocol = {
        "kernel_model_version": model_version,
        "kernel_checkpoint": str(kernel_checkpoint),
        "kernel_epoch": checkpoint_epoch,
        "kernel_scales": list(DEFAULT_SCALES),
        "inference_rollouts": inference_rollouts,
        "inference_steps": inference_steps,
        "sampling_seed": sampling_seed,
    }

    config = {
        "kernel_checkpoint": str(kernel_checkpoint),
        "kernel_model_version": model_version,
        "kernel_epoch": checkpoint_epoch,
        "validation_selected_threshold": validation_threshold,
        "data_root": str(data_root),
        "cache_root": str(cache_root),
        "splits": list(splits),
        "kernel_scales": list(DEFAULT_SCALES),
        "window_batch_sizes": {str(k): v for k, v in window_batch_sizes.items()},
        "inference_pool": "inference",
        "inference_rollouts": inference_rollouts,
        "inference_steps": inference_steps,
        "sampling_seed": sampling_seed,
        "sampling_sources": sampling_sources,
        "device": str(device),
        "precision": precision_name,
    }
    write_json(cache_root / "config.json", config)

    summary_path = cache_root / "summary.json"
    summary_splits: dict[str, Any] = {}
    if summary_path.is_file():
        existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if isinstance(existing_summary.get("splits"), dict):
            summary_splits.update(existing_summary["splits"])

    print(
        f"[INIT] checkpoint={kernel_checkpoint} (epoch={checkpoint_epoch}, thr={validation_threshold:.2f}) | "
        f"cache={cache_root} | R={inference_rollouts}, T={inference_steps}, seed={sampling_seed} | "
        f"precision={precision_name} | window_batches={window_batch_sizes}",
        flush=True,
    )

    total_started = time.perf_counter()
    for split in splits:
        split_started = time.perf_counter()
        dataset = LargeBinaryDynamicsDataset(split=split, data_root=data_root)
        generated_count = 0
        skipped_count = 0
        records: list[dict[str, Any]] = []

        progress = tqdm(
            range(len(dataset)),
            desc=f"Init {split}",
            ncols=120,
            dynamic_ncols=False,
            ascii=True,
            leave=True,
        )
        for sample_index in progress:
            metadata = dataset.sample_metadata(sample_index)
            num_nodes = int(metadata["num_nodes"])
            dynamics = str(metadata["dynamics"])
            out_path = _cache_path(cache_root, metadata)

            initial_logits = _try_load_cached_initial_logits(
                out_path,
                num_nodes=num_nodes,
                dynamics=dynamics,
                expected_protocol=expected_protocol,
            )
            if initial_logits is not None:
                skipped_count += 1
                cache_status = "cached"
            else:
                rollout_seed = _deterministic_sample_seed(sampling_seed, sample_index)
                inference_x = dataset.load_inference_x(
                    sample_index,
                    num_rollouts=inference_rollouts,
                    num_steps=inference_steps,
                    rollout_seed=rollout_seed,
                ).to(device, non_blocking=(device.type == "cuda"))

                initialization = initializer(
                    inference_x,
                    window_batch_sizes=window_batch_sizes,
                    amp_dtype=amp_dtype,
                )
                scale_logits = initialization["scale_logits"]
                initial_logits = initialization["initial_logits"].detach().cpu().to(torch.float32)
                payload = {
                    **expected_protocol,
                    "split": split,
                    "graph_id": metadata["graph_id"],
                    "graph_dir": metadata["graph_dir"],
                    "dynamics": dynamics,
                    "graph_family": metadata["graph_family"],
                    "source_num_nodes": metadata["source_num_nodes"],
                    "num_nodes": num_nodes,
                    "target_mean_degree": metadata["target_mean_degree"],
                    "replicate_id": metadata["replicate_id"],
                    "pair_id": metadata["pair_id"],
                    "rollout_seed": rollout_seed,
                    "precision": precision_name,
                    "z10": scale_logits[10].detach().cpu().to(torch.float32),
                    "z15": scale_logits[15].detach().cpu().to(torch.float32),
                    "z20": scale_logits[20].detach().cpu().to(torch.float32),
                    "lagged_correlation": initialization["lagged_correlation"]
                    .detach()
                    .cpu()
                    .to(torch.float32),
                    "initial_logits": initial_logits,
                }
                _atomic_save_cache(out_path, payload)
                generated_count += 1
                cache_status = "generated"

            adjacency = dataset.load_adjacency(sample_index)
            records.append(
                _score_stitched_sample(
                    adjacency,
                    initial_logits,
                    metadata,
                    threshold_arr,
                    validation_threshold,
                )
            )
            progress.set_postfix(dyn=dynamics[:8], N=num_nodes, state=cache_status)

        if device.type == "cuda":
            torch.cuda.empty_cache()

        split_elapsed = time.perf_counter() - split_started
        split_metrics = _summarize_split_records(records, validation_threshold)
        write_csv(cache_root / f"{split}_per_sample.csv", records)

        summary_splits[split] = {
            "total_samples": len(dataset),
            "generated_samples": generated_count,
            "skipped_cached_samples": skipped_count,
            "elapsed_seconds": split_elapsed,
            **split_metrics,
        }
        write_json(
            summary_path,
            {
                "kernel_checkpoint": str(kernel_checkpoint),
                "kernel_model_version": model_version,
                "kernel_epoch": checkpoint_epoch,
                "validation_selected_threshold": validation_threshold,
                "data_root": str(data_root),
                "cache_root": str(cache_root),
                "inference_rollouts": inference_rollouts,
                "inference_steps": inference_steps,
                "sampling_seed": sampling_seed,
                "precision": precision_name,
                "total_elapsed_seconds": time.perf_counter() - total_started,
                "splits": summary_splits,
            },
        )
        overall = split_metrics["overall"]
        print(
            f"[INIT] {split} | gen={generated_count} skip={skipped_count} | "
            f"AP={overall['average_precision']:.6f} | F1={overall['f1']:.6f} | "
            f"Jaccard={overall['jaccard']:.6f} | thr={validation_threshold:.2f} | "
            f"time={split_elapsed:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
