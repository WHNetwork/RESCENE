"""Evaluate the Stage 1 binary small structural checkpoint on small_binary splits."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable
import contextlib
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.binary_dynamics import BINARY_DYNAMICS  # noqa: E402
from data_loading.binary import (  # noqa: E402
    BinarySameNodeCountBatchSampler,
    BinaryStructuralDataset,
    EVAL_ROLLOUTS,
    EVAL_STEPS,
    collate_binary_structural_batch,
)
from modeling.small_structural import (  # noqa: E402
    RESCENESmallStructuralModel,
)


DATA_ROOT = PROJECT_ROOT / "data_generation" / "data" / "small_binary"
CHECKPOINT_PATH = PROJECT_ROOT / "runs" / "stage1_binary" / "best.pt"
DEFAULT_EVAL_SEED = 42
THRESHOLD_CANDIDATES: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))
SCALAR_METRIC_KEYS: tuple[str, ...] = (
    "average_precision",
    "pr_auc",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "jaccard",
    "true_density",
    "predicted_density",
)


def upper_triangle(values: torch.Tensor) -> torch.Tensor:
    """Extract strict upper-triangle entries [B, E] from symmetric [B, N, N] tensors."""
    num_nodes = int(values.shape[-1])
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1, device=values.device)
    return values[:, upper[0], upper[1]]


def resolve_amp_dtype(
    precision: str,
    device: torch.device,
) -> tuple[torch.dtype | None, str]:
    """Resolve autocast dtype; BF16 is active on supported CUDA devices, else FP32."""
    if precision == "fp32" or device.type != "cuda":
        return None, "fp32"
    if precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "CUDA bfloat16 is not supported on this GPU; pass --precision fp32"
            )
        return torch.bfloat16, "bf16"
    raise ValueError(f"unsupported precision: {precision!r}")


def autocast_context(
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> contextlib.AbstractContextManager[Any]:
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=amp_dtype)


def compute_ranking_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float, float | None]:
    """Compute exact per-graph AP, PR-AUC, and ROC-AUC (None for single-class graphs)."""
    y = (labels >= 0.5).astype(np.int64, copy=False)
    total_pos = int(y.sum())
    total_neg = int(y.size - total_pos)
    if total_pos == 0:
        return 0.0, 0.0, None

    order = np.argsort(scores, kind="mergesort")[::-1]
    y_sorted = y[order]
    s_sorted = scores[order]

    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted, dtype=np.int64)[threshold_idxs]
    fps = (threshold_idxs + 1) - tps

    precision = np.empty(tps.size + 1, dtype=np.float64)
    recall = np.empty(tps.size + 1, dtype=np.float64)
    precision[0] = 1.0
    precision[1:] = tps / (tps + fps)
    recall[0] = 0.0
    recall[1:] = tps / float(total_pos)

    delta_recall = np.diff(recall)
    average_precision = float(np.sum(delta_recall * precision[1:]))
    pr_auc = float(np.sum(delta_recall * 0.5 * (precision[:-1] + precision[1:])))

    roc_auc: float | None = None
    if total_neg > 0:
        tpr = np.empty(tps.size + 1, dtype=np.float64)
        fpr = np.empty(fps.size + 1, dtype=np.float64)
        tpr[0] = 0.0
        tpr[1:] = tps / float(total_pos)
        fpr[0] = 0.0
        fpr[1:] = fps / float(total_neg)
        roc_auc = float(np.sum(np.diff(fpr) * 0.5 * (tpr[:-1] + tpr[1:])))

    return average_precision, pr_auc, roc_auc


def batch_threshold_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized per-graph F1, Jaccard, Precision, Recall, Predicted Density over K thresholds."""
    labels_bool = labels >= 0.5
    preds = scores[:, None, :] >= thresholds[None, :, None]
    tp = (preds & labels_bool[:, None, :]).sum(axis=2, dtype=np.int64)
    pred_pos = preds.sum(axis=2, dtype=np.int64)
    true_pos = labels_bool.sum(axis=1, dtype=np.int64)[:, None]
    fp = pred_pos - tp
    fn = true_pos - tp

    f1_denom = 2 * tp + fp + fn
    jaccard_denom = tp + fp + fn
    f1 = np.where(f1_denom > 0, (2.0 * tp) / np.maximum(f1_denom, 1), 0.0)
    jaccard = np.where(jaccard_denom > 0, tp / np.maximum(jaccard_denom, 1), 0.0)
    precision = np.where(pred_pos > 0, tp / np.maximum(pred_pos, 1), 0.0)
    recall = np.where(true_pos > 0, tp / np.maximum(true_pos, 1), 0.0)
    predicted_density = pred_pos / float(labels.shape[1])
    return f1, jaccard, precision, recall, predicted_density


def aggregate_sample_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Macro-average per-sample metrics while tracking valid ROC-AUC counts."""
    result: dict[str, Any] = {
        "sample_count": len(records),
        "roc_auc_defined_sample_count": sum(
            record["roc_auc"] is not None for record in records
        ),
    }
    for key in SCALAR_METRIC_KEYS:
        values = [record[key] for record in records if record[key] is not None]
        result[key] = float(np.mean(values)) if values else None
    return result


def build_eval_loader(
    split: str,
    data_root: Path,
    *,
    batch_size: int,
    num_workers: int,
    eval_rollouts: int,
    eval_steps: int,
    sampling_seed: int,
    pin_memory: bool,
    persistent_workers: bool = False,
) -> tuple[BinaryStructuralDataset, DataLoader]:
    """Construct the deterministic fixed-(R, T) dataset and loader shared by val/test/eval."""
    dataset = BinaryStructuralDataset(
        split=split,
        data_root=data_root,
        default_rollouts=eval_rollouts,
        default_steps=eval_steps,
        sampling_seed=sampling_seed,
    )
    sampler = BinarySameNodeCountBatchSampler(
        dataset,
        batch_size,
        shuffle=False,
        r_min=eval_rollouts,
        r_max=eval_rollouts,
        t_min=eval_steps,
        t_max=eval_steps,
        sampling_seed=sampling_seed,
        fixed_sample_seeds=True,
    )
    worker_kwargs: dict[str, Any] = (
        {"prefetch_factor": 4, "persistent_workers": persistent_workers}
        if num_workers > 0
        else {}
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_binary_structural_batch,
        pin_memory=pin_memory,
        **worker_kwargs,
    )
    return dataset, loader


def resolve_eval_sampling(
    checkpoint: dict[str, Any],
    *,
    eval_rollouts: int | None = None,
    eval_steps: int | None = None,
    seed: int | None = None,
) -> tuple[int, int, int, dict[str, str]]:
    """Resolve evaluation sampling parameters: CLI > checkpoint eval_sampling > defaults."""
    training_cfg = checkpoint.get("training_configuration")
    ckpt_eval = (
        training_cfg.get("eval_sampling", {})
        if isinstance(training_cfg, dict) and isinstance(training_cfg.get("eval_sampling"), dict)
        else {}
    )

    def _pick(
        cli_val: int | None,
        ckpt_key: str,
        default_val: int,
    ) -> tuple[int, str]:
        if cli_val is not None:
            return int(cli_val), "cli"
        if ckpt_key in ckpt_eval:
            return int(ckpt_eval[ckpt_key]), "checkpoint"
        return default_val, "default"

    resolved_rollouts, rollouts_src = _pick(eval_rollouts, "rollouts", EVAL_ROLLOUTS)
    resolved_steps, steps_src = _pick(eval_steps, "steps", EVAL_STEPS)
    resolved_seed, seed_src = _pick(seed, "sampling_seed", DEFAULT_EVAL_SEED)
    if resolved_rollouts <= 0 or resolved_steps <= 0 or resolved_seed < 0:
        raise ValueError("eval_rollouts and eval_steps must be positive and seed non-negative")
    return resolved_rollouts, resolved_steps, resolved_seed, {
        "eval_rollouts": rollouts_src,
        "eval_steps": steps_src,
        "seed": seed_src,
    }


def evaluate_binary_structural_model(
    model: RESCENESmallStructuralModel,
    loader: DataLoader,
    device: torch.device,
    *,
    selected_threshold: float | None = None,
    threshold_candidates: tuple[float, ...] = THRESHOLD_CANDIDATES,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    description: str = "Evaluation",
    collect_figures_dir: Path | None = None,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Evaluate a small structural model, optionally selecting the global threshold."""
    model.eval()
    thresholds = (
        np.asarray([float(selected_threshold)], dtype=np.float64)
        if selected_threshold is not None
        else np.asarray(threshold_candidates, dtype=np.float64)
    )

    loss_sum = 0.0
    sample_count = 0
    sample_indices: list[int] = []
    ranking_records: list[tuple[float, float, float | None, float]] = []
    f1_batches: list[np.ndarray] = []
    jaccard_batches: list[np.ndarray] = []
    precision_batches: list[np.ndarray] = []
    recall_batches: list[np.ndarray] = []
    pred_density_batches: list[np.ndarray] = []

    sample_paths: list[Path] = []
    seen_plot_groups: set[tuple[str, str]] = set()
    sample_figures_fn = None
    if collect_figures_dir is not None:
        from evaluation.reporting import sample_figures as sample_figures_fn

    dataset: BinaryStructuralDataset = loader.dataset
    non_blocking = device.type == "cuda"
    progress = tqdm(
        loader,
        desc=description,
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    with torch.no_grad():
        for batch in progress:
            x = batch["x"].to(device, non_blocking=non_blocking)
            adjacency = batch["adjacency"].to(device, non_blocking=non_blocking)
            with autocast_context(device, amp_dtype):
                logits = model(x)
            logits = logits.float()
            batch_size = int(x.shape[0])
            if loss_fn is not None:
                loss_sum += float(loss_fn(logits, adjacency).item()) * batch_size

            labels_np = upper_triangle(adjacency).cpu().numpy()
            scores_np = torch.sigmoid(upper_triangle(logits)).cpu().numpy()
            batch_indices = batch["sample_index"].tolist()
            sample_indices.extend(batch_indices)

            f1_b, jaccard_b, precision_b, recall_b, pred_density_b = (
                batch_threshold_metrics(labels_np, scores_np, thresholds)
            )
            f1_batches.append(f1_b)
            jaccard_batches.append(jaccard_b)
            precision_batches.append(precision_b)
            recall_batches.append(recall_b)
            pred_density_batches.append(pred_density_b)

            for row_idx, sample_index in enumerate(batch_indices):
                ap, pr_auc, roc_auc = compute_ranking_metrics(
                    labels_np[row_idx],
                    scores_np[row_idx],
                )
                ranking_records.append((ap, pr_auc, roc_auc, float(np.mean(labels_np[row_idx]))))
                if sample_figures_fn is not None and collect_figures_dir is not None:
                    sample_paths.extend(
                        sample_figures_fn(
                            collect_figures_dir,
                            dataset.sample_metadata(sample_index),
                            adjacency[row_idx],
                            torch.sigmoid(logits[row_idx]),
                            seen_plot_groups,
                        )
                    )

            sample_count += batch_size

    all_f1 = np.concatenate(f1_batches, axis=0)
    all_jaccard = np.concatenate(jaccard_batches, axis=0)
    all_precision = np.concatenate(precision_batches, axis=0)
    all_recall = np.concatenate(recall_batches, axis=0)
    all_pred_density = np.concatenate(pred_density_batches, axis=0)

    if selected_threshold is None:
        mean_f1 = all_f1.mean(axis=0)
        mean_jaccard = all_jaccard.mean(axis=0)
        best_idx = max(
            range(thresholds.size),
            key=lambda idx: (
                float(mean_f1[idx]),
                float(mean_jaccard[idx]),
                -float(thresholds[idx]),
            ),
        )
        chosen_threshold = float(thresholds[best_idx])
    else:
        best_idx = 0
        chosen_threshold = float(selected_threshold)

    records: list[dict[str, Any]] = []
    dyn_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    family_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    node_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for pos, sample_index in enumerate(sample_indices):
        meta = dataset.sample_metadata(sample_index)
        ap, pr_auc, roc_auc, true_density = ranking_records[pos]
        record = {
            "sample_index": int(sample_index),
            "graph_id": meta["graph_id"],
            "graph_dir": meta["graph_dir"],
            "dynamics": meta["dynamics"],
            "graph_family": meta["graph_family"],
            "source_num_nodes": int(meta["source_num_nodes"]),
            "num_nodes": int(meta["num_nodes"]),
            "target_mean_degree": int(meta["target_mean_degree"]),
            "selected_threshold": chosen_threshold,
            "average_precision": ap,
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "precision": float(all_precision[pos, best_idx]),
            "recall": float(all_recall[pos, best_idx]),
            "f1": float(all_f1[pos, best_idx]),
            "jaccard": float(all_jaccard[pos, best_idx]),
            "true_density": true_density,
            "predicted_density": float(all_pred_density[pos, best_idx]),
        }
        records.append(record)
        dyn_groups[record["dynamics"]].append(record)
        family_groups[record["graph_family"]].append(record)
        node_groups[record["num_nodes"]].append(record)

    overall = aggregate_sample_metrics(records)
    overall["selected_threshold"] = chosen_threshold
    mean_loss = (loss_sum / sample_count) if loss_fn is not None else None
    if mean_loss is not None:
        overall["loss"] = float(mean_loss)

    ordered_dynamics = [dyn for dyn in BINARY_DYNAMICS if dyn in dyn_groups]
    ordered_dynamics.extend(sorted(set(dyn_groups) - set(ordered_dynamics)))

    return {
        "overall": overall,
        "by_dynamics": {
            dyn: aggregate_sample_metrics(dyn_groups[dyn]) for dyn in ordered_dynamics
        },
        "by_graph_family": {
            family: aggregate_sample_metrics(family_groups[family])
            for family in sorted(family_groups)
        },
        "by_num_nodes": {
            str(num_nodes): aggregate_sample_metrics(node_groups[num_nodes])
            for num_nodes in sorted(node_groups)
        },
        "selected_threshold": chosen_threshold,
        "loss": mean_loss,
        "per_sample": records,
        "sample_paths": sample_paths,
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_evaluation_outputs(
    output_dir: Path,
    results: dict[str, Any],
    *,
    checkpoint_path: Path,
    model_version: str | None,
    checkpoint_epoch: int | None,
    data_root: Path,
    split: str,
    batch_size: int,
    num_workers: int,
    eval_rollouts: int,
    eval_steps: int,
    sampling_seed: int,
    selected_threshold: float,
    eval_seconds: float,
    eval_sampling_sources: dict[str, str] | None = None,
    extra_config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Save summary.json, per_sample.csv, and config.json in one shared format."""
    summary: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "model_version": model_version,
        "checkpoint_epoch": checkpoint_epoch,
        "data_root": str(data_root),
        "split": split,
        "eval_rollouts": eval_rollouts,
        "eval_steps": eval_steps,
        "seed": sampling_seed,
        "selected_threshold": selected_threshold,
        "threshold_source": "checkpoint_validation_selected_threshold",
        "evaluation_seconds": eval_seconds,
        "overall": results["overall"],
        "by_dynamics": results["by_dynamics"],
        "by_graph_family": results["by_graph_family"],
        "by_num_nodes": results["by_num_nodes"],
    }
    config: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "model_version": model_version,
        "checkpoint_epoch": checkpoint_epoch,
        "data_root": str(data_root),
        "split": split,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "eval_rollouts": eval_rollouts,
        "eval_steps": eval_steps,
        "seed": sampling_seed,
        "validation_selected_threshold": selected_threshold,
        "sample_count": len(results["per_sample"]),
    }
    if eval_sampling_sources is not None:
        summary["eval_sampling_sources"] = eval_sampling_sources
        config["eval_sampling_sources"] = eval_sampling_sources
    if extra_config:
        config.update(extra_config)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "config.json", config)
    write_csv(output_dir / "per_sample.csv", results["per_sample"])
    write_json(output_dir / "summary.json", summary)
    return summary, config


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the Stage 1 binary small structural predictor."
    )
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--eval-rollouts",
        type=int,
        default=None,
        help="Rollouts per sample (defaults to checkpoint eval_sampling.rollouts, else 100).",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=None,
        help="Steps per rollout (defaults to checkpoint eval_sampling.steps, else 10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Evaluation sampling seed (defaults to checkpoint eval_sampling.sampling_seed, else 42).",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp32"),
        default="bf16",
        help="Forward precision on CUDA (default: bf16; automatically fp32 on CPU).",
    )
    parser.add_argument(
        "--swanlab-mode",
        choices=("disabled", "online", "offline", "local"),
        default="disabled",
    )
    parser.add_argument("--swanlab-project", type=str, default="RESCENE")
    parser.add_argument("--swanlab-experiment-name", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    checkpoint_path = args.checkpoint.resolve()
    data_root = args.data_root.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else checkpoint_path.parent / "evaluation"
    )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {args.device!r} was requested, but CUDA is unavailable")
    amp_dtype, precision_name = resolve_amp_dtype(args.precision, device)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    validation_threshold = float(checkpoint["validation_selected_threshold"])
    eval_rollouts, eval_steps, sampling_seed, sources = resolve_eval_sampling(
        checkpoint,
        eval_rollouts=args.eval_rollouts,
        eval_steps=args.eval_steps,
        seed=args.seed,
    )

    _, loader = build_eval_loader(
        args.split,
        data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        eval_rollouts=eval_rollouts,
        eval_steps=eval_steps,
        sampling_seed=sampling_seed,
        pin_memory=device.type == "cuda",
    )

    model = RESCENESmallStructuralModel(**dict(checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    started = time.perf_counter()
    results = evaluate_binary_structural_model(
        model,
        loader,
        device,
        selected_threshold=validation_threshold,
        description=f"Evaluate {args.split}",
        collect_figures_dir=output_dir if args.swanlab_mode != "disabled" else None,
        amp_dtype=amp_dtype,
    )
    eval_seconds = time.perf_counter() - started

    summary, config = save_evaluation_outputs(
        output_dir,
        results,
        checkpoint_path=checkpoint_path,
        model_version=checkpoint.get("model_version"),
        checkpoint_epoch=checkpoint.get("epoch"),
        data_root=data_root,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        eval_rollouts=eval_rollouts,
        eval_steps=eval_steps,
        sampling_seed=sampling_seed,
        selected_threshold=validation_threshold,
        eval_seconds=eval_seconds,
        eval_sampling_sources=sources,
        extra_config={
            "precision": precision_name,
            "swanlab_mode": args.swanlab_mode,
            "swanlab_project": args.swanlab_project,
            "swanlab_experiment_name": args.swanlab_experiment_name,
        },
    )

    if args.swanlab_mode != "disabled":
        from evaluation.reporting import publish

        publish(
            results["per_sample"],
            summary,
            "discrete",
            "small",
            output_dir,
            args,
            config,
            results["sample_paths"],
        )

    overall = results["overall"]
    roc_auc_text = f"{overall['roc_auc']:.6f}" if overall["roc_auc"] is not None else "N/A"
    print(
        f"Split={args.split} | samples={overall['sample_count']} | "
        f"AP={overall['average_precision']:.6f} | "
        f"PR-AUC={overall['pr_auc']:.6f} | "
        f"ROC-AUC={roc_auc_text} | "
        f"F1={overall['f1']:.6f} | "
        f"Jaccard={overall['jaccard']:.6f} | "
        f"threshold={validation_threshold:.2f} | "
        f"time={eval_seconds:.1f}s"
    )
    print(f"Saved evaluation results to: {output_dir}")


if __name__ == "__main__":
    main()
