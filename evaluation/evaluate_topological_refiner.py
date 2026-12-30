"""Evaluate the Stage 2 Topological Sliding Window Refiner on large_binary splits."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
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
from data_loading.binary import LargeBinaryDynamicsDataset  # noqa: E402
from evaluation.evaluate_small_structural import (  # noqa: E402
    resolve_amp_dtype,
    write_csv,
    write_json,
)
from modeling.multiscale_initializer import WINDOW_BATCH_SIZES  # noqa: E402
from modeling.topological_refiner import (  # noqa: E402
    TopologicalSlidingWindowRefiner,
)


DEFAULT_CHECKPOINT = PROJECT_ROOT / "runs" / "stage1_binary_fixed" / "best.pt"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data_generation" / "data" / "large_binary"
DEFAULT_CACHE_DIR = (
    PROJECT_ROOT / "runs" / "stage1_binary_fixed" / "large_initialization_cache"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT / "runs" / "stage1_binary_fixed" / "topological_refiner"
)

VALID_SPLITS: tuple[str, ...] = (
    "test_n100",
    "test_n200",
    "test_n500",
    "test_n1000",
    "validation",
    "train",
)

METHOD_FUSED_A0 = "Original Fused A0"
METHOD_K20 = "Original K20"
STRATEGY_TO_METHOD: tuple[tuple[str, str], ...] = (
    ("k20_only", "Refined K20 Only"),
    ("majority_voting", "Refined Majority Voting"),
    ("unanimous_voting", "Refined Unanimous Voting"),
    ("mean_logit_fusion", "Refined Mean Logit Fusion"),
)
REFINED_METHODS: tuple[str, ...] = tuple(label for _, label in STRATEGY_TO_METHOD)
ALL_METHODS: tuple[str, ...] = (METHOD_FUSED_A0, METHOD_K20, *REFINED_METHODS)

FAMILY_ORDER: tuple[str, ...] = ("er", "ws", "ba")

BASE_MACRO_KEYS: tuple[str, ...] = (
    "precision",
    "recall",
    "f1",
    "jaccard",
    "predicted_mean_degree",
)
BASE_COUNT_KEYS: tuple[str, ...] = (
    "true_edges",
    "predicted_edges",
    "tp",
    "fp",
    "fn",
)
REFINED_COUNT_KEYS: tuple[str, ...] = (
    "initial_edges",
    "initial_tp",
    "initial_fp",
    "deleted_edges",
    "correctly_deleted_fp",
    "incorrectly_deleted_tp",
    "unable_to_construct_window_edges",
)
REFINED_RATIO_KEYS: tuple[str, ...] = (
    "deletion_precision",
    "fp_removal_rate",
    "tp_false_deletion_rate",
)

EDGE_PREDICTION_FIELDS: tuple[str, ...] = (
    "sample_index",
    "graph_id",
    "dynamics",
    "graph_family",
    "num_nodes",
    "target_mean_degree",
    "u",
    "v",
    "p0_fused",
    "p0_k20",
    "z10_new",
    "z15_new",
    "z20_new",
    "z_fused_new",
    "p10_new",
    "p15_new",
    "p20_new",
    "p_fused_new",
    "window_found_k10",
    "window_found_k15",
    "window_found_k20",
    "unable_to_construct_window",
    "delete_k20_only",
    "delete_majority_voting",
    "delete_unanimous_voting",
    "delete_mean_logit_fusion",
    "is_true_edge",
)

DELTA_F1_TOL = 1.0e-12


def _resolve_threshold(
    cli_threshold: float | None,
    cache_dir: Path,
    checkpoint: dict[str, Any],
) -> tuple[float, str]:
    if cli_threshold is not None:
        return float(cli_threshold), "cli"
    cache_cfg_path = cache_dir / "config.json"
    if cache_cfg_path.is_file():
        cfg = json.loads(cache_cfg_path.read_text(encoding="utf-8"))
        if "validation_selected_threshold" in cfg:
            return float(cfg["validation_selected_threshold"]), str(cache_cfg_path)
    if "validation_selected_threshold" in checkpoint:
        return float(checkpoint["validation_selected_threshold"]), "checkpoint"
    raise KeyError(
        "threshold not specified and 'validation_selected_threshold' not found in "
        f"{cache_cfg_path} or checkpoint"
    )


def _confusion_metrics(
    tp: int,
    fp: int,
    fn: int,
    num_nodes: int,
) -> dict[str, float | int]:
    true_edges = tp + fn
    pred_edges = tp + fp
    precision = (tp / float(pred_edges)) if pred_edges > 0 else 0.0
    recall = (tp / float(true_edges)) if true_edges > 0 else 0.0
    f1_denom = 2 * tp + fp + fn
    jaccard_denom = tp + fp + fn
    f1 = (2.0 * tp / float(f1_denom)) if f1_denom > 0 else 0.0
    jaccard = (tp / float(jaccard_denom)) if jaccard_denom > 0 else 0.0
    return {
        "true_edges": true_edges,
        "predicted_edges": pred_edges,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "jaccard": jaccard,
        "predicted_mean_degree": (2.0 * pred_edges) / float(num_nodes),
    }


def _build_sample_record(
    metadata: dict[str, Any],
    method: str,
    metrics: dict[str, float | int],
    *,
    refined_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "sample_index": int(metadata["sample_index"]),
        "graph_id": str(metadata["graph_id"]),
        "dynamics": str(metadata["dynamics"]),
        "graph_family": str(metadata["graph_family"]),
        "num_nodes": int(metadata["num_nodes"]),
        "target_mean_degree": int(metadata["target_mean_degree"]),
        "method": method,
        "true_edges": int(metrics["true_edges"]),
        "predicted_edges": int(metrics["predicted_edges"]),
        "tp": int(metrics["tp"]),
        "fp": int(metrics["fp"]),
        "fn": int(metrics["fn"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "jaccard": float(metrics["jaccard"]),
        "predicted_mean_degree": float(metrics["predicted_mean_degree"]),
        "initial_edges": None,
        "initial_tp": None,
        "initial_fp": None,
        "deleted_edges": None,
        "correctly_deleted_fp": None,
        "incorrectly_deleted_tp": None,
        "deletion_precision": None,
        "fp_removal_rate": None,
        "tp_false_deletion_rate": None,
        "delta_f1": None,
        "unable_to_construct_window_edges": None,
    }
    if refined_stats is not None:
        record.update(refined_stats)
    return record


def _aggregate_method_group(
    records: list[dict[str, Any]],
    *,
    is_refined: bool,
) -> dict[str, Any]:
    count = len(records)
    summary: dict[str, Any] = {"sample_count": count}
    for key in BASE_MACRO_KEYS:
        summary[key] = float(np.mean([rec[key] for rec in records])) if count else 0.0
    for key in BASE_COUNT_KEYS:
        total = int(sum(int(rec[key]) for rec in records))
        summary[f"total_{key}"] = total
        summary[f"mean_{key}"] = (total / float(count)) if count else 0.0

    if not is_refined:
        return summary

    for key in REFINED_COUNT_KEYS:
        total = int(sum(int(rec[key]) for rec in records))
        summary[f"total_{key}"] = total
        summary[f"mean_{key}"] = (total / float(count)) if count else 0.0

    for key in REFINED_RATIO_KEYS:
        defined = [float(rec[key]) for rec in records if rec[key] is not None]
        summary[f"{key}_defined_count"] = len(defined)
        summary[f"macro_{key}"] = float(np.mean(defined)) if defined else None

    total_deleted = summary["total_deleted_edges"]
    total_del_fp = summary["total_correctly_deleted_fp"]
    total_del_tp = summary["total_incorrectly_deleted_tp"]
    total_init_fp = summary["total_initial_fp"]
    total_init_tp = summary["total_initial_tp"]

    summary["aggregate_deletion_precision"] = (
        (total_del_fp / float(total_deleted)) if total_deleted > 0 else None
    )
    summary["aggregate_fp_removal_rate"] = (
        (total_del_fp / float(total_init_fp)) if total_init_fp > 0 else None
    )
    summary["aggregate_tp_false_deletion_rate"] = (
        (total_del_tp / float(total_init_tp)) if total_init_tp > 0 else None
    )

    deltas = [float(rec["delta_f1"]) for rec in records]
    summary["mean_delta_f1"] = float(np.mean(deltas)) if deltas else 0.0
    summary["f1_improved_count"] = sum(d > DELTA_F1_TOL for d in deltas)
    summary["f1_degraded_count"] = sum(d < -DELTA_F1_TOL for d in deltas)
    summary["f1_unchanged_count"] = sum(abs(d) <= DELTA_F1_TOL for d in deltas)
    return summary


def _summarize_method(
    records: list[dict[str, Any]],
    *,
    is_refined: bool,
) -> dict[str, Any]:
    dyn_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    family_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    degree_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        dyn_groups[str(rec["dynamics"])].append(rec)
        family_groups[str(rec["graph_family"])].append(rec)
        degree_groups[int(rec["target_mean_degree"])].append(rec)

    ordered_dynamics = [d for d in BINARY_DYNAMICS if d in dyn_groups]
    ordered_dynamics.extend(sorted(set(dyn_groups) - set(ordered_dynamics)))
    ordered_families = [f for f in FAMILY_ORDER if f in family_groups]
    ordered_families.extend(sorted(set(family_groups) - set(ordered_families)))
    ordered_degrees = sorted(degree_groups)

    return {
        "overall": _aggregate_method_group(records, is_refined=is_refined),
        "by_dynamics": {
            dyn: _aggregate_method_group(dyn_groups[dyn], is_refined=is_refined)
            for dyn in ordered_dynamics
        },
        "by_graph_family": {
            fam: _aggregate_method_group(family_groups[fam], is_refined=is_refined)
            for fam in ordered_families
        },
        "by_target_mean_degree": {
            str(deg): _aggregate_method_group(degree_groups[deg], is_refined=is_refined)
            for deg in ordered_degrees
        },
    }


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.6f}"


def _csv_float(value: float) -> float | str:
    return "" if np.isnan(value) else float(value)


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _build_report_markdown(
    *,
    split: str,
    sample_count: int,
    threshold: float,
    threshold_source: str,
    precision_name: str,
    methods_summary: dict[str, Any],
) -> str:
    base = methods_summary[METHOD_FUSED_A0]
    ordered_dynamics = list(base["by_dynamics"].keys())
    ordered_degrees = [int(d) for d in base["by_target_mean_degree"].keys()]
    ordered_families = list(base["by_graph_family"].keys())

    sections: list[str] = [
        f"# Stage 2 Topological Sliding Window Refiner Report ({split})",
        "",
        f"- **Split**: `{split}`",
        f"- **Samples**: `{sample_count}`",
        f"- **Threshold**: `{threshold:.6f}` (source: `{threshold_source}`)",
        f"- **Precision**: `{precision_name}`",
        "",
        "## 表1：六种方法的总体性能对比",
        "",
        _markdown_table(
            [
                "Method",
                "Precision",
                "Recall",
                "F1",
                "Jaccard",
                "Mean Pred Edges",
                "Mean Delta F1",
            ],
            [
                [
                    method,
                    _fmt(methods_summary[method]["overall"]["precision"]),
                    _fmt(methods_summary[method]["overall"]["recall"]),
                    _fmt(methods_summary[method]["overall"]["f1"]),
                    _fmt(methods_summary[method]["overall"]["jaccard"]),
                    _fmt(methods_summary[method]["overall"]["mean_predicted_edges"]),
                    _fmt(methods_summary[method]["overall"].get("mean_delta_f1")),
                ]
                for method in ALL_METHODS
            ],
        ),
        "",
        "## 表2：14种动力学下六种方法的F1对比",
        "",
        _markdown_table(
            ["Dynamics", *ALL_METHODS],
            [
                [
                    dyn,
                    *(_fmt(methods_summary[m]["by_dynamics"][dyn]["f1"]) for m in ALL_METHODS),
                ]
                for dyn in ordered_dynamics
            ],
        ),
        "",
        "## 表3：不同目标平均度下六种方法的F1对比",
        "",
        _markdown_table(
            ["Degree", *ALL_METHODS],
            [
                [
                    str(deg),
                    *(
                        _fmt(methods_summary[m]["by_target_mean_degree"][str(deg)]["f1"])
                        for m in ALL_METHODS
                    ),
                ]
                for deg in ordered_degrees
            ],
        ),
        "",
        "## 表4：ER、WS、BA三种拓扑下六种方法的F1对比",
        "",
        _markdown_table(
            ["Family", *ALL_METHODS],
            [
                [
                    fam,
                    *(
                        _fmt(methods_summary[m]["by_graph_family"][fam]["f1"])
                        for m in ALL_METHODS
                    ),
                ]
                for fam in ordered_families
            ],
        ),
        "",
        "## 表5：四种删除策略的总体删除效果",
        "",
        _markdown_table(
            [
                "Strategy",
                "Total Deleted",
                "Correctly Deleted FP",
                "Incorrectly Deleted TP",
                "Macro Del Prec",
                "Agg Del Prec",
                "Macro FP Removal",
                "Agg FP Removal",
                "Macro TP False Del",
                "Agg TP False Del",
                "Unable Window Edges",
            ],
            [
                [
                    method,
                    str(methods_summary[method]["overall"]["total_deleted_edges"]),
                    str(methods_summary[method]["overall"]["total_correctly_deleted_fp"]),
                    str(methods_summary[method]["overall"]["total_incorrectly_deleted_tp"]),
                    _fmt(methods_summary[method]["overall"]["macro_deletion_precision"]),
                    _fmt(methods_summary[method]["overall"]["aggregate_deletion_precision"]),
                    _fmt(methods_summary[method]["overall"]["macro_fp_removal_rate"]),
                    _fmt(methods_summary[method]["overall"]["aggregate_fp_removal_rate"]),
                    _fmt(methods_summary[method]["overall"]["macro_tp_false_deletion_rate"]),
                    _fmt(methods_summary[method]["overall"]["aggregate_tp_false_deletion_rate"]),
                    str(methods_summary[method]["overall"]["total_unable_to_construct_window_edges"]),
                ]
                for method in REFINED_METHODS
            ],
        ),
        "",
        "## 表6：分动力学统计四种删除策略的删除效果",
        "",
    ]

    for method in REFINED_METHODS:
        sections.append(f"### {method}")
        sections.append("")
        sections.append(
            _markdown_table(
                [
                    "Dynamics",
                    "Deleted",
                    "Correct FP",
                    "Wrong TP",
                    "Macro Del Prec",
                    "Agg Del Prec",
                    "Macro FP Removal",
                    "Agg FP Removal",
                    "Macro TP False Del",
                    "Agg TP False Del",
                    "Mean Delta F1",
                ],
                [
                    [
                        dyn,
                        str(methods_summary[method]["by_dynamics"][dyn]["total_deleted_edges"]),
                        str(methods_summary[method]["by_dynamics"][dyn]["total_correctly_deleted_fp"]),
                        str(methods_summary[method]["by_dynamics"][dyn]["total_incorrectly_deleted_tp"]),
                        _fmt(methods_summary[method]["by_dynamics"][dyn]["macro_deletion_precision"]),
                        _fmt(methods_summary[method]["by_dynamics"][dyn]["aggregate_deletion_precision"]),
                        _fmt(methods_summary[method]["by_dynamics"][dyn]["macro_fp_removal_rate"]),
                        _fmt(methods_summary[method]["by_dynamics"][dyn]["aggregate_fp_removal_rate"]),
                        _fmt(methods_summary[method]["by_dynamics"][dyn]["macro_tp_false_deletion_rate"]),
                        _fmt(methods_summary[method]["by_dynamics"][dyn]["aggregate_tp_false_deletion_rate"]),
                        _fmt(methods_summary[method]["by_dynamics"][dyn]["mean_delta_f1"]),
                    ]
                    for dyn in ordered_dynamics
                ],
            )
        )
        sections.append("")

    sections.extend(
        [
            "## 表7：四种策略相对于原始融合图的F1变化样本统计",
            "",
            _markdown_table(
                [
                    "Strategy",
                    "Improved",
                    "Degraded",
                    "Unchanged",
                    "Improved Ratio",
                    "Degraded Ratio",
                    "Mean Delta F1",
                ],
                [
                    [
                        method,
                        str(methods_summary[method]["overall"]["f1_improved_count"]),
                        str(methods_summary[method]["overall"]["f1_degraded_count"]),
                        str(methods_summary[method]["overall"]["f1_unchanged_count"]),
                        _fmt(
                            methods_summary[method]["overall"]["f1_improved_count"]
                            / float(sample_count)
                        ),
                        _fmt(
                            methods_summary[method]["overall"]["f1_degraded_count"]
                            / float(sample_count)
                        ),
                        _fmt(methods_summary[method]["overall"]["mean_delta_f1"]),
                    ]
                    for method in REFINED_METHODS
                ],
            ),
            "",
        ]
    )
    return "\n".join(sections)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Stage 2 Topological Sliding Window Refiner on large_binary."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--split",
        type=str,
        choices=VALID_SPLITS,
        default="test_n100",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp32"),
        default="bf16",
        help="Kernel forward precision on CUDA (default: bf16; automatically fp32 on CPU).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Binarization threshold (default: validation_selected_threshold from cache config.json).",
    )
    parser.add_argument("--window-batch-k10", type=int, default=WINDOW_BATCH_SIZES[10])
    parser.add_argument("--window-batch-k15", type=int, default=WINDOW_BATCH_SIZES[15])
    parser.add_argument("--window-batch-k20", type=int, default=WINDOW_BATCH_SIZES[20])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: runs/stage1_binary_fixed/topological_refiner/<split>).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    started = time.perf_counter()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {args.device!r} was requested, but CUDA is unavailable"
        )
    amp_dtype, precision_name = resolve_amp_dtype(args.precision, device)

    window_batch_sizes = {
        10: int(args.window_batch_k10),
        15: int(args.window_batch_k15),
        20: int(args.window_batch_k20),
    }
    if any(v <= 0 for v in window_batch_sizes.values()):
        raise ValueError("all window batch sizes must be positive")

    checkpoint_path = args.checkpoint.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else (DEFAULT_OUTPUT_ROOT / args.split).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    for field in ("model_config", "model_state_dict"):
        if field not in checkpoint:
            raise KeyError(f"checkpoint is missing required key: {field}")

    threshold, threshold_source = _resolve_threshold(
        args.threshold,
        cache_dir,
        checkpoint,
    )

    refiner = TopologicalSlidingWindowRefiner(
        small_model_config=dict(checkpoint["model_config"]),
        pretrained_state_dict=checkpoint["model_state_dict"],
    ).to(device)
    refiner.eval()

    dataset = LargeBinaryDynamicsDataset(split=args.split, data_root=data_root)
    sample_count = len(dataset)

    print(
        f"[REFINE] split={args.split} | samples={sample_count} | "
        f"checkpoint={checkpoint_path} | threshold={threshold:.6f} ({threshold_source}) | "
        f"device={device} | precision={precision_name} | window_batches={window_batch_sizes}",
        flush=True,
    )

    records_by_method: dict[str, list[dict[str, Any]]] = {
        method: [] for method in ALL_METHODS
    }
    all_sample_records: list[dict[str, Any]] = []

    # Cache only the active graph's adjacency across its 14 dynamics for post-hoc evaluation.
    cached_graph_dir: str | None = None
    cached_adj_bool: np.ndarray | None = None
    cached_upper_u: np.ndarray | None = None
    cached_upper_v: np.ndarray | None = None
    cached_true_upper: np.ndarray | None = None
    cached_true_edges = 0

    edge_csv_path = output_dir / "edge_predictions.csv"
    with edge_csv_path.open("w", newline="", encoding="utf-8") as edge_file:
        edge_writer = csv.DictWriter(edge_file, fieldnames=list(EDGE_PREDICTION_FIELDS))
        edge_writer.writeheader()

        progress = tqdm(
            range(sample_count),
            desc=f"Refine {args.split}",
            ncols=120,
            dynamic_ncols=False,
            ascii=True,
            leave=True,
        )
        for sample_index in progress:
            metadata = dataset.sample_metadata(sample_index)
            graph_dir = str(metadata["graph_dir"])
            dynamics = str(metadata["dynamics"])
            num_nodes = int(metadata["num_nodes"])

            cache_path = cache_dir / graph_dir / f"{dynamics}.pt"
            if not cache_path.is_file():
                raise FileNotFoundError(f"missing initialization cache: {cache_path}")
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            for key in (
                "initial_logits",
                "z20",
                "lagged_correlation",
                "inference_rollouts",
                "inference_steps",
                "rollout_seed",
            ):
                if key not in payload:
                    raise KeyError(f"missing required key {key!r} in {cache_path}")

            # Recover exact Stage 1 inference trajectories from the inference pool only.
            inference_x = dataset.load_inference_x(
                sample_index,
                num_rollouts=int(payload["inference_rollouts"]),
                num_steps=int(payload["inference_steps"]),
                rollout_seed=int(payload["rollout_seed"]),
            )

            # Stage 2 inference and deletion decisions (strictly without ground truth).
            result = refiner.refine(
                initial_logits=payload["initial_logits"],
                lagged_correlation=payload["lagged_correlation"],
                inference_x=inference_x,
                threshold=threshold,
                window_batch_sizes=window_batch_sizes,
                amp_dtype=amp_dtype,
            )

            # Baseline Original K20 predictions (strict upper triangle, same threshold).
            z20_cpu = payload["z20"].detach().cpu().to(dtype=torch.float32)
            z20_cpu = 0.5 * (z20_cpu + z20_cpu.transpose(0, 1))
            z20_cpu.fill_diagonal_(0.0)
            p0_k20_mat = torch.sigmoid(z20_cpu).numpy().astype(np.float64, copy=False)
            np.fill_diagonal(p0_k20_mat, 0.0)

            # --- Post-hoc evaluation begins ONLY after all predictions & decisions finish ---
            if graph_dir != cached_graph_dir:
                adj_tensor = dataset.load_adjacency(sample_index)
                adj_bool = adj_tensor.numpy() >= 0.5
                np.fill_diagonal(adj_bool, False)
                upper_u, upper_v = np.triu_indices(num_nodes, k=1)
                cached_adj_bool = adj_bool
                cached_upper_u = upper_u
                cached_upper_v = upper_v
                cached_true_upper = adj_bool[upper_u, upper_v]
                cached_true_edges = int(cached_true_upper.sum())
                cached_graph_dir = graph_dir

            assert cached_adj_bool is not None
            assert cached_upper_u is not None
            assert cached_upper_v is not None
            assert cached_true_upper is not None

            # 1. Original Fused A0
            edge_u = result.edges[:, 0]
            edge_v = result.edges[:, 1]
            edge_is_true = (
                cached_adj_bool[edge_u, edge_v]
                if result.edges.shape[0] > 0
                else np.zeros(0, dtype=bool)
            )
            init_edges = int(result.edges.shape[0])
            init_tp = int(edge_is_true.sum())
            init_fp = init_edges - init_tp
            init_fn = cached_true_edges - init_tp
            fused_metrics = _confusion_metrics(init_tp, init_fp, init_fn, num_nodes)
            fused_f1 = float(fused_metrics["f1"])
            rec_fused = _build_sample_record(metadata, METHOD_FUSED_A0, fused_metrics)
            records_by_method[METHOD_FUSED_A0].append(rec_fused)
            all_sample_records.append(rec_fused)

            # 2. Original K20
            k20_pred_upper = p0_k20_mat[cached_upper_u, cached_upper_v] >= threshold
            k20_pred_edges = int(k20_pred_upper.sum())
            k20_tp = int(np.count_nonzero(k20_pred_upper & cached_true_upper))
            k20_fp = k20_pred_edges - k20_tp
            k20_fn = cached_true_edges - k20_tp
            k20_metrics = _confusion_metrics(k20_tp, k20_fp, k20_fn, num_nodes)
            rec_k20 = _build_sample_record(metadata, METHOD_K20, k20_metrics)
            records_by_method[METHOD_K20].append(rec_k20)
            all_sample_records.append(rec_k20)

            # 3-6. Four Refined Strategies (each independently starting from A0)
            unable_count = int(result.unable_to_construct_window.sum())
            for strategy_key, method_name in STRATEGY_TO_METHOD:
                del_mask = result.delete_decisions[strategy_key]
                del_total = int(del_mask.sum())
                del_tp = int(np.count_nonzero(del_mask & edge_is_true))
                del_fp = del_total - del_tp

                new_tp = init_tp - del_tp
                new_fp = init_fp - del_fp
                new_fn = init_fn + del_tp
                refined_metrics = _confusion_metrics(new_tp, new_fp, new_fn, num_nodes)
                refined_stats = {
                    "initial_edges": init_edges,
                    "initial_tp": init_tp,
                    "initial_fp": init_fp,
                    "deleted_edges": del_total,
                    "correctly_deleted_fp": del_fp,
                    "incorrectly_deleted_tp": del_tp,
                    "deletion_precision": (
                        (del_fp / float(del_total)) if del_total > 0 else None
                    ),
                    "fp_removal_rate": (
                        (del_fp / float(init_fp)) if init_fp > 0 else None
                    ),
                    "tp_false_deletion_rate": (
                        (del_tp / float(init_tp)) if init_tp > 0 else None
                    ),
                    "delta_f1": float(refined_metrics["f1"]) - fused_f1,
                    "unable_to_construct_window_edges": unable_count,
                }
                rec_ref = _build_sample_record(
                    metadata,
                    method_name,
                    refined_metrics,
                    refined_stats=refined_stats,
                )
                records_by_method[method_name].append(rec_ref)
                all_sample_records.append(rec_ref)

            # Stream per-edge prediction rows for offline rule analysis.
            if init_edges > 0:
                p0_k20_edges = p0_k20_mat[edge_u, edge_v]
                del_k20 = result.delete_decisions["k20_only"]
                del_maj = result.delete_decisions["majority_voting"]
                del_una = result.delete_decisions["unanimous_voting"]
                del_fus = result.delete_decisions["mean_logit_fusion"]
                wf10 = result.window_found[10]
                wf15 = result.window_found[15]
                wf20 = result.window_found[20]
                unable = result.unable_to_construct_window
                z10_arr = result.z_new[10]
                z15_arr = result.z_new[15]
                z20_arr = result.z_new[20]
                p10_arr = result.p_new[10]
                p15_arr = result.p_new[15]
                p20_arr = result.p_new[20]
                zf_arr = result.z_fused_new
                pf_arr = result.p_fused_new

                edge_writer.writerows(
                    {
                        "sample_index": int(sample_index),
                        "graph_id": str(metadata["graph_id"]),
                        "dynamics": dynamics,
                        "graph_family": str(metadata["graph_family"]),
                        "num_nodes": num_nodes,
                        "target_mean_degree": int(metadata["target_mean_degree"]),
                        "u": int(edge_u[i]),
                        "v": int(edge_v[i]),
                        "p0_fused": float(result.p0_fused[i]),
                        "p0_k20": float(p0_k20_edges[i]),
                        "z10_new": _csv_float(z10_arr[i]),
                        "z15_new": _csv_float(z15_arr[i]),
                        "z20_new": _csv_float(z20_arr[i]),
                        "z_fused_new": _csv_float(zf_arr[i]),
                        "p10_new": _csv_float(p10_arr[i]),
                        "p15_new": _csv_float(p15_arr[i]),
                        "p20_new": _csv_float(p20_arr[i]),
                        "p_fused_new": _csv_float(pf_arr[i]),
                        "window_found_k10": int(wf10[i]),
                        "window_found_k15": int(wf15[i]),
                        "window_found_k20": int(wf20[i]),
                        "unable_to_construct_window": int(unable[i]),
                        "delete_k20_only": int(del_k20[i]),
                        "delete_majority_voting": int(del_maj[i]),
                        "delete_unanimous_voting": int(del_una[i]),
                        "delete_mean_logit_fusion": int(del_fus[i]),
                        "is_true_edge": int(edge_is_true[i]),
                    }
                    for i in range(init_edges)
                )

            progress.set_postfix(dyn=dynamics[:8], N=num_nodes, E0=init_edges)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    methods_summary = {
        method: _summarize_method(
            records_by_method[method],
            is_refined=(method in REFINED_METHODS),
        )
        for method in ALL_METHODS
    }
    elapsed_seconds = time.perf_counter() - started

    summary = {
        "split": args.split,
        "checkpoint": str(checkpoint_path),
        "data_root": str(data_root),
        "cache_dir": str(cache_dir),
        "output_dir": str(output_dir),
        "threshold": threshold,
        "threshold_source": threshold_source,
        "device": str(device),
        "precision": precision_name,
        "window_batch_sizes": {str(k): v for k, v in window_batch_sizes.items()},
        "sample_count": sample_count,
        "elapsed_seconds": elapsed_seconds,
        "methods": methods_summary,
    }
    write_json(output_dir / "summary.json", summary)
    write_csv(output_dir / "per_sample.csv", all_sample_records)

    report_text = _build_report_markdown(
        split=args.split,
        sample_count=sample_count,
        threshold=threshold,
        threshold_source=threshold_source,
        precision_name=precision_name,
        methods_summary=methods_summary,
    )
    (output_dir / "report.md").write_text(report_text, encoding="utf-8")

    print(
        f"[REFINE] Done split={args.split} in {elapsed_seconds:.1f}s | "
        f"Fused F1={methods_summary[METHOD_FUSED_A0]['overall']['f1']:.6f} | "
        f"Orig K20 F1={methods_summary[METHOD_K20]['overall']['f1']:.6f} | "
        f"K20-Only F1={methods_summary['Refined K20 Only']['overall']['f1']:.6f} | "
        f"Majority F1={methods_summary['Refined Majority Voting']['overall']['f1']:.6f} | "
        f"Unanimous F1={methods_summary['Refined Unanimous Voting']['overall']['f1']:.6f} | "
        f"MeanLogit F1={methods_summary['Refined Mean Logit Fusion']['overall']['f1']:.6f}",
        flush=True,
    )
    print(f"[REFINE] Saved outputs to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
