"""Post-hoc diagnostic analysis of Stage 1 multiscale initialization caches on large_binary."""

from __future__ import annotations

import argparse
from collections import defaultdict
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
    compute_ranking_metrics,
    write_csv,
    write_json,
)


DEFAULT_DATA_ROOT = PROJECT_ROOT / "data_generation" / "data" / "large_binary"
DEFAULT_CACHE_DIR = (
    PROJECT_ROOT / "runs" / "stage1_binary_fixed" / "large_initialization_cache"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "runs" / "stage1_binary_fixed" / "initialization_diagnostics"
)

VALID_SPLITS: tuple[str, ...] = (
    "test_n100",
    "test_n200",
    "test_n500",
    "test_n1000",
    "validation",
    "train",
)

SCALE_SPECS: tuple[tuple[str, str], ...] = (
    ("K10", "z10"),
    ("K15", "z15"),
    ("K20", "z20"),
    ("Fused", "initial_logits"),
)
SCALE_NAMES: tuple[str, ...] = tuple(name for name, _ in SCALE_SPECS)

FAMILY_ORDER: tuple[str, ...] = ("er", "ws", "ba")
DEGREE_COLUMNS: tuple[int, ...] = (2, 4, 6, 8, 12, 16)

MACRO_METRIC_KEYS: tuple[str, ...] = (
    "average_precision",
    "pr_auc",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "jaccard",
    "true_mean_degree",
    "predicted_mean_degree",
    "true_density",
    "predicted_density",
    "top_e_correct_edges",
    "top_e_precision",
    "top_e_recall",
    "top_e_f1",
    "top_e_jaccard",
    "oracle_threshold",
    "oracle_f1",
    "oracle_precision",
    "oracle_recall",
    "oracle_jaccard",
    "oracle_predicted_edges",
    "oracle_remove_only_f1",
    "oracle_add_only_f1",
)

COUNT_FIELDS: tuple[str, ...] = (
    "true_edges",
    "predicted_edges",
    "tp",
    "fp",
    "fn",
)


def _load_fixed_threshold(cache_dir: Path) -> float:
    config_path = cache_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"cache config.json not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if "validation_selected_threshold" not in config:
        raise KeyError(
            f"'validation_selected_threshold' missing from {config_path}"
        )
    return float(config["validation_selected_threshold"])


def _build_threshold_grid(fixed_threshold: float) -> np.ndarray:
    """Build 0.001..0.999 (step 0.001) grid and ensure fixed_threshold is included."""
    grid = np.round(np.arange(1, 1000, dtype=np.float64) * 0.001, 3)
    if not np.any(np.isclose(grid, fixed_threshold, rtol=0.0, atol=1.0e-12)):
        grid = np.sort(np.append(grid, fixed_threshold))
    return grid


def _evaluate_scale_on_sample(
    labels_np: np.ndarray,
    y_int: np.ndarray,
    true_edges: int,
    num_nodes: int,
    scores_f32: np.ndarray,
    fixed_threshold: float,
    threshold_grid: np.ndarray,
    metadata: dict[str, Any],
    scale_name: str,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute all per-sample diagnostic metrics and threshold-curve vectors in one sort."""
    num_pairs = int(y_int.size)
    scores_f64 = scores_f32.astype(np.float64, copy=False)

    # 1. Ranking metrics (reusing exact implementation from evaluate_small_structural.py)
    average_precision, pr_auc, roc_auc = compute_ranking_metrics(labels_np, scores_f32)

    # 2. Fixed-threshold metrics (same float32->float64 >= rule as batch_threshold_metrics)
    preds = scores_f64 >= fixed_threshold
    pred_edges = int(preds.sum())
    tp = int(np.count_nonzero(preds & (y_int == 1)))
    fp = pred_edges - tp
    fn = true_edges - tp

    precision = (tp / pred_edges) if pred_edges > 0 else 0.0
    recall = (tp / true_edges) if true_edges > 0 else 0.0
    f1_denom = 2 * tp + fp + fn
    jaccard_denom = tp + fp + fn
    f1 = (2.0 * tp / f1_denom) if f1_denom > 0 else 0.0
    jaccard = (tp / jaccard_denom) if jaccard_denom > 0 else 0.0

    true_mean_degree = (2.0 * true_edges) / float(num_nodes)
    predicted_mean_degree = (2.0 * pred_edges) / float(num_nodes)
    true_density = true_edges / float(num_pairs)
    predicted_density = pred_edges / float(num_pairs)

    # 5. Remove-only and Add-only theoretical upper bounds from fixed-threshold predictions
    remove_denom = 2 * tp + fn
    oracle_remove_only_f1 = (2.0 * tp / remove_denom) if remove_denom > 0 else 0.0
    add_denom = 2 * true_edges + fp
    oracle_add_only_f1 = (2.0 * true_edges / add_denom) if add_denom > 0 else 0.0

    # Deterministic descending sort without using labels to break ties
    # (equal scores preserve canonical upper-triangle pair order via stable mergesort).
    order = np.argsort(-scores_f64, kind="mergesort")
    s_sorted = scores_f64[order]
    y_sorted = y_int[order]
    cum_tp = np.cumsum(y_sorted, dtype=np.int64)

    # 3. Top-E F1
    if true_edges > 0:
        top_e_tp = int(cum_tp[true_edges - 1])
        top_e_precision = top_e_tp / float(true_edges)
        top_e_recall = top_e_tp / float(true_edges)
        top_e_f1 = top_e_tp / float(true_edges)
        top_e_jaccard_denom = 2 * true_edges - top_e_tp
        top_e_jaccard = (
            top_e_tp / float(top_e_jaccard_denom) if top_e_jaccard_denom > 0 else 0.0
        )
    else:
        top_e_tp = 0
        top_e_precision = 0.0
        top_e_recall = 0.0
        top_e_f1 = 0.0
        top_e_jaccard = 0.0

    # 4. Exact per-sample oracle threshold F1 (grouping identical scores together)
    if true_edges > 0:
        distinct_idx = np.flatnonzero(np.diff(s_sorted) != 0.0)
        end_idxs = np.r_[distinct_idx, num_pairs - 1]
        cand_pred = end_idxs + 1
        cand_tp = cum_tp[end_idxs]
        cand_f1 = (2.0 * cand_tp) / (cand_pred + true_edges)
        # s_sorted[end_idxs] is strictly descending; np.argmax picks the first max -> highest threshold.
        best_pos = int(np.argmax(cand_f1))
        best_end = int(end_idxs[best_pos])
        oracle_threshold = float(s_sorted[best_end])
        oracle_pred_edges = int(cand_pred[best_pos])
        best_tp = int(cand_tp[best_pos])
        oracle_f1 = float(cand_f1[best_pos])
        oracle_precision = best_tp / float(oracle_pred_edges)
        oracle_recall = best_tp / float(true_edges)
        oracle_jaccard_denom = oracle_pred_edges + true_edges - best_tp
        oracle_jaccard = (
            best_tp / float(oracle_jaccard_denom) if oracle_jaccard_denom > 0 else 0.0
        )
    else:
        oracle_threshold = 1.0
        oracle_pred_edges = 0
        oracle_f1 = 0.0
        oracle_precision = 0.0
        oracle_recall = 0.0
        oracle_jaccard = 0.0

    # 4b. Global threshold curve contribution via O(G log M) binary search on ascending view
    s_asc = s_sorted[::-1]
    first_ge = np.searchsorted(s_asc, threshold_grid, side="left")
    grid_pred = num_pairs - first_ge
    grid_tp = np.where(
        grid_pred > 0,
        cum_tp[np.maximum(grid_pred - 1, 0)],
        0,
    )
    grid_precision = np.where(
        grid_pred > 0,
        grid_tp / np.maximum(grid_pred, 1),
        0.0,
    )
    grid_recall = (
        grid_tp / float(true_edges)
        if true_edges > 0
        else np.zeros_like(threshold_grid)
    )
    grid_f1_denom = grid_pred + true_edges
    grid_f1 = np.where(
        grid_f1_denom > 0,
        (2.0 * grid_tp) / np.maximum(grid_f1_denom, 1),
        0.0,
    )
    grid_jac_denom = grid_pred + true_edges - grid_tp
    grid_jaccard = np.where(
        grid_jac_denom > 0,
        grid_tp / np.maximum(grid_jac_denom, 1),
        0.0,
    )

    record: dict[str, Any] = {
        "sample_index": int(metadata["sample_index"]),
        "graph_id": str(metadata["graph_id"]),
        "dynamics": str(metadata["dynamics"]),
        "graph_family": str(metadata["graph_family"]),
        "source_num_nodes": int(metadata["source_num_nodes"]),
        "num_nodes": num_nodes,
        "target_mean_degree": int(metadata["target_mean_degree"]),
        "pair_id": int(metadata["pair_id"]),
        "scale": scale_name,
        "fixed_threshold": fixed_threshold,
        "average_precision": average_precision,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "jaccard": jaccard,
        "true_edges": true_edges,
        "predicted_edges": pred_edges,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "true_mean_degree": true_mean_degree,
        "predicted_mean_degree": predicted_mean_degree,
        "true_density": true_density,
        "predicted_density": predicted_density,
        "top_e_correct_edges": top_e_tp,
        "top_e_precision": top_e_precision,
        "top_e_recall": top_e_recall,
        "top_e_f1": top_e_f1,
        "top_e_jaccard": top_e_jaccard,
        "oracle_threshold": oracle_threshold,
        "oracle_f1": oracle_f1,
        "oracle_precision": oracle_precision,
        "oracle_recall": oracle_recall,
        "oracle_jaccard": oracle_jaccard,
        "oracle_predicted_edges": oracle_pred_edges,
        "oracle_remove_only_f1": oracle_remove_only_f1,
        "oracle_add_only_f1": oracle_add_only_f1,
    }
    return record, grid_precision, grid_recall, grid_f1, grid_jaccard


def _aggregate_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Macro-average metrics and report both totals and means for edge/error counts."""
    summary: dict[str, Any] = {
        "sample_count": len(records),
        "roc_auc_defined_sample_count": sum(
            rec["roc_auc"] is not None for rec in records
        ),
    }
    for key in MACRO_METRIC_KEYS:
        values = [rec[key] for rec in records if rec[key] is not None]
        summary[key] = float(np.mean(values)) if values else None
    for field in COUNT_FIELDS:
        total = int(sum(int(rec[field]) for rec in records))
        summary[f"total_{field}"] = total
        summary[f"mean_{field}"] = (total / float(len(records))) if records else 0.0
    return summary


def _summarize_scale(
    records: list[dict[str, Any]],
    global_oracle: dict[str, Any],
) -> dict[str, Any]:
    dyn_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    family_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    degree_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    dyn_deg_groups: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for rec in records:
        dyn = str(rec["dynamics"])
        fam = str(rec["graph_family"])
        deg = int(rec["target_mean_degree"])
        dyn_groups[dyn].append(rec)
        family_groups[fam].append(rec)
        degree_groups[deg].append(rec)
        dyn_deg_groups[dyn][deg].append(rec)

    ordered_dynamics = [d for d in BINARY_DYNAMICS if d in dyn_groups]
    ordered_dynamics.extend(sorted(set(dyn_groups) - set(ordered_dynamics)))

    ordered_families = [f for f in FAMILY_ORDER if f in family_groups]
    ordered_families.extend(sorted(set(family_groups) - set(ordered_families)))

    ordered_degrees = sorted(degree_groups)

    return {
        "overall": _aggregate_group(records),
        "global_threshold_oracle": global_oracle,
        "by_dynamics": {
            dyn: _aggregate_group(dyn_groups[dyn]) for dyn in ordered_dynamics
        },
        "by_graph_family": {
            fam: _aggregate_group(family_groups[fam]) for fam in ordered_families
        },
        "by_target_mean_degree": {
            str(deg): _aggregate_group(degree_groups[deg]) for deg in ordered_degrees
        },
        "by_dynamics_and_target_mean_degree": {
            dyn: {
                str(deg): _aggregate_group(dyn_deg_groups[dyn][deg])
                for deg in sorted(dyn_deg_groups[dyn])
            }
            for dyn in ordered_dynamics
        },
    }


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.6f}"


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
    fixed_threshold: float,
    sample_count: int,
    scales_summary: dict[str, Any],
) -> str:
    fused = scales_summary["Fused"]
    ordered_dynamics = list(fused["by_dynamics"].keys())
    ordered_degrees = [int(d) for d in fused["by_target_mean_degree"].keys()]
    ordered_families = list(fused["by_graph_family"].keys())

    sections: list[str] = [
        f"# Stage 1 Large Binary Initialization Diagnostics ({split})",
        "",
        f"- **Split**: `{split}`",
        f"- **Samples**: `{sample_count}`",
        f"- **Fixed Threshold** (from cache `config.json`): `{fixed_threshold:.6f}`",
        "- **Note**: Top-E F1, Global Best F1, Per-sample Oracle F1, Remove-only Upper Bound, and Add-only Upper Bound all use ground-truth labels/edge counts and are **post-hoc diagnostics only** (not actual inference performance).",
        "",
        "## 统一最优阈值（事后 Oracle 诊断）",
        "",
        _markdown_table(
            [
                "Scale",
                "Global Best Threshold (Oracle)",
                "Global Best F1 (Oracle)",
                "Global Best Precision",
                "Global Best Recall",
                "Global Best Jaccard",
            ],
            [
                [
                    scale,
                    _fmt(scales_summary[scale]["global_threshold_oracle"]["global_best_threshold"]),
                    _fmt(scales_summary[scale]["global_threshold_oracle"]["global_best_f1"]),
                    _fmt(scales_summary[scale]["global_threshold_oracle"]["global_best_precision"]),
                    _fmt(scales_summary[scale]["global_threshold_oracle"]["global_best_recall"]),
                    _fmt(scales_summary[scale]["global_threshold_oracle"]["global_best_jaccard"]),
                ]
                for scale in SCALE_NAMES
            ],
        ),
        "",
        "## 表1：四种尺度总体性能对比",
        "",
        _markdown_table(
            [
                "Scale",
                "AP",
                "ROC-AUC",
                "Precision",
                "Recall",
                "Fixed F1",
                "Top-E F1",
                "Global Best F1",
                "Oracle F1",
            ],
            [
                [
                    scale,
                    _fmt(scales_summary[scale]["overall"]["average_precision"]),
                    _fmt(scales_summary[scale]["overall"]["roc_auc"]),
                    _fmt(scales_summary[scale]["overall"]["precision"]),
                    _fmt(scales_summary[scale]["overall"]["recall"]),
                    _fmt(scales_summary[scale]["overall"]["f1"]),
                    _fmt(scales_summary[scale]["overall"]["top_e_f1"]),
                    _fmt(scales_summary[scale]["global_threshold_oracle"]["global_best_f1"]),
                    _fmt(scales_summary[scale]["overall"]["oracle_f1"]),
                ]
                for scale in SCALE_NAMES
            ],
        ),
        "",
        "## 表2：融合结果在14种动力学下的性能",
        "",
        _markdown_table(
            [
                "Dynamics",
                "AP",
                "Precision",
                "Recall",
                "Fixed F1",
                "Top-E F1",
                "Oracle F1",
                "Remove-only Upper Bound",
                "Add-only Upper Bound",
            ],
            [
                [
                    dyn,
                    _fmt(fused["by_dynamics"][dyn]["average_precision"]),
                    _fmt(fused["by_dynamics"][dyn]["precision"]),
                    _fmt(fused["by_dynamics"][dyn]["recall"]),
                    _fmt(fused["by_dynamics"][dyn]["f1"]),
                    _fmt(fused["by_dynamics"][dyn]["top_e_f1"]),
                    _fmt(fused["by_dynamics"][dyn]["oracle_f1"]),
                    _fmt(fused["by_dynamics"][dyn]["oracle_remove_only_f1"]),
                    _fmt(fused["by_dynamics"][dyn]["oracle_add_only_f1"]),
                ]
                for dyn in ordered_dynamics
            ],
        ),
        "",
        "## 表3：不同尺度在14种动力学下的AP",
        "",
        _markdown_table(
            ["Dynamics", "K10", "K15", "K20", "Fused"],
            [
                [
                    dyn,
                    *(_fmt(scales_summary[scale]["by_dynamics"][dyn]["average_precision"]) for scale in SCALE_NAMES),
                ]
                for dyn in ordered_dynamics
            ],
        ),
        "",
        "## 表4：不同尺度在14种动力学下的固定阈值F1",
        "",
        _markdown_table(
            ["Dynamics", "K10", "K15", "K20", "Fused"],
            [
                [
                    dyn,
                    *(_fmt(scales_summary[scale]["by_dynamics"][dyn]["f1"]) for scale in SCALE_NAMES),
                ]
                for dyn in ordered_dynamics
            ],
        ),
        "",
        "## 表5：不同尺度在14种动力学下的Top-E F1",
        "",
        _markdown_table(
            ["Dynamics", "K10", "K15", "K20", "Fused"],
            [
                [
                    dyn,
                    *(_fmt(scales_summary[scale]["by_dynamics"][dyn]["top_e_f1"]) for scale in SCALE_NAMES),
                ]
                for dyn in ordered_dynamics
            ],
        ),
        "",
        "## 表6：不同目标平均度下的融合结果",
        "",
        _markdown_table(
            ["Degree", "AP", "Precision", "Recall", "Fixed F1", "Top-E F1", "Oracle F1"],
            [
                [
                    str(deg),
                    _fmt(fused["by_target_mean_degree"][str(deg)]["average_precision"]),
                    _fmt(fused["by_target_mean_degree"][str(deg)]["precision"]),
                    _fmt(fused["by_target_mean_degree"][str(deg)]["recall"]),
                    _fmt(fused["by_target_mean_degree"][str(deg)]["f1"]),
                    _fmt(fused["by_target_mean_degree"][str(deg)]["top_e_f1"]),
                    _fmt(fused["by_target_mean_degree"][str(deg)]["oracle_f1"]),
                ]
                for deg in ordered_degrees
            ],
        ),
        "",
        "## 表7：不同拓扑类型下的融合结果",
        "",
        _markdown_table(
            ["Family", "AP", "Precision", "Recall", "Fixed F1", "Top-E F1", "Oracle F1"],
            [
                [
                    fam,
                    _fmt(fused["by_graph_family"][fam]["average_precision"]),
                    _fmt(fused["by_graph_family"][fam]["precision"]),
                    _fmt(fused["by_graph_family"][fam]["recall"]),
                    _fmt(fused["by_graph_family"][fam]["f1"]),
                    _fmt(fused["by_graph_family"][fam]["top_e_f1"]),
                    _fmt(fused["by_graph_family"][fam]["oracle_f1"]),
                ]
                for fam in ordered_families
            ],
        ),
        "",
        "## 表8：融合结果的预测边数与错误边统计",
        "",
        _markdown_table(
            ["Dynamics", "Mean True Edges", "Mean Predicted Edges", "Mean FP", "Mean FN"],
            [
                [
                    dyn,
                    _fmt(fused["by_dynamics"][dyn]["mean_true_edges"]),
                    _fmt(fused["by_dynamics"][dyn]["mean_predicted_edges"]),
                    _fmt(fused["by_dynamics"][dyn]["mean_fp"]),
                    _fmt(fused["by_dynamics"][dyn]["mean_fn"]),
                ]
                for dyn in ordered_dynamics
            ],
        ),
        "",
        "## 表9：14种动力学在不同平均度下的F1交叉表",
        "",
        _markdown_table(
            ["Dynamics", *(f"k{deg}" for deg in DEGREE_COLUMNS)],
            [
                [
                    dyn,
                    *(
                        _fmt(
                            fused["by_dynamics_and_target_mean_degree"]
                            .get(dyn, {})
                            .get(str(deg), {})
                            .get("f1")
                        )
                        for deg in DEGREE_COLUMNS
                    ),
                ]
                for dyn in ordered_dynamics
            ],
        ),
        "",
        "## 表10：14种动力学在不同平均度下的Top-E F1交叉表",
        "",
        _markdown_table(
            ["Dynamics", *(f"k{deg}" for deg in DEGREE_COLUMNS)],
            [
                [
                    dyn,
                    *(
                        _fmt(
                            fused["by_dynamics_and_target_mean_degree"]
                            .get(dyn, {})
                            .get(str(deg), {})
                            .get("top_e_f1")
                        )
                        for deg in DEGREE_COLUMNS
                    ),
                ]
                for dyn in ordered_dynamics
            ],
        ),
        "",
    ]
    return "\n".join(sections)


def diagnose_split(
    *,
    split: str,
    data_root: Path,
    cache_dir: Path,
    output_dir: Path,
    fixed_threshold: float,
    threshold_grid: np.ndarray,
) -> dict[str, Any]:
    started = time.perf_counter()
    dataset = LargeBinaryDynamicsDataset(split=split, data_root=data_root)
    sample_count = len(dataset)
    grid_len = int(threshold_grid.size)

    records_by_scale: dict[str, list[dict[str, Any]]] = {
        scale: [] for scale in SCALE_NAMES
    }
    all_records: list[dict[str, Any]] = []

    curve_prec_sum = {scale: np.zeros(grid_len, dtype=np.float64) for scale in SCALE_NAMES}
    curve_rec_sum = {scale: np.zeros(grid_len, dtype=np.float64) for scale in SCALE_NAMES}
    curve_f1_sum = {scale: np.zeros(grid_len, dtype=np.float64) for scale in SCALE_NAMES}
    curve_jac_sum = {scale: np.zeros(grid_len, dtype=np.float64) for scale in SCALE_NAMES}

    # Cache only the active base graph's upper-triangle adjacency across its 14 dynamics.
    cached_graph_dir: str | None = None
    cached_num_nodes = 0
    cached_upper_i: torch.Tensor | None = None
    cached_upper_j: torch.Tensor | None = None
    cached_labels_np: np.ndarray | None = None
    cached_y_int: np.ndarray | None = None
    cached_true_edges = 0

    progress = tqdm(
        range(sample_count),
        desc=f"Diagnose {split}",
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

        if graph_dir != cached_graph_dir:
            adjacency = dataset.load_adjacency(sample_index)
            upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
            cached_upper_i = upper[0]
            cached_upper_j = upper[1]
            cached_labels_np = adjacency[cached_upper_i, cached_upper_j].numpy()
            cached_y_int = (cached_labels_np >= 0.5).astype(np.int64, copy=False)
            cached_true_edges = int(cached_y_int.sum())
            cached_num_nodes = num_nodes
            cached_graph_dir = graph_dir

        cache_path = cache_dir / graph_dir / f"{dynamics}.pt"
        if not cache_path.is_file():
            raise FileNotFoundError(f"missing initialization cache: {cache_path}")
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)

        assert cached_upper_i is not None
        assert cached_upper_j is not None
        assert cached_labels_np is not None
        assert cached_y_int is not None

        for scale_name, field_key in SCALE_SPECS:
            if field_key not in payload:
                raise KeyError(f"missing field {field_key!r} in {cache_path}")
            logits = payload[field_key].to(dtype=torch.float32)
            scores_f32 = torch.sigmoid(logits[cached_upper_i, cached_upper_j]).numpy()

            rec, g_prec, g_rec, g_f1, g_jac = _evaluate_scale_on_sample(
                labels_np=cached_labels_np,
                y_int=cached_y_int,
                true_edges=cached_true_edges,
                num_nodes=cached_num_nodes,
                scores_f32=scores_f32,
                fixed_threshold=fixed_threshold,
                threshold_grid=threshold_grid,
                metadata=metadata,
                scale_name=scale_name,
            )
            records_by_scale[scale_name].append(rec)
            all_records.append(rec)
            curve_prec_sum[scale_name] += g_prec
            curve_rec_sum[scale_name] += g_rec
            curve_f1_sum[scale_name] += g_f1
            curve_jac_sum[scale_name] += g_jac

        progress.set_postfix(dyn=dynamics[:8], N=num_nodes)

    scales_summary: dict[str, Any] = {}
    curve_rows: list[dict[str, Any]] = []
    denom = float(sample_count)
    for scale_name in SCALE_NAMES:
        mean_prec = curve_prec_sum[scale_name] / denom
        mean_rec = curve_rec_sum[scale_name] / denom
        mean_f1 = curve_f1_sum[scale_name] / denom
        mean_jac = curve_jac_sum[scale_name] / denom

        # Prefer higher threshold if multiple thresholds tie on maximum macro F1.
        best_idx = max(
            range(grid_len),
            key=lambda idx: (float(mean_f1[idx]), float(threshold_grid[idx])),
        )
        global_oracle = {
            "posthoc_oracle": True,
            "note": (
                "Unified threshold selected using ground-truth labels on this split; "
                "post-hoc diagnostic only."
            ),
            "global_best_threshold": float(threshold_grid[best_idx]),
            "global_best_f1": float(mean_f1[best_idx]),
            "global_best_precision": float(mean_prec[best_idx]),
            "global_best_recall": float(mean_rec[best_idx]),
            "global_best_jaccard": float(mean_jac[best_idx]),
        }
        scales_summary[scale_name] = _summarize_scale(
            records_by_scale[scale_name],
            global_oracle,
        )

        for idx in range(grid_len):
            curve_rows.append(
                {
                    "scale": scale_name,
                    "threshold": float(threshold_grid[idx]),
                    "precision": float(mean_prec[idx]),
                    "recall": float(mean_rec[idx]),
                    "f1": float(mean_f1[idx]),
                    "jaccard": float(mean_jac[idx]),
                }
            )

    elapsed_seconds = time.perf_counter() - started
    split_output_dir = output_dir / split
    split_output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "split": split,
        "data_root": str(data_root),
        "cache_dir": str(cache_dir),
        "output_dir": str(split_output_dir),
        "fixed_threshold": fixed_threshold,
        "threshold_source": str(cache_dir / "config.json"),
        "sample_count": sample_count,
        "scales_evaluated": list(SCALE_NAMES),
        "global_threshold_grid_size": grid_len,
        "elapsed_seconds": elapsed_seconds,
        "scales": scales_summary,
    }
    write_json(split_output_dir / "summary.json", summary)
    write_csv(split_output_dir / "per_sample.csv", all_records)
    write_csv(split_output_dir / "threshold_curve.csv", curve_rows)

    report_text = _build_report_markdown(
        split=split,
        fixed_threshold=fixed_threshold,
        sample_count=sample_count,
        scales_summary=scales_summary,
    )
    (split_output_dir / "report.md").write_text(report_text, encoding="utf-8")

    fused_overall = scales_summary["Fused"]["overall"]
    fused_global = scales_summary["Fused"]["global_threshold_oracle"]
    print(
        f"[DIAG] {split} | samples={sample_count} | "
        f"Fused AP={fused_overall['average_precision']:.6f} | "
        f"Fixed F1={fused_overall['f1']:.6f} (thr={fixed_threshold:.2f}) | "
        f"Top-E F1={fused_overall['top_e_f1']:.6f} | "
        f"Global Best F1={fused_global['global_best_f1']:.6f} "
        f"(thr={fused_global['global_best_threshold']:.3f}) | "
        f"Oracle F1={fused_overall['oracle_f1']:.6f} | "
        f"time={elapsed_seconds:.1f}s",
        flush=True,
    )
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-hoc diagnostics for Stage 1 large_binary multiscale initialization caches."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=VALID_SPLITS,
        default=["test_n100"],
        help="One or more large_binary splits to diagnose (default: test_n100).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    data_root = args.data_root.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    fixed_threshold = _load_fixed_threshold(cache_dir)
    threshold_grid = _build_threshold_grid(fixed_threshold)
    splits = tuple(dict.fromkeys(args.splits))

    print(
        f"[DIAG] data_root={data_root} | cache_dir={cache_dir} | "
        f"output_dir={output_dir} | fixed_threshold={fixed_threshold:.6f} | "
        f"splits={list(splits)}",
        flush=True,
    )
    for split in splits:
        diagnose_split(
            split=split,
            data_root=data_root,
            cache_dir=cache_dir,
            output_dir=output_dir,
            fixed_threshold=fixed_threshold,
            threshold_grid=threshold_grid,
        )


if __name__ == "__main__":
    main()
