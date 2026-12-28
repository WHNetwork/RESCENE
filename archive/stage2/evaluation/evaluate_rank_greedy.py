"""Formal evaluation of Rank-Guided Greedy Edge Flip on discrete dynamics networks.

For each sample:
  1. Builds a permanently frozen search_scorer from the 20 Search Set rollouts.
  2. Builds a completely separate frozen independent_scorer from the 20 Independent
     Set rollouts strictly for offline observation and overfitting diagnostics.
  3. Runs Rank-Guided Greedy Edge Flip starting from Stage-1 initial_adjacency.pt
     using ONLY search_scorer.
  4. Records step-by-step trajectory metrics (from iteration 0 to natural termination)
     via a passive callback observer and persists per-sample and grouped summaries.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

# Default to single-threaded BLAS for deterministic CPU execution; user env takes priority.
for thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(thread_variable, "1")

import numpy as np
from scipy.stats import rankdata
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loading.initialization_cache import load_initialization_cache
from data_loading.large_dynamics import LargeDiscreteDynamicsDataset
from modeling.bayesian_structural_scorer import initial_adjacency, split_query_rollouts
from modeling.rank_greedy_refiner import FLIP_GAIN_TOLERANCE, rank_greedy_edge_flip
from modeling.rank_structural_scorer import FixedRankStructuralScorer


SCORE_TIE_TOL = 1e-12
F1_TIE_TOL = 1e-12
DYNAMICS_ORDER = ("threshold", "voter", "sis", "ising")
FAMILY_ORDER = ("er", "ws", "ba")

SEARCH_HISTORY_FIELDS = [
    "iteration",
    "operation",
    "source_node",
    "target_node",
    "search_rank_score_before",
    "search_rank_score_after",
    "search_rank_gain",
    "independent_rank_score_before",
    "independent_rank_score_after",
    "independent_rank_gain",
    "edge_count",
    "mean_degree",
    "precision",
    "recall",
    "f1",
    "true_positive",
    "false_positive",
    "false_negative",
    "is_true_edge",
    "is_correct_operation",
    "cumulative_add_count",
    "cumulative_remove_count",
    "runtime_seconds",
]

PER_SAMPLE_FIELDS = [
    "sample_index",
    "relative_path",
    "graph_family",
    "target_mean_degree",
    "dynamics",
    "num_nodes",
    "true_edge_count",
    "true_mean_degree",
    "search_sufficient_evidence",
    "independent_sufficient_evidence",
    "search_valid_nodes",
    "independent_valid_nodes",
    "search_comparison_pairs",
    "independent_comparison_pairs",
    # Initial structure
    "initial_edge_count",
    "initial_mean_degree",
    "initial_precision",
    "initial_recall",
    "initial_f1",
    "initial_search_rank_score",
    "initial_independent_rank_score",
    # Final structure
    "final_edge_count",
    "final_mean_degree",
    "final_precision",
    "final_recall",
    "final_f1",
    "final_search_rank_score",
    "final_independent_rank_score",
    # Delta metrics
    "delta_f1",
    "delta_precision",
    "delta_recall",
    "delta_search_rank_score",
    "delta_independent_rank_score",
    "f1_change_direction",
    # Operation statistics
    "total_iterations",
    "total_added_edges",
    "total_removed_edges",
    "added_true_edges",
    "added_false_edges",
    "removed_true_edges",
    "removed_false_edges",
    "add_accuracy",
    "remove_accuracy",
    "overall_operation_accuracy",
    "restored_removed_edges",
    "reversed_operations",
    "unique_modified_edges",
    "net_modified_edges",
    # Search process diagnostics
    "best_observed_f1",
    "best_observed_f1_iteration",
    "best_independent_rank_score",
    "best_independent_rank_iteration",
    "f1_at_best_independent_rank",
    "final_f1_minus_best_observed_f1",
    "search_rank_f1_spearman",
    "independent_rank_f1_spearman",
    # Efficiency statistics
    "initial_scoring_seconds",
    "incremental_update_seconds",
    "total_runtime_seconds",
    "stop_reason",
]

GROUP_SUMMARY_METRICS = [
    "sample_count",
    "search_sufficient_evidence_samples",
    "independent_sufficient_evidence_samples",
    # F1 direction counts & rates
    "f1_improved_count",
    "f1_degraded_count",
    "f1_unchanged_count",
    "f1_improved_rate",
    "f1_degraded_rate",
    "f1_unchanged_rate",
    # Independent rank score direction counts
    "independent_score_improved_count",
    "independent_score_degraded_count",
    "independent_score_unchanged_count",
    # Macro structural metrics
    "mean_true_edge_count",
    "mean_initial_edge_count",
    "mean_final_edge_count",
    "mean_initial_mean_degree",
    "mean_final_mean_degree",
    "mean_initial_precision",
    "mean_final_precision",
    "mean_delta_precision",
    "mean_initial_recall",
    "mean_final_recall",
    "mean_delta_recall",
    "mean_initial_f1",
    "mean_final_f1",
    "mean_delta_f1",
    # Macro rank scores
    "mean_initial_search_rank_score",
    "mean_final_search_rank_score",
    "mean_delta_search_rank_score",
    "mean_initial_independent_rank_score",
    "mean_final_independent_rank_score",
    "mean_delta_independent_rank_score",
    # Macro search diagnostics
    "mean_best_observed_f1",
    "mean_best_observed_f1_iteration",
    "mean_best_independent_rank_score",
    "mean_best_independent_rank_iteration",
    "mean_f1_at_best_independent_rank",
    "mean_final_f1_minus_best_observed_f1",
    "mean_search_rank_f1_spearman",
    "mean_independent_rank_f1_spearman",
    # Macro operation counts & accuracies
    "mean_total_iterations",
    "mean_total_added_edges",
    "mean_total_removed_edges",
    "mean_restored_removed_edges",
    "mean_reversed_operations",
    "mean_unique_modified_edges",
    "mean_net_modified_edges",
    "macro_add_accuracy",
    "macro_remove_accuracy",
    "macro_overall_operation_accuracy",
    # Pooled operation counts & accuracies across all samples in group
    "pooled_total_ops",
    "pooled_added_edges",
    "pooled_removed_edges",
    "pooled_added_true_edges",
    "pooled_added_false_edges",
    "pooled_removed_true_edges",
    "pooled_removed_false_edges",
    "pooled_add_accuracy",
    "pooled_remove_accuracy",
    "pooled_overall_operation_accuracy",
    # Efficiency
    "mean_initial_scoring_seconds",
    "mean_incremental_update_seconds",
    "mean_total_runtime_seconds",
]


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _csv_value(value: Any) -> Any:
    return "" if value is None else value


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _fmt(value: float | None, digits: int = 4) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator > 0 else None


def _mean_or_none(values: list[float | int | None]) -> float | None:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return None
    return float(np.asarray(valid, dtype=np.float64).mean())


def _spearman_or_none(
    xs: list[float | None],
    ys: list[float | None],
) -> float | None:
    """Exact tie-adjusted Spearman rank correlation without NaN JSON hazards."""
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 2:
        return None
    x_arr = np.asarray([p[0] for p in pairs], dtype=np.float64)
    y_arr = np.asarray([p[1] for p in pairs], dtype=np.float64)
    if np.allclose(x_arr, x_arr[0], rtol=0.0, atol=1e-15) or np.allclose(
        y_arr, y_arr[0], rtol=0.0, atol=1e-15
    ):
        return None
    rx = rankdata(x_arr, method="average")
    ry = rankdata(y_arr, method="average")
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = math.sqrt(float((dx * dx).sum()) * float((dy * dy).sum()))
    if denom <= 0.0 or not math.isfinite(denom):
        return None
    corr = float((dx * dy).sum()) / denom
    if not math.isfinite(corr):
        return None
    return float(np.clip(corr, -1.0, 1.0))


def structural_metrics(truth: torch.Tensor, predicted: torch.Tensor) -> dict[str, Any]:
    """Offline Precision, Recall, F1, and confusion counts on undirected upper triangle."""
    truth_cpu = truth.detach().cpu().bool()
    pred_cpu = predicted.detach().cpu().bool()
    upper = torch.triu_indices(len(truth_cpu), len(truth_cpu), 1)
    y_true = truth_cpu[upper[0], upper[1]]
    y_pred = pred_cpu[upper[0], upper[1]]
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    true_edges = tp + fn
    pred_edges = tp + fp
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "true_edge_count": true_edges,
        "edge_count": pred_edges,
        "precision": tp / max(pred_edges, 1),
        "recall": tp / max(true_edges, 1),
        "f1": 2.0 * tp / max(true_edges + pred_edges, 1),
    }


class OfflineRankSearchObserver:
    """Passive observer recording Independent Rank Score and ground-truth metrics per step.

    Receives read-only step notifications from rank_greedy_edge_flip and returns None,
    ensuring zero feedback into candidate scoring, action selection, or stopping.
    """

    def __init__(
        self,
        true_adjacency: torch.Tensor,
        initial_adjacency: torch.Tensor,
        independent_scorer: FixedRankStructuralScorer,
        initial_search_rank_score: float | None,
    ) -> None:
        self.truth_bool = true_adjacency.detach().cpu().bool()
        self.num_nodes = int(self.truth_bool.shape[0])
        self.independent_scorer = independent_scorer
        self.ind_state = independent_scorer.prepare_state(initial_adjacency)

        init_metrics = structural_metrics(true_adjacency, initial_adjacency)
        self.tp = int(init_metrics["tp"])
        self.fp = int(init_metrics["fp"])
        self.fn = int(init_metrics["fn"])
        self.true_edges = int(init_metrics["true_edge_count"])
        self.initial_metrics = init_metrics
        self.initial_independent_rank_score = self.ind_state.graph_score

        self.added_true_edges = 0
        self.added_false_edges = 0
        self.removed_true_edges = 0
        self.removed_false_edges = 0

        init_edge_count = int(init_metrics["edge_count"])
        self.history_rows: list[dict[str, Any]] = [
            {
                "iteration": 0,
                "operation": "INITIAL",
                "source_node": None,
                "target_node": None,
                "search_rank_score_before": None,
                "search_rank_score_after": initial_search_rank_score,
                "search_rank_gain": None,
                "independent_rank_score_before": None,
                "independent_rank_score_after": self.initial_independent_rank_score,
                "independent_rank_gain": None,
                "edge_count": init_edge_count,
                "mean_degree": 2.0 * init_edge_count / float(self.num_nodes),
                "precision": init_metrics["precision"],
                "recall": init_metrics["recall"],
                "f1": init_metrics["f1"],
                "true_positive": self.tp,
                "false_positive": self.fp,
                "false_negative": self.fn,
                "is_true_edge": None,
                "is_correct_operation": None,
                "cumulative_add_count": 0,
                "cumulative_remove_count": 0,
                "runtime_seconds": 0.0,
            }
        ]

    def on_step(self, event: dict[str, Any]) -> None:
        u = int(event["source_node"])
        v = int(event["target_node"])
        delta = int(event["delta"])
        operation = str(event["operation"])

        ind_step = self.independent_scorer.apply_edge_edit_inplace(self.ind_state, u, v, delta)
        is_true_edge = bool(self.truth_bool[u, v])

        if delta == 1:
            is_correct_op = is_true_edge
            if is_true_edge:
                self.tp += 1
                self.fn -= 1
                self.added_true_edges += 1
            else:
                self.fp += 1
                self.added_false_edges += 1
        else:
            is_correct_op = not is_true_edge
            if is_true_edge:
                self.tp -= 1
                self.fn += 1
                self.removed_true_edges += 1
            else:
                self.fp -= 1
                self.removed_false_edges += 1

        pred_edges = self.tp + self.fp
        if pred_edges != int(event["edge_count"]):
            raise RuntimeError(
                f"observer edge_count mismatch at iteration {event['iteration']}: "
                f"{pred_edges} != {event['edge_count']}"
            )
        precision = self.tp / max(pred_edges, 1)
        recall = self.tp / max(self.true_edges, 1)
        f1 = 2.0 * self.tp / max(self.true_edges + pred_edges, 1)

        self.history_rows.append(
            {
                "iteration": int(event["iteration"]),
                "operation": operation,
                "source_node": u,
                "target_node": v,
                "search_rank_score_before": event["search_rank_score_before"],
                "search_rank_score_after": event["search_rank_score_after"],
                "search_rank_gain": event["search_rank_gain"],
                "independent_rank_score_before": ind_step["score_before"],
                "independent_rank_score_after": ind_step["score_after"],
                "independent_rank_gain": ind_step["rank_gain"],
                "edge_count": pred_edges,
                "mean_degree": 2.0 * pred_edges / float(self.num_nodes),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "true_positive": self.tp,
                "false_positive": self.fp,
                "false_negative": self.fn,
                "is_true_edge": is_true_edge,
                "is_correct_operation": is_correct_op,
                "cumulative_add_count": int(event["cumulative_add_count"]),
                "cumulative_remove_count": int(event["cumulative_remove_count"]),
                "runtime_seconds": float(event["runtime_seconds"]),
            }
        )


def evaluate_sample(
    dataset: LargeDiscreteDynamicsDataset,
    sample_index: int,
    bayesian_dir: Path | None,
    cache_root: Path,
    kernel_checkpoint: Path,
    initial_threshold: float | None,
    seed: int,
    edge_chunk_size: int,
) -> dict[str, Any]:
    """Execute Rank-Guided Greedy Edge Flip on one sample and compile offline diagnostics."""
    metadata = dataset.sample_metadata(sample_index)
    full_query = dataset.load_query_x(sample_index).detach().cpu()
    num_nodes = int(full_query.shape[1])

    if bayesian_dir is not None:
        prev_sample_dir = bayesian_dir / f"sample_{sample_index:04d}"
        if not prev_sample_dir.is_dir():
            raise FileNotFoundError(f"missing source sample directory: {prev_sample_dir}")

        # Read ONLY summary.json (for trajectory split indices) and initial_adjacency.pt (A0).
        prev_summary = json.loads((prev_sample_dir / "summary.json").read_text(encoding="utf-8"))
        if (
            int(prev_summary["sample_index"]) != sample_index
            or str(prev_summary["relative_path"]) != str(metadata["relative_path"])
            or str(prev_summary["dynamics"]) != str(metadata["dynamics"])
        ):
            raise ValueError(f"sample metadata mismatch in {prev_sample_dir / 'summary.json'}")

        traj_indices = prev_summary["trajectory_indices"]
        search_indices = [int(i) for i in traj_indices["search"]]
        independent_indices = [int(i) for i in traj_indices["independent"]]
        a_initial = torch.load(
            prev_sample_dir / "initial_adjacency.pt",
            map_location="cpu",
            weights_only=False,
        ).detach().cpu()
    else:
        if initial_threshold is None:
            raise ValueError("initial_threshold is required when initializing A0 from cache_root")
        cache_values = load_initialization_cache(
            cache_root,
            dataset,
            sample_index,
            kernel_checkpoint,
        )
        raw_logits = cache_values["initial_logits"].detach().cpu()
        a_initial = initial_adjacency(raw_logits, initial_threshold).detach().cpu()
        _, split_ids = split_query_rollouts(full_query, seed)
        search_indices = [int(i) for i in split_ids["search"]]
        independent_indices = [int(i) for i in split_ids["independent"]]

    if len(search_indices) != 20 or len(set(search_indices)) != 20:
        raise ValueError(f"expected 20 unique search rollout indices on sample {sample_index}")
    if len(independent_indices) != 20 or len(set(independent_indices)) != 20:
        raise ValueError(f"expected 20 unique independent rollout indices on sample {sample_index}")
    if not set(search_indices).isdisjoint(set(independent_indices)):
        raise ValueError(f"search and independent rollout indices overlap on sample {sample_index}")

    search_rollouts = full_query[torch.as_tensor(search_indices, dtype=torch.long)]
    independent_rollouts = full_query[torch.as_tensor(independent_indices, dtype=torch.long)]
    del full_query

    # Build and permanently freeze the two separate rank scorers.
    search_scorer = FixedRankStructuralScorer(search_rollouts)
    independent_scorer = FixedRankStructuralScorer(independent_rollouts)

    a_true = dataset.load_adjacency(sample_index).detach().cpu()
    if a_initial.shape != (num_nodes, num_nodes) or a_true.shape != (num_nodes, num_nodes):
        raise ValueError(
            f"adjacency shape mismatch on sample {sample_index}: "
            f"expected {(num_nodes, num_nodes)}, got init={tuple(a_initial.shape)}, true={tuple(a_true.shape)}"
        )

    initial_search_score = search_scorer.score(a_initial)
    observer = OfflineRankSearchObserver(
        true_adjacency=a_true,
        initial_adjacency=a_initial,
        independent_scorer=independent_scorer,
        initial_search_rank_score=initial_search_score,
    )

    # Run search purely driven by search_scorer starting from a_initial.
    search_result = rank_greedy_edge_flip(
        initial_adjacency=a_initial,
        search_scorer=search_scorer,
        edge_chunk_size=edge_chunk_size,
        on_step=observer.on_step,
    )

    a_final = search_result["final_adjacency"]

    # Verify incremental state consistency against fresh full-graph evaluation.
    if not np.array_equal(observer.ind_state.adjacency, a_final.numpy().astype(np.uint8)):
        raise RuntimeError(f"observer adjacency desynchronized on sample {sample_index}")
    fresh_search_final = search_scorer.score(a_final)
    if fresh_search_final is not None and (
        search_result["final_search_rank_score"] is None
        or abs(fresh_search_final - search_result["final_search_rank_score"]) > SCORE_TIE_TOL
    ):
        raise RuntimeError(f"incremental vs full search score mismatch on sample {sample_index}")
    fresh_ind_final = independent_scorer.score(a_final)
    if fresh_ind_final is not None and (
        observer.ind_state.graph_score is None
        or abs(fresh_ind_final - observer.ind_state.graph_score) > SCORE_TIE_TOL
    ):
        raise RuntimeError(f"incremental vs full independent score mismatch on sample {sample_index}")

    m_init = observer.initial_metrics
    m_final = structural_metrics(a_true, a_final)
    if (
        m_final["tp"] != observer.tp
        or m_final["fp"] != observer.fp
        or m_final["fn"] != observer.fn
    ):
        raise RuntimeError(f"incremental vs full confusion matrix mismatch on sample {sample_index}")

    init_search = search_result["initial_search_rank_score"]
    final_search = search_result["final_search_rank_score"]
    init_ind = observer.initial_independent_rank_score
    final_ind = observer.ind_state.graph_score

    delta_f1 = m_final["f1"] - m_init["f1"]
    delta_precision = m_final["precision"] - m_init["precision"]
    delta_recall = m_final["recall"] - m_init["recall"]
    delta_search = (
        final_search - init_search
        if (init_search is not None and final_search is not None)
        else None
    )
    delta_ind = (
        final_ind - init_ind
        if (init_ind is not None and final_ind is not None)
        else None
    )

    if delta_f1 > F1_TIE_TOL:
        f1_change_direction = "improved"
    elif delta_f1 < -F1_TIE_TOL:
        f1_change_direction = "degraded"
    else:
        f1_change_direction = "unchanged"

    total_iters = int(search_result["total_iterations"])
    total_added = int(search_result["total_added_edges"])
    total_removed = int(search_result["total_removed_edges"])
    added_true = observer.added_true_edges
    added_false = observer.added_false_edges
    removed_true = observer.removed_true_edges
    removed_false = observer.removed_false_edges

    add_accuracy = _safe_ratio(added_true, total_added)
    remove_accuracy = _safe_ratio(removed_false, total_removed)
    overall_op_accuracy = _safe_ratio(added_true + removed_false, total_iters)

    # Trajectory diagnostics across iterations 0..T (offline only; never alters final_adjacency).
    history_rows = observer.history_rows
    f1_series = [float(r["f1"]) for r in history_rows]
    search_series: list[float | None] = [r["search_rank_score_after"] for r in history_rows]
    ind_series: list[float | None] = [r["independent_rank_score_after"] for r in history_rows]

    best_f1_idx = int(np.argmax(np.asarray(f1_series, dtype=np.float64)))
    best_observed_f1 = float(f1_series[best_f1_idx])
    best_observed_f1_iteration = int(history_rows[best_f1_idx]["iteration"])

    if any(val is None for val in ind_series):
        best_independent_rank_score = None
        best_independent_rank_iteration = None
        f1_at_best_independent_rank = None
    else:
        ind_arr = np.asarray(ind_series, dtype=np.float64)
        best_ind_idx = int(np.argmax(ind_arr))
        best_independent_rank_score = float(ind_arr[best_ind_idx])
        best_independent_rank_iteration = int(history_rows[best_ind_idx]["iteration"])
        f1_at_best_independent_rank = float(f1_series[best_ind_idx])

    final_f1_minus_best = m_final["f1"] - best_observed_f1
    search_f1_spearman = _spearman_or_none(search_series, f1_series)
    ind_f1_spearman = _spearman_or_none(ind_series, f1_series)

    true_edge_count = int(m_init["true_edge_count"])
    sample_summary = {
        "sample_index": sample_index,
        "relative_path": str(metadata["relative_path"]),
        "graph_family": str(metadata["graph_family"]),
        "target_mean_degree": int(metadata["target_mean_degree"]),
        "dynamics": str(metadata["dynamics"]),
        "num_nodes": num_nodes,
        "true_edge_count": true_edge_count,
        "true_mean_degree": 2.0 * true_edge_count / float(num_nodes),
        "trajectory_indices": {
            "search": search_indices,
            "independent": independent_indices,
        },
        "search_sufficient_evidence": search_scorer.has_sufficient_evidence,
        "independent_sufficient_evidence": independent_scorer.has_sufficient_evidence,
        "search_evidence": search_scorer.evidence_summary(),
        "independent_evidence": independent_scorer.evidence_summary(),
        "search_valid_nodes": search_scorer.num_valid_nodes,
        "independent_valid_nodes": independent_scorer.num_valid_nodes,
        "search_comparison_pairs": search_scorer.total_comparison_pairs,
        "independent_comparison_pairs": independent_scorer.total_comparison_pairs,
        # Initial structure
        "initial_edge_count": int(search_result["initial_edge_count"]),
        "initial_mean_degree": float(search_result["initial_mean_degree"]),
        "initial_precision": m_init["precision"],
        "initial_recall": m_init["recall"],
        "initial_f1": m_init["f1"],
        "initial_search_rank_score": init_search,
        "initial_independent_rank_score": init_ind,
        # Final structure (strictly at natural search termination)
        "final_edge_count": int(search_result["final_edge_count"]),
        "final_mean_degree": float(search_result["final_mean_degree"]),
        "final_precision": m_final["precision"],
        "final_recall": m_final["recall"],
        "final_f1": m_final["f1"],
        "final_search_rank_score": final_search,
        "final_independent_rank_score": final_ind,
        # Delta metrics
        "delta_f1": delta_f1,
        "delta_precision": delta_precision,
        "delta_recall": delta_recall,
        "delta_search_rank_score": delta_search,
        "delta_independent_rank_score": delta_ind,
        "f1_change_direction": f1_change_direction,
        # Operation statistics
        "total_iterations": total_iters,
        "total_added_edges": total_added,
        "total_removed_edges": total_removed,
        "added_true_edges": added_true,
        "added_false_edges": added_false,
        "removed_true_edges": removed_true,
        "removed_false_edges": removed_false,
        "add_accuracy": add_accuracy,
        "remove_accuracy": remove_accuracy,
        "overall_operation_accuracy": overall_op_accuracy,
        "restored_removed_edges": int(search_result["restored_removed_edges"]),
        "reversed_operations": int(search_result["reversed_operations"]),
        "unique_modified_edges": int(search_result["unique_modified_edges"]),
        "net_modified_edges": int(search_result["net_modified_edges"]),
        # Search process diagnostics
        "best_observed_f1": best_observed_f1,
        "best_observed_f1_iteration": best_observed_f1_iteration,
        "best_independent_rank_score": best_independent_rank_score,
        "best_independent_rank_iteration": best_independent_rank_iteration,
        "f1_at_best_independent_rank": f1_at_best_independent_rank,
        "final_f1_minus_best_observed_f1": final_f1_minus_best,
        "search_rank_f1_spearman": search_f1_spearman,
        "independent_rank_f1_spearman": ind_f1_spearman,
        # Efficiency statistics
        "initial_scoring_seconds": float(search_result["initial_scoring_seconds"]),
        "incremental_update_seconds": float(search_result["incremental_update_seconds"]),
        "total_runtime_seconds": float(search_result["total_runtime_seconds"]),
        "stop_reason": str(search_result["stop_reason"]),
    }

    return {
        "summary": sample_summary,
        "initial_adjacency": search_result["initial_adjacency"],
        "final_adjacency": a_final,
        "search_history": history_rows,
    }


def aggregate_group(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute sample-level macro averages, F1 direction counts, and pooled operation accuracies."""
    n = len(samples)
    f1_improved = sum(1 for s in samples if s["f1_change_direction"] == "improved")
    f1_degraded = sum(1 for s in samples if s["f1_change_direction"] == "degraded")
    f1_unchanged = sum(1 for s in samples if s["f1_change_direction"] == "unchanged")

    ind_improved = sum(
        1
        for s in samples
        if s["delta_independent_rank_score"] is not None
        and s["delta_independent_rank_score"] > SCORE_TIE_TOL
    )
    ind_degraded = sum(
        1
        for s in samples
        if s["delta_independent_rank_score"] is not None
        and s["delta_independent_rank_score"] < -SCORE_TIE_TOL
    )
    ind_unchanged = sum(
        1
        for s in samples
        if s["delta_independent_rank_score"] is not None
        and abs(s["delta_independent_rank_score"]) <= SCORE_TIE_TOL
    )

    pooled_total_ops = sum(int(s["total_iterations"]) for s in samples)
    pooled_added = sum(int(s["total_added_edges"]) for s in samples)
    pooled_removed = sum(int(s["total_removed_edges"]) for s in samples)
    pooled_added_true = sum(int(s["added_true_edges"]) for s in samples)
    pooled_added_false = sum(int(s["added_false_edges"]) for s in samples)
    pooled_removed_true = sum(int(s["removed_true_edges"]) for s in samples)
    pooled_removed_false = sum(int(s["removed_false_edges"]) for s in samples)

    return {
        "sample_count": n,
        "search_sufficient_evidence_samples": sum(
            1 for s in samples if s["search_sufficient_evidence"]
        ),
        "independent_sufficient_evidence_samples": sum(
            1 for s in samples if s["independent_sufficient_evidence"]
        ),
        "f1_improved_count": f1_improved,
        "f1_degraded_count": f1_degraded,
        "f1_unchanged_count": f1_unchanged,
        "f1_improved_rate": _safe_ratio(f1_improved, n),
        "f1_degraded_rate": _safe_ratio(f1_degraded, n),
        "f1_unchanged_rate": _safe_ratio(f1_unchanged, n),
        "independent_score_improved_count": ind_improved,
        "independent_score_degraded_count": ind_degraded,
        "independent_score_unchanged_count": ind_unchanged,
        "mean_true_edge_count": _mean_or_none([s["true_edge_count"] for s in samples]),
        "mean_initial_edge_count": _mean_or_none([s["initial_edge_count"] for s in samples]),
        "mean_final_edge_count": _mean_or_none([s["final_edge_count"] for s in samples]),
        "mean_initial_mean_degree": _mean_or_none([s["initial_mean_degree"] for s in samples]),
        "mean_final_mean_degree": _mean_or_none([s["final_mean_degree"] for s in samples]),
        "mean_initial_precision": _mean_or_none([s["initial_precision"] for s in samples]),
        "mean_final_precision": _mean_or_none([s["final_precision"] for s in samples]),
        "mean_delta_precision": _mean_or_none([s["delta_precision"] for s in samples]),
        "mean_initial_recall": _mean_or_none([s["initial_recall"] for s in samples]),
        "mean_final_recall": _mean_or_none([s["final_recall"] for s in samples]),
        "mean_delta_recall": _mean_or_none([s["delta_recall"] for s in samples]),
        "mean_initial_f1": _mean_or_none([s["initial_f1"] for s in samples]),
        "mean_final_f1": _mean_or_none([s["final_f1"] for s in samples]),
        "mean_delta_f1": _mean_or_none([s["delta_f1"] for s in samples]),
        "mean_initial_search_rank_score": _mean_or_none(
            [s["initial_search_rank_score"] for s in samples]
        ),
        "mean_final_search_rank_score": _mean_or_none(
            [s["final_search_rank_score"] for s in samples]
        ),
        "mean_delta_search_rank_score": _mean_or_none(
            [s["delta_search_rank_score"] for s in samples]
        ),
        "mean_initial_independent_rank_score": _mean_or_none(
            [s["initial_independent_rank_score"] for s in samples]
        ),
        "mean_final_independent_rank_score": _mean_or_none(
            [s["final_independent_rank_score"] for s in samples]
        ),
        "mean_delta_independent_rank_score": _mean_or_none(
            [s["delta_independent_rank_score"] for s in samples]
        ),
        "mean_best_observed_f1": _mean_or_none([s["best_observed_f1"] for s in samples]),
        "mean_best_observed_f1_iteration": _mean_or_none(
            [s["best_observed_f1_iteration"] for s in samples]
        ),
        "mean_best_independent_rank_score": _mean_or_none(
            [s["best_independent_rank_score"] for s in samples]
        ),
        "mean_best_independent_rank_iteration": _mean_or_none(
            [s["best_independent_rank_iteration"] for s in samples]
        ),
        "mean_f1_at_best_independent_rank": _mean_or_none(
            [s["f1_at_best_independent_rank"] for s in samples]
        ),
        "mean_final_f1_minus_best_observed_f1": _mean_or_none(
            [s["final_f1_minus_best_observed_f1"] for s in samples]
        ),
        "mean_search_rank_f1_spearman": _mean_or_none(
            [s["search_rank_f1_spearman"] for s in samples]
        ),
        "mean_independent_rank_f1_spearman": _mean_or_none(
            [s["independent_rank_f1_spearman"] for s in samples]
        ),
        "mean_total_iterations": _mean_or_none([s["total_iterations"] for s in samples]),
        "mean_total_added_edges": _mean_or_none([s["total_added_edges"] for s in samples]),
        "mean_total_removed_edges": _mean_or_none([s["total_removed_edges"] for s in samples]),
        "mean_restored_removed_edges": _mean_or_none(
            [s["restored_removed_edges"] for s in samples]
        ),
        "mean_reversed_operations": _mean_or_none([s["reversed_operations"] for s in samples]),
        "mean_unique_modified_edges": _mean_or_none([s["unique_modified_edges"] for s in samples]),
        "mean_net_modified_edges": _mean_or_none([s["net_modified_edges"] for s in samples]),
        "macro_add_accuracy": _mean_or_none([s["add_accuracy"] for s in samples]),
        "macro_remove_accuracy": _mean_or_none([s["remove_accuracy"] for s in samples]),
        "macro_overall_operation_accuracy": _mean_or_none(
            [s["overall_operation_accuracy"] for s in samples]
        ),
        "pooled_total_ops": pooled_total_ops,
        "pooled_added_edges": pooled_added,
        "pooled_removed_edges": pooled_removed,
        "pooled_added_true_edges": pooled_added_true,
        "pooled_added_false_edges": pooled_added_false,
        "pooled_removed_true_edges": pooled_removed_true,
        "pooled_removed_false_edges": pooled_removed_false,
        "pooled_add_accuracy": _safe_ratio(pooled_added_true, pooled_added),
        "pooled_remove_accuracy": _safe_ratio(pooled_removed_false, pooled_removed),
        "pooled_overall_operation_accuracy": _safe_ratio(
            pooled_added_true + pooled_removed_false,
            pooled_total_ops,
        ),
        "mean_initial_scoring_seconds": _mean_or_none(
            [s["initial_scoring_seconds"] for s in samples]
        ),
        "mean_incremental_update_seconds": _mean_or_none(
            [s["incremental_update_seconds"] for s in samples]
        ),
        "mean_total_runtime_seconds": _mean_or_none([s["total_runtime_seconds"] for s in samples]),
    }


def _group_sort_key(group_keys: tuple[str, ...], values: tuple[Any, ...]) -> tuple[Any, ...]:
    parts = []
    for key, value in zip(group_keys, values):
        if key == "dynamics":
            parts.append(DYNAMICS_ORDER.index(value) if value in DYNAMICS_ORDER else len(DYNAMICS_ORDER))
        elif key == "graph_family":
            parts.append(FAMILY_ORDER.index(value) if value in FAMILY_ORDER else len(FAMILY_ORDER))
        elif key == "target_mean_degree":
            parts.append(int(value))
        else:
            parts.append(str(value))
    return tuple(parts)


def write_all_summaries(
    output_dir: Path,
    completed_samples: list[dict[str, Any]],
    total_requested_samples: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Refresh summary.json and all four grouped CSV summary tables."""
    overall = aggregate_group(completed_samples)

    grouping_specs = (
        ("by_dynamics", ("dynamics",), "summary_by_dynamics.csv"),
        ("by_graph_family", ("graph_family",), "summary_by_graph_family.csv"),
        ("by_mean_degree", ("target_mean_degree",), "summary_by_mean_degree.csv"),
        ("by_dynamics_degree", ("dynamics", "target_mean_degree"), "summary_by_dynamics_degree.csv"),
    )

    grouped_json: dict[str, list[dict[str, Any]]] = {}
    for section_name, group_keys, csv_filename in grouping_specs:
        buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for sample in completed_samples:
            key = tuple(sample[k] for k in group_keys)
            buckets.setdefault(key, []).append(sample)

        rows: list[dict[str, Any]] = []
        for key_vals in sorted(buckets, key=lambda vals: _group_sort_key(group_keys, vals)):
            key_dict = dict(zip(group_keys, key_vals))
            agg = aggregate_group(buckets[key_vals])
            rows.append({**key_dict, **agg})

        grouped_json[section_name] = rows
        _write_csv(
            output_dir / csv_filename,
            [*group_keys, *GROUP_SUMMARY_METRICS],
            rows,
        )

    summary_payload = {
        "completed_samples": len(completed_samples),
        "total_requested_samples": total_requested_samples,
        "completed_all_samples": len(completed_samples) == total_requested_samples,
        "flip_gain_tolerance": FLIP_GAIN_TOLERANCE,
        "overall": overall,
        **grouped_json,
        "elapsed_seconds": elapsed_seconds,
        "samples": completed_samples,
    }
    write_json(output_dir / "summary.json", summary_payload)
    return summary_payload


def save_sample_outputs(sample_dir: Path, sample_result: dict[str, Any]) -> None:
    sample_dir.mkdir(parents=True, exist_ok=False)
    torch.save(sample_result["initial_adjacency"], sample_dir / "initial_adjacency.pt")
    torch.save(sample_result["final_adjacency"], sample_dir / "final_adjacency.pt")
    _write_csv(
        sample_dir / "search_history.csv",
        SEARCH_HISTORY_FIELDS,
        sample_result["search_history"],
    )
    write_json(sample_dir / "summary.json", sample_result["summary"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Relative paths are resolved from the RESCENE repository root.",
    )
    parser.add_argument(
        "--split",
        default="test_n100",
        choices=("train", "validation", "test_n100", "test_n200", "test_n500", "test_n1000"),
    )
    parser.add_argument(
        "--dynamics",
        default="all",
        choices=("threshold", "voter", "sis", "ising", "all"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--edge-chunk-size",
        type=int,
        default=256,
        help="Batch chunk size for vectorized single-node perturbation histograms",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation/data/large_discrete",
    )
    parser.add_argument(
        "--bayesian-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory providing pre-saved Stage-1 initial_adjacency.pt and "
            "trajectory_indices in summary.json (auto-used on test_n100 if present; "
            "otherwise A0 and seed=42 splits are loaded directly from --cache-root)."
        ),
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=PROJECT_ROOT / "runs/large_alternating_refinement/initialization_cache_20261226-150224-876543",
        help="Stage-1 initialization cache root used when --bayesian-dir is omitted (e.g. test_n200..test_n1000)",
    )
    parser.add_argument(
        "--kernel-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "runs/small_structural_obs1000_20261010-141518-408322/best.pt",
    )
    parser.add_argument(
        "--threshold-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "runs/large_discrete_prior_20261014-091144-202633/best.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "runs/rank_greedy_flip_n100_all144",
    )
    args = parser.parse_args(argv)

    if args.seed < 0:
        parser.error("--seed must be a nonnegative integer")
    if args.edge_chunk_size < 1:
        parser.error("--edge-chunk-size must be >= 1")
    for name in ("data_root", "cache_root", "kernel_checkpoint", "threshold_checkpoint", "output"):
        path = getattr(args, name).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        setattr(args, name, path.resolve())
    if args.bayesian_dir is not None:
        b_path = args.bayesian_dir.expanduser()
        if not b_path.is_absolute():
            b_path = PROJECT_ROOT / b_path
        args.bayesian_dir = b_path.resolve()
    elif args.split == "test_n100":
        default_n100_bayesian = (
            PROJECT_ROOT / "runs/bayesian_structural_refinement_n100_all144"
        ).resolve()
        if default_n100_bayesian.is_dir():
            args.bayesian_dir = default_n100_bayesian
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    started = time.perf_counter()

    initial_threshold: float | None = None
    if args.bayesian_dir is not None:
        if not args.bayesian_dir.is_dir():
            raise FileNotFoundError(
                f"Source directory for A0 and trajectory splits not found: {args.bayesian_dir}"
            )
    else:
        if not args.cache_root.is_dir():
            raise FileNotFoundError(
                f"Stage-1 initialization cache directory not found: {args.cache_root}"
            )
        threshold_payload = torch.load(
            args.threshold_checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        initial_threshold = float(
            threshold_payload["configuration"]["validation_initial_threshold"]
        )

    dataset = LargeDiscreteDynamicsDataset(args.split, args.data_root)
    indices = [
        index
        for index in range(len(dataset))
        if args.dynamics == "all" or dataset.sample_metadata(index)["dynamics"] == args.dynamics
    ]
    if not indices:
        raise ValueError("no samples matched the requested --split and --dynamics")

    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=False)

    init_source_desc = (
        f"{args.bayesian_dir}/sample_XXXX/initial_adjacency.pt"
        if args.bayesian_dir is not None
        else f"{args.cache_root} (threshold={initial_threshold} from {args.threshold_checkpoint})"
    )
    split_source_desc = (
        f"{args.bayesian_dir}/sample_XXXX/summary.json[trajectory_indices]"
        if args.bayesian_dir is not None
        else f"split_query_rollouts(seed={args.seed}) 40/20/20/20"
    )

    configuration = {
        "script": "evaluation/evaluate_rank_greedy.py",
        "algorithm": "Rank-Guided Greedy Edge Flip",
        "scorer": "FixedRankStructuralScorer",
        "objective": "maximize S(A) = FixedRankStructuralScorer(search_rollouts).score(A)",
        "flip_gain_tolerance": FLIP_GAIN_TOLERANCE,
        "tie_breaking": "lexicographical order of undirected pair (u, v) with u < v",
        "candidate_space": "all N * (N - 1) / 2 undirected node pairs at every iteration",
        "incremental_cache": "recompute at most 2N - 3 incident candidate pairs per accepted flip",
        "principles": {
            "frozen_search_scorer": True,
            "frozen_independent_observer_scorer": True,
            "uses_ground_truth_in_search": False,
            "uses_true_edge_count_or_degree": False,
            "uses_dynamics_equation_or_label": False,
            "uses_bayesian_prior_or_platt_scaling": False,
            "uses_initial_logits_as_weights": False,
            "uses_regularization_or_sparsity_penalty": False,
            "uses_independent_set_for_stopping_or_rollback": False,
        },
        "data_split": {
            "source": split_source_desc,
            "search_rollouts": 20,
            "independent_rollouts": 20,
            "unused_splits": ["fit", "selection"],
        },
        "initial_graph_source": init_source_desc,
        "initial_threshold": initial_threshold,
        "arguments": {
            name: str(value) if isinstance(value, Path) else value
            for name, value in vars(args).items()
        },
        "sample_count": len(indices),
        "sample_indices": indices,
        "output_dir": str(output_dir),
    }
    write_json(output_dir / "configuration.json", configuration)

    print(f"[RANK-FLIP] Repository root: {PROJECT_ROOT}", flush=True)
    print(f"[RANK-FLIP] Data root: {args.data_root}", flush=True)
    print(f"[RANK-FLIP] A0 source: {init_source_desc}", flush=True)
    print(
        f"[RANK-FLIP] Split={args.split} Dynamics={args.dynamics} Samples={len(indices)} seed={args.seed}",
        flush=True,
    )
    print(f"[RANK-FLIP] Output dir: {output_dir}", flush=True)

    per_sample_path = output_dir / "per_sample.csv"
    with per_sample_path.open("w", encoding="utf-8", newline="") as handle:
        csv.DictWriter(handle, fieldnames=PER_SAMPLE_FIELDS).writeheader()

    completed_samples: list[dict[str, Any]] = []
    progress_bar = tqdm(indices, desc="[RANK GREEDY FLIP]", unit="sample", dynamic_ncols=True)

    for sample_index in progress_bar:
        sample_result = evaluate_sample(
            dataset=dataset,
            sample_index=sample_index,
            bayesian_dir=args.bayesian_dir,
            cache_root=args.cache_root,
            kernel_checkpoint=args.kernel_checkpoint,
            initial_threshold=initial_threshold,
            seed=args.seed,
            edge_chunk_size=args.edge_chunk_size,
        )
        sample_summary = sample_result["summary"]
        completed_samples.append(sample_summary)

        save_sample_outputs(output_dir / f"sample_{sample_index:04d}", sample_result)
        with per_sample_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=PER_SAMPLE_FIELDS)
            writer.writerow({key: _csv_value(sample_summary.get(key)) for key in PER_SAMPLE_FIELDS})
            handle.flush()

        summary_payload = write_all_summaries(
            output_dir=output_dir,
            completed_samples=completed_samples,
            total_requested_samples=len(indices),
            elapsed_seconds=time.perf_counter() - started,
        )

        progress_bar.set_postfix(
            {
                "dyn": sample_summary["dynamics"],
                "steps": sample_summary["total_iterations"],
                "F1": f"{sample_summary['initial_f1']:.4f}->{sample_summary['final_f1']:.4f}",
                "dF1": f"{sample_summary['delta_f1']:+.4f}",
            },
            refresh=False,
        )
        tqdm.write(
            f"sample={sample_index:03d} dyn={sample_summary['dynamics']:<9s} "
            f"fam={sample_summary['graph_family']:<2s} k={sample_summary['target_mean_degree']:>2d} "
            f"N={sample_summary['num_nodes']:>3d} | "
            f"steps={sample_summary['total_iterations']:>4d} "
            f"(+{sample_summary['total_added_edges']}/-{sample_summary['total_removed_edges']}) | "
            f"S_srch={_fmt(sample_summary['initial_search_rank_score'])}->"
            f"{_fmt(sample_summary['final_search_rank_score'])} | "
            f"S_ind={_fmt(sample_summary['initial_independent_rank_score'])}->"
            f"{_fmt(sample_summary['final_independent_rank_score'])} | "
            f"F1={sample_summary['initial_f1']:.4f}->{sample_summary['final_f1']:.4f} "
            f"({sample_summary['delta_f1']:+.4f}, best={sample_summary['best_observed_f1']:.4f}@{sample_summary['best_observed_f1_iteration']}) | "
            f"op_acc={_fmt(sample_summary['overall_operation_accuracy'], 3)} "
            f"({sample_summary['total_runtime_seconds']:.3f}s)"
        )

    ov = summary_payload["overall"]
    print(f"\n[RANK-FLIP] Overall Summary ({ov['sample_count']} samples):", flush=True)
    print(
        f"  F1: {ov['mean_initial_f1']:.4f} -> {ov['mean_final_f1']:.4f} "
        f"(delta={ov['mean_delta_f1']:+.4f}, best_obs={ov['mean_best_observed_f1']:.4f}, "
        f"f1@best_ind={_fmt(ov['mean_f1_at_best_independent_rank'], 4)}) | "
        f"improved={ov['f1_improved_count']} degraded={ov['f1_degraded_count']} unchanged={ov['f1_unchanged_count']}",
        flush=True,
    )
    print(
        f"  Precision: {ov['mean_initial_precision']:.4f} -> {ov['mean_final_precision']:.4f} "
        f"({ov['mean_delta_precision']:+.4f}) | "
        f"Recall: {ov['mean_initial_recall']:.4f} -> {ov['mean_final_recall']:.4f} "
        f"({ov['mean_delta_recall']:+.4f}) | "
        f"Edges: {ov['mean_initial_edge_count']:.1f} -> {ov['mean_final_edge_count']:.1f}",
        flush=True,
    )
    print(
        f"  Search Score: {_fmt(ov['mean_initial_search_rank_score'], 4)} -> "
        f"{_fmt(ov['mean_final_search_rank_score'], 4)} "
        f"({_fmt(ov['mean_delta_search_rank_score'], 4)}) | "
        f"Independent Score: {_fmt(ov['mean_initial_independent_rank_score'], 4)} -> "
        f"{_fmt(ov['mean_final_independent_rank_score'], 4)} "
        f"({_fmt(ov['mean_delta_independent_rank_score'], 4)})",
        flush=True,
    )
    print(
        f"  Operations (pooled={ov['pooled_total_ops']}, mean_steps={ov['mean_total_iterations']:.1f}): "
        f"pooled_acc={_fmt(ov['pooled_overall_operation_accuracy'], 4)} "
        f"(add={_fmt(ov['pooled_add_accuracy'], 4)}, rem={_fmt(ov['pooled_remove_accuracy'], 4)}) | "
        f"macro_acc={_fmt(ov['macro_overall_operation_accuracy'], 4)}",
        flush=True,
    )
    print(
        f"[RANK-FLIP] Finished in {summary_payload['elapsed_seconds']:.2f}s. Outputs: {output_dir.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
