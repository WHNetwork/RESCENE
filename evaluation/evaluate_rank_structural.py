"""Formal evaluation of FixedRankStructuralScorer on N100 discrete dynamics benchmarks.

Evaluates three capabilities without re-running search, training, or calibration:
  1. Experiment 1 (Structural Identification): S_true vs S_initial, S_remove, S_final.
  2. Experiment 2 (Imperfect Candidate Selection): A_initial vs A_final blind selection.
  3. Experiment 3 (Single-Edge Edit Judgment): Exact incremental replay of saved
     removal_history.csv and addition_history.csv trajectories.

For each sample, the frozen rank scorer is constructed exclusively from the 20
held-out Independent Set rollouts (trajectory_indices.independent) that never
participated in candidate generation.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

# Default to single-threaded BLAS for clean CPU execution; user environment takes priority.
for thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(thread_variable, "1")

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loading.large_dynamics import LargeDiscreteDynamicsDataset
from modeling.rank_structural_scorer import FixedRankStructuralScorer


SCORE_TIE_TOL = 1e-12
F1_TIE_TOL = 1e-12
DYNAMICS_ORDER = ("threshold", "voter", "sis", "ising")
FAMILY_ORDER = ("er", "ws", "ba")

OPERATION_HISTORY_FIELDS = [
    "global_step",
    "stage_iteration",
    "operation",
    "edge",
    "is_true_edge",
    "is_correct_operation",
    "score_before",
    "score_after",
    "rank_gain",
    "gain_sign",
    "judgment_correct",
    "edge_count_after",
    "bayesian_total_gain",
]

PER_SAMPLE_FIELDS = [
    "sample_index",
    "relative_path",
    "graph_family",
    "target_mean_degree",
    "dynamics",
    "num_nodes",
    "true_edge_count",
    "sufficient_evidence",
    "num_valid_nodes",
    "num_skipped_nodes",
    "total_comparison_pairs",
    "s_true",
    "s_initial",
    "s_remove",
    "s_final",
    "s_selected",
    "true_vs_initial_outcome",
    "true_vs_remove_outcome",
    "true_vs_final_outcome",
    "true_rank_first_outcome",
    "selected_source",
    "initial_edge_count",
    "remove_edge_count",
    "final_edge_count",
    "selected_edge_count",
    "initial_precision",
    "final_precision",
    "selected_precision",
    "initial_recall",
    "final_recall",
    "selected_recall",
    "initial_f1",
    "remove_f1",
    "final_f1",
    "selected_f1",
    "oracle_f1",
    "delta_selected_vs_initial_f1",
    "f1_relation_final_vs_initial",
    "neither_initial_nor_final_is_true",
    "selection_matches_oracle_when_f1_diff",
    "replayed_total_ops",
    "replayed_remove_ops",
    "replayed_add_ops",
    "replayed_correct_ops",
    "replayed_incorrect_ops",
    "replayed_zero_gain_count",
    "sample_correct_ops_positive_gain_rate",
    "sample_incorrect_ops_negative_gain_rate",
    "sample_positive_gain_actual_correct_rate",
    "sample_negative_gain_actual_incorrect_rate",
    "sample_remove_judgment_accuracy",
    "sample_add_judgment_accuracy",
    "sample_overall_judgment_accuracy",
    "runtime_seconds",
]

GROUP_SUMMARY_METRICS = [
    "sample_count",
    "sufficient_evidence_samples",
    "mean_num_valid_nodes",
    "mean_total_comparison_pairs",
    "mean_s_true",
    "mean_s_initial",
    "mean_s_remove",
    "mean_s_final",
    "mean_s_selected",
    # Experiment 1
    "true_gt_initial_identical_count",
    "true_gt_initial_effective_count",
    "true_gt_initial_tie_count",
    "true_gt_initial_accuracy",
    "true_gt_remove_identical_count",
    "true_gt_remove_effective_count",
    "true_gt_remove_tie_count",
    "true_gt_remove_accuracy",
    "true_gt_final_identical_count",
    "true_gt_final_effective_count",
    "true_gt_final_tie_count",
    "true_gt_final_accuracy",
    "true_rank1_identical_count",
    "true_rank1_effective_count",
    "true_rank1_tie_count",
    "true_rank1_accuracy",
    # Experiment 2
    "mean_initial_edge_count",
    "mean_final_edge_count",
    "mean_selected_edge_count",
    "mean_initial_precision",
    "mean_final_precision",
    "mean_selected_precision",
    "mean_initial_recall",
    "mean_final_recall",
    "mean_selected_recall",
    "mean_initial_f1",
    "mean_final_f1",
    "mean_selected_f1",
    "mean_oracle_f1",
    "f1_diff_sample_count",
    "f1_diff_selection_accuracy",
    "both_imperfect_sample_count",
    "both_imperfect_f1_diff_count",
    "both_imperfect_selection_accuracy",
    "both_imperfect_optimal_f1_rate",
    "beneficial_refinement_count",
    "beneficial_refinement_accept_rate",
    "harmful_refinement_count",
    "harmful_refinement_reject_rate",
    # Experiment 3 (pooled operation counts and rates within group)
    "total_replayed_ops",
    "remove_replayed_ops",
    "add_replayed_ops",
    "zero_gain_ops_count",
    "correct_ops_positive_gain_rate",
    "incorrect_ops_negative_gain_rate",
    "positive_gain_actual_correct_rate",
    "negative_gain_actual_incorrect_rate",
    "remove_judgment_accuracy",
    "add_judgment_accuracy",
    "overall_judgment_accuracy",
]

STRUCTURAL_COMPARISON_FIELDS = [
    "grouping",
    "group_key",
    "dynamics",
    "graph_family",
    "target_mean_degree",
    "sample_count",
    "sufficient_evidence_samples",
    "mean_s_true",
    "mean_s_initial",
    "mean_s_remove",
    "mean_s_final",
    "true_gt_initial_identical_count",
    "true_gt_initial_effective_count",
    "true_gt_initial_win_count",
    "true_gt_initial_tie_count",
    "true_gt_initial_loss_count",
    "true_gt_initial_accuracy",
    "true_gt_remove_identical_count",
    "true_gt_remove_effective_count",
    "true_gt_remove_win_count",
    "true_gt_remove_tie_count",
    "true_gt_remove_loss_count",
    "true_gt_remove_accuracy",
    "true_gt_final_identical_count",
    "true_gt_final_effective_count",
    "true_gt_final_win_count",
    "true_gt_final_tie_count",
    "true_gt_final_loss_count",
    "true_gt_final_accuracy",
    "true_rank1_identical_count",
    "true_rank1_effective_count",
    "true_rank1_win_count",
    "true_rank1_tie_count",
    "true_rank1_loss_count",
    "true_rank1_accuracy",
    "mean_initial_f1",
    "mean_final_f1",
    "mean_selected_f1",
    "mean_oracle_f1",
    "mean_initial_precision",
    "mean_final_precision",
    "mean_selected_precision",
    "mean_initial_recall",
    "mean_final_recall",
    "mean_selected_recall",
    "mean_initial_edge_count",
    "mean_final_edge_count",
    "mean_selected_edge_count",
    "f1_diff_sample_count",
    "f1_diff_selection_accuracy",
    "both_imperfect_sample_count",
    "both_imperfect_f1_diff_count",
    "both_imperfect_selection_accuracy",
    "both_imperfect_optimal_f1_rate",
    "beneficial_refinement_count",
    "beneficial_refinement_accept_rate",
    "harmful_refinement_count",
    "harmful_refinement_reject_rate",
]

EDGE_OPERATION_SUMMARY_FIELDS = [
    "grouping",
    "group_key",
    "dynamics",
    "graph_family",
    "target_mean_degree",
    "sample_count",
    "total_ops",
    "remove_ops",
    "add_ops",
    "correct_ops",
    "incorrect_ops",
    "positive_gain_ops",
    "negative_gain_ops",
    "zero_gain_ops_count",
    "correct_ops_with_positive_gain",
    "incorrect_ops_with_negative_gain",
    "correct_ops_positive_gain_rate",
    "incorrect_ops_negative_gain_rate",
    "positive_gain_actual_correct_rate",
    "negative_gain_actual_incorrect_rate",
    "remove_correct_judgments",
    "remove_judgment_accuracy",
    "add_correct_judgments",
    "add_judgment_accuracy",
    "total_correct_judgments",
    "overall_judgment_accuracy",
    "macro_remove_judgment_accuracy",
    "macro_add_judgment_accuracy",
    "macro_overall_judgment_accuracy",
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


def structural_metrics(truth: torch.Tensor, predicted: torch.Tensor) -> dict[str, Any]:
    """Offline Precision, Recall, F1, and edge count on the undirected upper triangle."""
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


def _compare_true_vs_candidate(
    a_true: torch.Tensor,
    a_cand: torch.Tensor,
    s_true: float | None,
    s_cand: float | None,
) -> str:
    if s_true is None or s_cand is None:
        return "insufficient_evidence"
    if bool(torch.equal(a_true.bool(), a_cand.bool())):
        return "identical_structure"
    diff = s_true - s_cand
    if diff > SCORE_TIE_TOL:
        return "true_win"
    if abs(diff) <= SCORE_TIE_TOL:
        return "tie"
    return "candidate_win"


def _compare_true_rank_first(
    a_true: torch.Tensor,
    candidates: list[tuple[torch.Tensor, float | None]],
    s_true: float | None,
) -> str:
    if s_true is None or any(score is None for _, score in candidates):
        return "insufficient_evidence"
    distinct_scores = [
        float(score)
        for adj, score in candidates
        if not bool(torch.equal(a_true.bool(), adj.bool()))
    ]
    if not distinct_scores:
        return "identical_structure"
    max_other = max(distinct_scores)
    diff = s_true - max_other
    if diff > SCORE_TIE_TOL:
        return "true_win"
    if abs(diff) <= SCORE_TIE_TOL:
        return "tie"
    return "candidate_win"


def _read_history_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _summarize_operation_counts(op_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact Experiment 3 counts and ratios over a list of replayed operations."""
    valid_rows = [row for row in op_rows if row["rank_gain"] is not None]
    total_ops = len(valid_rows)
    remove_rows = [row for row in valid_rows if row["operation"] == "REMOVE"]
    add_rows = [row for row in valid_rows if row["operation"] == "ADD"]

    correct_ops = [row for row in valid_rows if row["is_correct_operation"]]
    incorrect_ops = [row for row in valid_rows if not row["is_correct_operation"]]

    pos_gain_ops = [row for row in valid_rows if row["gain_sign"] == "positive"]
    neg_gain_ops = [row for row in valid_rows if row["gain_sign"] == "negative"]
    zero_gain_ops = [row for row in valid_rows if row["gain_sign"] == "zero"]

    correct_and_pos = sum(1 for row in correct_ops if row["gain_sign"] == "positive")
    incorrect_and_neg = sum(1 for row in incorrect_ops if row["gain_sign"] == "negative")

    remove_judged_right = sum(1 for row in remove_rows if row["judgment_correct"])
    add_judged_right = sum(1 for row in add_rows if row["judgment_correct"])
    total_judged_right = sum(1 for row in valid_rows if row["judgment_correct"])

    return {
        "total_ops": total_ops,
        "remove_ops": len(remove_rows),
        "add_ops": len(add_rows),
        "correct_ops": len(correct_ops),
        "incorrect_ops": len(incorrect_ops),
        "positive_gain_ops": len(pos_gain_ops),
        "negative_gain_ops": len(neg_gain_ops),
        "zero_gain_ops_count": len(zero_gain_ops),
        "correct_ops_with_positive_gain": correct_and_pos,
        "incorrect_ops_with_negative_gain": incorrect_and_neg,
        "correct_ops_positive_gain_rate": _safe_ratio(correct_and_pos, len(correct_ops)),
        "incorrect_ops_negative_gain_rate": _safe_ratio(incorrect_and_neg, len(incorrect_ops)),
        "positive_gain_actual_correct_rate": _safe_ratio(correct_and_pos, len(pos_gain_ops)),
        "negative_gain_actual_incorrect_rate": _safe_ratio(incorrect_and_neg, len(neg_gain_ops)),
        "remove_correct_judgments": remove_judged_right,
        "remove_judgment_accuracy": _safe_ratio(remove_judged_right, len(remove_rows)),
        "add_correct_judgments": add_judged_right,
        "add_judgment_accuracy": _safe_ratio(add_judged_right, len(add_rows)),
        "total_correct_judgments": total_judged_right,
        "overall_judgment_accuracy": _safe_ratio(total_judged_right, total_ops),
    }


def evaluate_sample(
    dataset: LargeDiscreteDynamicsDataset,
    sample_index: int,
    bayesian_dir: Path,
) -> dict[str, Any]:
    """Run Experiments 1, 2, and 3 on a single sample using its 20 Independent rollouts."""
    started = time.perf_counter()
    metadata = dataset.sample_metadata(sample_index)
    prev_sample_dir = bayesian_dir / f"sample_{sample_index:04d}"
    if not prev_sample_dir.is_dir():
        raise FileNotFoundError(f"missing previous Bayesian sample directory: {prev_sample_dir}")

    prev_summary = json.loads((prev_sample_dir / "summary.json").read_text(encoding="utf-8"))
    if (
        int(prev_summary["sample_index"]) != sample_index
        or str(prev_summary["relative_path"]) != str(metadata["relative_path"])
        or str(prev_summary["dynamics"]) != str(metadata["dynamics"])
    ):
        raise ValueError(f"sample metadata mismatch in {prev_sample_dir / 'summary.json'}")

    ind_indices = [int(i) for i in prev_summary["trajectory_indices"]["independent"]]
    if len(ind_indices) != 20 or len(set(ind_indices)) != 20:
        raise ValueError(
            f"expected 20 unique independent rollout indices in {prev_sample_dir}, got {len(ind_indices)}"
        )

    # Load ONLY the 20 held-out complete Independent trajectories [20, N, T+1, 1].
    full_query = dataset.load_query_x(sample_index).detach().cpu()
    ind_rollouts = full_query[torch.as_tensor(ind_indices, dtype=torch.long)]
    del full_query

    # Build and permanently freeze the rank scorer from dynamics observations alone.
    scorer = FixedRankStructuralScorer(ind_rollouts)
    evidence_info = scorer.evidence_summary()

    # Load candidate graphs and offline ground truth.
    a_true = dataset.load_adjacency(sample_index).detach().cpu()
    a_initial = torch.load(prev_sample_dir / "initial_adjacency.pt", map_location="cpu", weights_only=False).detach().cpu()
    a_remove = torch.load(prev_sample_dir / "after_remove_adjacency.pt", map_location="cpu", weights_only=False).detach().cpu()
    a_final = torch.load(prev_sample_dir / "final_adjacency.pt", map_location="cpu", weights_only=False).detach().cpu()

    # Experiment 1: Score A_true, A_initial, A_remove, and A_final with the frozen scorer.
    s_true = scorer.score(a_true)
    s_initial = scorer.score(a_initial)
    s_remove = scorer.score(a_remove)
    s_final = scorer.score(a_final)

    out_initial = _compare_true_vs_candidate(a_true, a_initial, s_true, s_initial)
    out_remove = _compare_true_vs_candidate(a_true, a_remove, s_true, s_remove)
    out_final = _compare_true_vs_candidate(a_true, a_final, s_true, s_final)
    out_rank1 = _compare_true_rank_first(
        a_true,
        [(a_initial, s_initial), (a_remove, s_remove), (a_final, s_final)],
        s_true,
    )

    # Experiment 2: Blind candidate selection between A_initial and A_final.
    chose_final = (
        s_final is not None
        and s_initial is not None
        and (s_final > s_initial + SCORE_TIE_TOL)
    )
    selected_source = "final" if chose_final else "initial"
    a_selected = a_final if chose_final else a_initial
    s_selected = s_final if chose_final else s_initial

    m_init = structural_metrics(a_true, a_initial)
    m_rem = structural_metrics(a_true, a_remove)
    m_fin = structural_metrics(a_true, a_final)
    m_sel = m_fin if chose_final else m_init
    oracle_f1 = max(m_init["f1"], m_fin["f1"])

    if m_fin["f1"] > m_init["f1"] + F1_TIE_TOL:
        f1_relation = "final_better"
        selection_matches_oracle = chose_final if scorer.has_sufficient_evidence else None
    elif m_fin["f1"] < m_init["f1"] - F1_TIE_TOL:
        f1_relation = "initial_better"
        selection_matches_oracle = (not chose_final) if scorer.has_sufficient_evidence else None
    else:
        f1_relation = "equal_f1"
        selection_matches_oracle = None

    neither_is_true = (
        not bool(torch.equal(a_initial.bool(), a_true.bool()))
        and not bool(torch.equal(a_final.bool(), a_true.bool()))
    )
    selected_achieves_oracle_f1 = abs(m_sel["f1"] - oracle_f1) <= F1_TIE_TOL

    # Experiment 3: Replay saved removal_history.csv and addition_history.csv incrementally.
    truth_bool = a_true.bool()
    state = scorer.prepare_state(a_initial)
    removal_csv_rows = _read_history_csv(prev_sample_dir / "removal_history.csv")
    addition_csv_rows = _read_history_csv(prev_sample_dir / "addition_history.csv")

    operation_rows: list[dict[str, Any]] = []
    global_step = 0

    for row in removal_csv_rows:
        global_step += 1
        u, v = (int(x) for x in json.loads(row["edge"]))
        step_scores = scorer.apply_edge_edit_inplace(state, u, v, -1)
        is_true_edge = bool(truth_bool[u, v])
        # Deleting a false edge is a correct structural edit; deleting a true edge is wrong.
        is_correct_op = not is_true_edge
        gain = step_scores["rank_gain"]
        if gain is None:
            gain_sign = "insufficient_evidence"
            judged_right = False
        elif gain > SCORE_TIE_TOL:
            gain_sign = "positive"
            judged_right = is_correct_op
        elif gain < -SCORE_TIE_TOL:
            gain_sign = "negative"
            judged_right = not is_correct_op
        else:
            gain_sign = "zero"
            judged_right = False

        operation_rows.append({
            "global_step": global_step,
            "stage_iteration": int(row["iteration"]),
            "operation": "REMOVE",
            "edge": json.dumps([u, v]),
            "is_true_edge": is_true_edge,
            "is_correct_operation": is_correct_op,
            "score_before": step_scores["score_before"],
            "score_after": step_scores["score_after"],
            "rank_gain": gain,
            "gain_sign": gain_sign,
            "judgment_correct": judged_right,
            "edge_count_after": int(state.adjacency.sum(dtype=np.int64)) // 2,
            "bayesian_total_gain": float(row["total_gain"]),
        })

    if not np.array_equal(state.adjacency, a_remove.numpy().astype(np.uint8)):
        raise RuntimeError(f"REMOVE replay adjacency mismatch on sample {sample_index}")
    if s_remove is not None and (
        state.graph_score is None or abs(state.graph_score - s_remove) > SCORE_TIE_TOL
    ):
        raise RuntimeError(
            f"incremental vs full REMOVE score mismatch on sample {sample_index}: "
            f"{state.graph_score} != {s_remove}"
        )

    for row in addition_csv_rows:
        global_step += 1
        u, v = (int(x) for x in json.loads(row["edge"]))
        step_scores = scorer.apply_edge_edit_inplace(state, u, v, 1)
        is_true_edge = bool(truth_bool[u, v])
        # Adding a true edge is a correct structural edit; adding a false edge is wrong.
        is_correct_op = is_true_edge
        gain = step_scores["rank_gain"]
        if gain is None:
            gain_sign = "insufficient_evidence"
            judged_right = False
        elif gain > SCORE_TIE_TOL:
            gain_sign = "positive"
            judged_right = is_correct_op
        elif gain < -SCORE_TIE_TOL:
            gain_sign = "negative"
            judged_right = not is_correct_op
        else:
            gain_sign = "zero"
            judged_right = False

        operation_rows.append({
            "global_step": global_step,
            "stage_iteration": int(row["iteration"]),
            "operation": "ADD",
            "edge": json.dumps([u, v]),
            "is_true_edge": is_true_edge,
            "is_correct_operation": is_correct_op,
            "score_before": step_scores["score_before"],
            "score_after": step_scores["score_after"],
            "rank_gain": gain,
            "gain_sign": gain_sign,
            "judgment_correct": judged_right,
            "edge_count_after": int(state.adjacency.sum(dtype=np.int64)) // 2,
            "bayesian_total_gain": float(row["total_gain"]),
        })

    if not np.array_equal(state.adjacency, a_final.numpy().astype(np.uint8)):
        raise RuntimeError(f"ADD replay adjacency mismatch on sample {sample_index}")
    if s_final is not None and (
        state.graph_score is None or abs(state.graph_score - s_final) > SCORE_TIE_TOL
    ):
        raise RuntimeError(
            f"incremental vs full ADD score mismatch on sample {sample_index}: "
            f"{state.graph_score} != {s_final}"
        )

    op_stats = _summarize_operation_counts(operation_rows)
    runtime_seconds = time.perf_counter() - started

    sample_summary = {
        "sample_index": sample_index,
        "relative_path": str(metadata["relative_path"]),
        "graph_family": str(metadata["graph_family"]),
        "target_mean_degree": int(metadata["target_mean_degree"]),
        "dynamics": str(metadata["dynamics"]),
        "num_nodes": int(a_true.shape[0]),
        "true_edge_count": m_init["true_edge_count"],
        "independent_trajectory_indices": ind_indices,
        "sufficient_evidence": scorer.has_sufficient_evidence,
        "evidence": evidence_info,
        "num_valid_nodes": scorer.num_valid_nodes,
        "num_skipped_nodes": scorer.num_nodes - scorer.num_valid_nodes,
        "total_comparison_pairs": scorer.total_comparison_pairs,
        # Experiment 1
        "s_true": s_true,
        "s_initial": s_initial,
        "s_remove": s_remove,
        "s_final": s_final,
        "s_selected": s_selected,
        "true_vs_initial_outcome": out_initial,
        "true_vs_remove_outcome": out_remove,
        "true_vs_final_outcome": out_final,
        "true_rank_first_outcome": out_rank1,
        # Experiment 2
        "selected_source": selected_source,
        "initial_edge_count": m_init["edge_count"],
        "remove_edge_count": m_rem["edge_count"],
        "final_edge_count": m_fin["edge_count"],
        "selected_edge_count": m_sel["edge_count"],
        "initial_precision": m_init["precision"],
        "final_precision": m_fin["precision"],
        "selected_precision": m_sel["precision"],
        "initial_recall": m_init["recall"],
        "final_recall": m_fin["recall"],
        "selected_recall": m_sel["recall"],
        "initial_f1": m_init["f1"],
        "remove_f1": m_rem["f1"],
        "final_f1": m_fin["f1"],
        "selected_f1": m_sel["f1"],
        "oracle_f1": oracle_f1,
        "delta_selected_vs_initial_f1": m_sel["f1"] - m_init["f1"],
        "f1_relation_final_vs_initial": f1_relation,
        "neither_initial_nor_final_is_true": neither_is_true,
        "selection_matches_oracle_when_f1_diff": selection_matches_oracle,
        "selected_achieves_oracle_f1": selected_achieves_oracle_f1,
        # Experiment 3
        "replayed_total_ops": op_stats["total_ops"],
        "replayed_remove_ops": op_stats["remove_ops"],
        "replayed_add_ops": op_stats["add_ops"],
        "replayed_correct_ops": op_stats["correct_ops"],
        "replayed_incorrect_ops": op_stats["incorrect_ops"],
        "replayed_zero_gain_count": op_stats["zero_gain_ops_count"],
        "sample_correct_ops_positive_gain_rate": op_stats["correct_ops_positive_gain_rate"],
        "sample_incorrect_ops_negative_gain_rate": op_stats["incorrect_ops_negative_gain_rate"],
        "sample_positive_gain_actual_correct_rate": op_stats["positive_gain_actual_correct_rate"],
        "sample_negative_gain_actual_incorrect_rate": op_stats["negative_gain_actual_incorrect_rate"],
        "sample_remove_judgment_accuracy": op_stats["remove_judgment_accuracy"],
        "sample_add_judgment_accuracy": op_stats["add_judgment_accuracy"],
        "sample_overall_judgment_accuracy": op_stats["overall_judgment_accuracy"],
        "edge_operation_details": op_stats,
        "runtime_seconds": runtime_seconds,
    }
    return {
        "summary": sample_summary,
        "selected_adjacency": a_selected.to(dtype=torch.float32),
        "operation_rows": operation_rows,
    }


def _aggregate_outcome_field(samples: list[dict[str, Any]], field: str) -> dict[str, Any]:
    outcomes = [s[field] for s in samples]
    identical = sum(1 for x in outcomes if x == "identical_structure")
    wins = sum(1 for x in outcomes if x == "true_win")
    ties = sum(1 for x in outcomes if x == "tie")
    losses = sum(1 for x in outcomes if x == "candidate_win")
    effective = wins + ties + losses
    return {
        "identical_count": identical,
        "effective_count": effective,
        "win_count": wins,
        "tie_count": ties,
        "loss_count": losses,
        "accuracy": _safe_ratio(wins, effective),
        "tie_rate": _safe_ratio(ties, effective),
        "loss_rate": _safe_ratio(losses, effective),
    }


def aggregate_group(
    samples: list[dict[str, Any]],
    operation_rows_by_sample: dict[int, list[dict[str, Any]]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Aggregate Experiments 1, 2, and 3 across a group of samples."""
    suff_samples = [s for s in samples if s["sufficient_evidence"]]

    c_init = _aggregate_outcome_field(samples, "true_vs_initial_outcome")
    c_rem = _aggregate_outcome_field(samples, "true_vs_remove_outcome")
    c_fin = _aggregate_outcome_field(samples, "true_vs_final_outcome")
    c_rank1 = _aggregate_outcome_field(samples, "true_rank_first_outcome")

    # Experiment 2 group aggregations (among samples with sufficient evidence).
    f1_diff_samples = [
        s for s in suff_samples if s["selection_matches_oracle_when_f1_diff"] is not None
    ]
    f1_diff_correct = sum(
        1 for s in f1_diff_samples if s["selection_matches_oracle_when_f1_diff"]
    )

    both_imperfect_samples = [
        s for s in suff_samples if s["neither_initial_nor_final_is_true"]
    ]
    both_imperfect_f1_diff = [
        s for s in both_imperfect_samples if s["selection_matches_oracle_when_f1_diff"] is not None
    ]
    both_imperfect_f1_diff_correct = sum(
        1 for s in both_imperfect_f1_diff if s["selection_matches_oracle_when_f1_diff"]
    )
    both_imperfect_opt_count = sum(
        1 for s in both_imperfect_samples if s["selected_achieves_oracle_f1"]
    )

    beneficial_samples = [
        s for s in suff_samples if s["f1_relation_final_vs_initial"] == "final_better"
    ]
    beneficial_accepted = sum(
        1 for s in beneficial_samples if s["selected_source"] == "final"
    )

    harmful_samples = [
        s for s in suff_samples if s["f1_relation_final_vs_initial"] == "initial_better"
    ]
    harmful_rejected = sum(
        1 for s in harmful_samples if s["selected_source"] == "initial"
    )

    # Experiment 3 pooled operations across samples in this group + sample-macro accuracies.
    pooled_ops = [
        row
        for s in samples
        for row in operation_rows_by_sample[s["sample_index"]]
    ]
    op_pooled = _summarize_operation_counts(pooled_ops)
    macro_rem_acc = _mean_or_none([s["sample_remove_judgment_accuracy"] for s in samples])
    macro_add_acc = _mean_or_none([s["sample_add_judgment_accuracy"] for s in samples])
    macro_all_acc = _mean_or_none([s["sample_overall_judgment_accuracy"] for s in samples])

    combined_row = {
        "sample_count": len(samples),
        "sufficient_evidence_samples": len(suff_samples),
        "mean_num_valid_nodes": _mean_or_none([s["num_valid_nodes"] for s in samples]),
        "mean_total_comparison_pairs": _mean_or_none([s["total_comparison_pairs"] for s in samples]),
        "mean_s_true": _mean_or_none([s["s_true"] for s in samples]),
        "mean_s_initial": _mean_or_none([s["s_initial"] for s in samples]),
        "mean_s_remove": _mean_or_none([s["s_remove"] for s in samples]),
        "mean_s_final": _mean_or_none([s["s_final"] for s in samples]),
        "mean_s_selected": _mean_or_none([s["s_selected"] for s in samples]),
        "true_gt_initial_identical_count": c_init["identical_count"],
        "true_gt_initial_effective_count": c_init["effective_count"],
        "true_gt_initial_tie_count": c_init["tie_count"],
        "true_gt_initial_accuracy": c_init["accuracy"],
        "true_gt_remove_identical_count": c_rem["identical_count"],
        "true_gt_remove_effective_count": c_rem["effective_count"],
        "true_gt_remove_tie_count": c_rem["tie_count"],
        "true_gt_remove_accuracy": c_rem["accuracy"],
        "true_gt_final_identical_count": c_fin["identical_count"],
        "true_gt_final_effective_count": c_fin["effective_count"],
        "true_gt_final_tie_count": c_fin["tie_count"],
        "true_gt_final_accuracy": c_fin["accuracy"],
        "true_rank1_identical_count": c_rank1["identical_count"],
        "true_rank1_effective_count": c_rank1["effective_count"],
        "true_rank1_tie_count": c_rank1["tie_count"],
        "true_rank1_accuracy": c_rank1["accuracy"],
        "mean_initial_edge_count": _mean_or_none([s["initial_edge_count"] for s in samples]),
        "mean_final_edge_count": _mean_or_none([s["final_edge_count"] for s in samples]),
        "mean_selected_edge_count": _mean_or_none([s["selected_edge_count"] for s in samples]),
        "mean_initial_precision": _mean_or_none([s["initial_precision"] for s in samples]),
        "mean_final_precision": _mean_or_none([s["final_precision"] for s in samples]),
        "mean_selected_precision": _mean_or_none([s["selected_precision"] for s in samples]),
        "mean_initial_recall": _mean_or_none([s["initial_recall"] for s in samples]),
        "mean_final_recall": _mean_or_none([s["final_recall"] for s in samples]),
        "mean_selected_recall": _mean_or_none([s["selected_recall"] for s in samples]),
        "mean_initial_f1": _mean_or_none([s["initial_f1"] for s in samples]),
        "mean_final_f1": _mean_or_none([s["final_f1"] for s in samples]),
        "mean_selected_f1": _mean_or_none([s["selected_f1"] for s in samples]),
        "mean_oracle_f1": _mean_or_none([s["oracle_f1"] for s in samples]),
        "f1_diff_sample_count": len(f1_diff_samples),
        "f1_diff_selection_accuracy": _safe_ratio(f1_diff_correct, len(f1_diff_samples)),
        "both_imperfect_sample_count": len(both_imperfect_samples),
        "both_imperfect_f1_diff_count": len(both_imperfect_f1_diff),
        "both_imperfect_selection_accuracy": _safe_ratio(
            both_imperfect_f1_diff_correct, len(both_imperfect_f1_diff)
        ),
        "both_imperfect_optimal_f1_rate": _safe_ratio(
            both_imperfect_opt_count, len(both_imperfect_samples)
        ),
        "beneficial_refinement_count": len(beneficial_samples),
        "beneficial_refinement_accept_rate": _safe_ratio(
            beneficial_accepted, len(beneficial_samples)
        ),
        "harmful_refinement_count": len(harmful_samples),
        "harmful_refinement_reject_rate": _safe_ratio(
            harmful_rejected, len(harmful_samples)
        ),
        "total_replayed_ops": op_pooled["total_ops"],
        "remove_replayed_ops": op_pooled["remove_ops"],
        "add_replayed_ops": op_pooled["add_ops"],
        "zero_gain_ops_count": op_pooled["zero_gain_ops_count"],
        "correct_ops_positive_gain_rate": op_pooled["correct_ops_positive_gain_rate"],
        "incorrect_ops_negative_gain_rate": op_pooled["incorrect_ops_negative_gain_rate"],
        "positive_gain_actual_correct_rate": op_pooled["positive_gain_actual_correct_rate"],
        "negative_gain_actual_incorrect_rate": op_pooled["negative_gain_actual_incorrect_rate"],
        "remove_judgment_accuracy": op_pooled["remove_judgment_accuracy"],
        "add_judgment_accuracy": op_pooled["add_judgment_accuracy"],
        "overall_judgment_accuracy": op_pooled["overall_judgment_accuracy"],
    }

    structural_row = {
        "sample_count": len(samples),
        "sufficient_evidence_samples": len(suff_samples),
        "mean_s_true": combined_row["mean_s_true"],
        "mean_s_initial": combined_row["mean_s_initial"],
        "mean_s_remove": combined_row["mean_s_remove"],
        "mean_s_final": combined_row["mean_s_final"],
        "true_gt_initial_identical_count": c_init["identical_count"],
        "true_gt_initial_effective_count": c_init["effective_count"],
        "true_gt_initial_win_count": c_init["win_count"],
        "true_gt_initial_tie_count": c_init["tie_count"],
        "true_gt_initial_loss_count": c_init["loss_count"],
        "true_gt_initial_accuracy": c_init["accuracy"],
        "true_gt_remove_identical_count": c_rem["identical_count"],
        "true_gt_remove_effective_count": c_rem["effective_count"],
        "true_gt_remove_win_count": c_rem["win_count"],
        "true_gt_remove_tie_count": c_rem["tie_count"],
        "true_gt_remove_loss_count": c_rem["loss_count"],
        "true_gt_remove_accuracy": c_rem["accuracy"],
        "true_gt_final_identical_count": c_fin["identical_count"],
        "true_gt_final_effective_count": c_fin["effective_count"],
        "true_gt_final_win_count": c_fin["win_count"],
        "true_gt_final_tie_count": c_fin["tie_count"],
        "true_gt_final_loss_count": c_fin["loss_count"],
        "true_gt_final_accuracy": c_fin["accuracy"],
        "true_rank1_identical_count": c_rank1["identical_count"],
        "true_rank1_effective_count": c_rank1["effective_count"],
        "true_rank1_win_count": c_rank1["win_count"],
        "true_rank1_tie_count": c_rank1["tie_count"],
        "true_rank1_loss_count": c_rank1["loss_count"],
        "true_rank1_accuracy": c_rank1["accuracy"],
        "mean_initial_f1": combined_row["mean_initial_f1"],
        "mean_final_f1": combined_row["mean_final_f1"],
        "mean_selected_f1": combined_row["mean_selected_f1"],
        "mean_oracle_f1": combined_row["mean_oracle_f1"],
        "mean_initial_precision": combined_row["mean_initial_precision"],
        "mean_final_precision": combined_row["mean_final_precision"],
        "mean_selected_precision": combined_row["mean_selected_precision"],
        "mean_initial_recall": combined_row["mean_initial_recall"],
        "mean_final_recall": combined_row["mean_final_recall"],
        "mean_selected_recall": combined_row["mean_selected_recall"],
        "mean_initial_edge_count": combined_row["mean_initial_edge_count"],
        "mean_final_edge_count": combined_row["mean_final_edge_count"],
        "mean_selected_edge_count": combined_row["mean_selected_edge_count"],
        "f1_diff_sample_count": combined_row["f1_diff_sample_count"],
        "f1_diff_selection_accuracy": combined_row["f1_diff_selection_accuracy"],
        "both_imperfect_sample_count": combined_row["both_imperfect_sample_count"],
        "both_imperfect_f1_diff_count": combined_row["both_imperfect_f1_diff_count"],
        "both_imperfect_selection_accuracy": combined_row["both_imperfect_selection_accuracy"],
        "both_imperfect_optimal_f1_rate": combined_row["both_imperfect_optimal_f1_rate"],
        "beneficial_refinement_count": combined_row["beneficial_refinement_count"],
        "beneficial_refinement_accept_rate": combined_row["beneficial_refinement_accept_rate"],
        "harmful_refinement_count": combined_row["harmful_refinement_count"],
        "harmful_refinement_reject_rate": combined_row["harmful_refinement_reject_rate"],
    }

    edge_op_row = {
        "sample_count": len(samples),
        **op_pooled,
        "macro_remove_judgment_accuracy": macro_rem_acc,
        "macro_add_judgment_accuracy": macro_add_acc,
        "macro_overall_judgment_accuracy": macro_all_acc,
    }
    return combined_row, structural_row, edge_op_row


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
    operation_rows_by_sample: dict[int, list[dict[str, Any]]],
    total_requested_samples: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Refresh summary.json and all grouped/experiment CSV tables."""
    overall_combined, overall_struct, overall_ops = aggregate_group(
        completed_samples, operation_rows_by_sample
    )

    structural_rows: list[dict[str, Any]] = [
        {
            "grouping": "overall",
            "group_key": "all",
            "dynamics": "all",
            "graph_family": "all",
            "target_mean_degree": "all",
            **overall_struct,
        }
    ]
    edge_op_rows: list[dict[str, Any]] = [
        {
            "grouping": "overall",
            "group_key": "all",
            "dynamics": "all",
            "graph_family": "all",
            "target_mean_degree": "all",
            **overall_ops,
        }
    ]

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

        section_rows: list[dict[str, Any]] = []
        for key_vals in sorted(buckets, key=lambda vals: _group_sort_key(group_keys, vals)):
            key_dict = dict(zip(group_keys, key_vals))
            comb, s_row, o_row = aggregate_group(buckets[key_vals], operation_rows_by_sample)
            section_rows.append({**key_dict, **comb})

            group_label = "|".join(f"{k}={v}" for k, v in key_dict.items())
            meta_cols = {
                "grouping": section_name,
                "group_key": group_label,
                "dynamics": key_dict.get("dynamics", "all"),
                "graph_family": key_dict.get("graph_family", "all"),
                "target_mean_degree": key_dict.get("target_mean_degree", "all"),
            }
            structural_rows.append({**meta_cols, **s_row})
            edge_op_rows.append({**meta_cols, **o_row})

        grouped_json[section_name] = section_rows
        _write_csv(
            output_dir / csv_filename,
            [*group_keys, *GROUP_SUMMARY_METRICS],
            section_rows,
        )

    _write_csv(output_dir / "structural_comparison.csv", STRUCTURAL_COMPARISON_FIELDS, structural_rows)
    _write_csv(output_dir / "edge_operation_summary.csv", EDGE_OPERATION_SUMMARY_FIELDS, edge_op_rows)

    summary_payload = {
        "completed_samples": len(completed_samples),
        "total_requested_samples": total_requested_samples,
        "completed_all_samples": len(completed_samples) == total_requested_samples,
        "score_tie_tolerance": SCORE_TIE_TOL,
        "overall": {
            "combined": overall_combined,
            "experiment1_and_2_structural": overall_struct,
            "experiment3_edge_operations": overall_ops,
        },
        **grouped_json,
        "elapsed_seconds": elapsed_seconds,
        "samples": completed_samples,
    }
    write_json(output_dir / "summary.json", summary_payload)
    return summary_payload


def save_sample_outputs(sample_dir: Path, sample_result: dict[str, Any]) -> None:
    sample_dir.mkdir(parents=True, exist_ok=False)
    write_json(sample_dir / "summary.json", sample_result["summary"])
    torch.save(sample_result["selected_adjacency"], sample_dir / "selected_adjacency.pt")
    _write_csv(
        sample_dir / "operation_rank_history.csv",
        OPERATION_HISTORY_FIELDS,
        sample_result["operation_rows"],
    )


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
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation/data/large_discrete",
    )
    parser.add_argument(
        "--bayesian-dir",
        type=Path,
        default=PROJECT_ROOT / "runs/bayesian_structural_refinement_n100_all144",
        help="Directory containing pre-generated Bayesian candidate graphs and edit histories",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "runs/rank_structural_evaluation_n100_all144",
    )
    args = parser.parse_args(argv)

    if args.seed < 0:
        parser.error("--seed must be a nonnegative integer")
    for name in ("data_root", "bayesian_dir", "output"):
        path = getattr(args, name)
        path = path.expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        setattr(args, name, path.resolve())
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    started = time.perf_counter()

    if not args.bayesian_dir.is_dir():
        raise FileNotFoundError(f"Bayesian candidate directory not found: {args.bayesian_dir}")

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

    configuration = {
        "script": "evaluation/evaluate_rank_structural.py",
        "scorer": "FixedRankStructuralScorer",
        "scorer_properties": {
            "requires_dynamics_equation": False,
            "requires_ground_truth_graph": False,
            "requires_edge_density_or_degree": False,
            "requires_external_calibration": False,
            "requires_dynamics_label": False,
            "depends_on_initial_adjacency_to_build": False,
            "uses_deep_learning": False,
            "frozen_per_sample": True,
            "score_range": [0.0, 1.0],
            "higher_is_better": True,
            "regularization": "none",
        },
        "rollout_source": (
            "20 held-out complete Independent Set rollouts from "
            "bayesian_dir/sample_XXXX/summary.json[trajectory_indices.independent] "
            "(10 within-rollout transitions each; no cross-rollout concatenation)."
        ),
        "experiments": [
            "Experiment 1: Structural identification (A_true vs A_initial, A_remove, A_final)",
            "Experiment 2: Imperfect candidate selection (A_initial vs A_final)",
            "Experiment 3: Single-edge edit judgment replay (removal_history + addition_history)",
        ],
        "score_tie_tolerance": SCORE_TIE_TOL,
        "arguments": {
            name: str(value) if isinstance(value, Path) else value
            for name, value in vars(args).items()
        },
        "sample_count": len(indices),
        "sample_indices": indices,
        "output_dir": str(output_dir),
    }
    write_json(output_dir / "configuration.json", configuration)

    print(f"[RANK] Repository root: {PROJECT_ROOT}", flush=True)
    print(f"[RANK] Data root: {args.data_root}", flush=True)
    print(f"[RANK] Candidate source dir: {args.bayesian_dir}", flush=True)
    print(f"[RANK] Split={args.split} Dynamics={args.dynamics} Samples={len(indices)} seed={args.seed}", flush=True)
    print(f"[RANK] Output dir: {output_dir}", flush=True)

    per_sample_path = output_dir / "per_sample.csv"
    with per_sample_path.open("w", encoding="utf-8", newline="") as handle:
        csv.DictWriter(handle, fieldnames=PER_SAMPLE_FIELDS).writeheader()

    completed_samples: list[dict[str, Any]] = []
    operation_rows_by_sample: dict[int, list[dict[str, Any]]] = {}

    progress_bar = tqdm(indices, desc="[RANK EVAL]", unit="sample", dynamic_ncols=True)
    for sample_index in progress_bar:
        sample_result = evaluate_sample(
            dataset=dataset,
            sample_index=sample_index,
            bayesian_dir=args.bayesian_dir,
        )
        sample_summary = sample_result["summary"]
        completed_samples.append(sample_summary)
        operation_rows_by_sample[sample_index] = sample_result["operation_rows"]

        # Persist per-sample outputs and refresh overall/grouped statistics immediately.
        save_sample_outputs(output_dir / f"sample_{sample_index:04d}", sample_result)
        with per_sample_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=PER_SAMPLE_FIELDS)
            writer.writerow({key: _csv_value(sample_summary.get(key)) for key in PER_SAMPLE_FIELDS})
            handle.flush()

        summary_payload = write_all_summaries(
            output_dir=output_dir,
            completed_samples=completed_samples,
            operation_rows_by_sample=operation_rows_by_sample,
            total_requested_samples=len(indices),
            elapsed_seconds=time.perf_counter() - started,
        )

        progress_bar.set_postfix({
            "dyn": sample_summary["dynamics"],
            "S_true": _fmt(sample_summary["s_true"], 4),
            "sel": sample_summary["selected_source"],
            "selF1": f"{sample_summary['selected_f1']:.4f}",
        }, refresh=False)
        tqdm.write(
            f"sample={sample_index:03d} dyn={sample_summary['dynamics']:<9s} "
            f"fam={sample_summary['graph_family']:<2s} k={sample_summary['target_mean_degree']:>2d} | "
            f"S(true/init/rem/fin)={_fmt(sample_summary['s_true'], 4)}/"
            f"{_fmt(sample_summary['s_initial'], 4)}/"
            f"{_fmt(sample_summary['s_remove'], 4)}/"
            f"{_fmt(sample_summary['s_final'], 4)} "
            f"rank1={sample_summary['true_rank_first_outcome']} | "
            f"F1(init/fin/sel/orc)={sample_summary['initial_f1']:.4f}/"
            f"{sample_summary['final_f1']:.4f}/"
            f"{sample_summary['selected_f1']:.4f}/"
            f"{sample_summary['oracle_f1']:.4f} "
            f"pick={sample_summary['selected_source']} | "
            f"op_acc={_fmt(sample_summary['sample_overall_judgment_accuracy'], 3)} "
            f"(ops={sample_summary['replayed_total_ops']}) "
            f"({sample_summary['runtime_seconds']:.3f}s)"
        )

    ov_s = summary_payload["overall"]["experiment1_and_2_structural"]
    ov_o = summary_payload["overall"]["experiment3_edge_operations"]
    print("\n[RANK] Overall Summary (144 samples):", flush=True)
    print(
        f"  Exp1 (S_true wins, excl. identical): "
        f"vs_initial={_fmt(ov_s['true_gt_initial_accuracy'], 4)} "
        f"({ov_s['true_gt_initial_win_count']}/{ov_s['true_gt_initial_effective_count']}, "
        f"id={ov_s['true_gt_initial_identical_count']}, tie={ov_s['true_gt_initial_tie_count']}) | "
        f"vs_remove={_fmt(ov_s['true_gt_remove_accuracy'], 4)} "
        f"({ov_s['true_gt_remove_win_count']}/{ov_s['true_gt_remove_effective_count']}) | "
        f"vs_final={_fmt(ov_s['true_gt_final_accuracy'], 4)} "
        f"({ov_s['true_gt_final_win_count']}/{ov_s['true_gt_final_effective_count']}) | "
        f"rank1={_fmt(ov_s['true_rank1_accuracy'], 4)} "
        f"({ov_s['true_rank1_win_count']}/{ov_s['true_rank1_effective_count']})",
        flush=True,
    )
    print(
        f"  Exp2 (A_initial vs A_final): "
        f"Initial_F1={_fmt(ov_s['mean_initial_f1'], 4)} | "
        f"Final_F1={_fmt(ov_s['mean_final_f1'], 4)} | "
        f"Selected_F1={_fmt(ov_s['mean_selected_f1'], 4)} | "
        f"Oracle_F1={_fmt(ov_s['mean_oracle_f1'], 4)} | "
        f"f1_diff_acc={_fmt(ov_s['f1_diff_selection_accuracy'], 4)} | "
        f"both_imperfect_acc={_fmt(ov_s['both_imperfect_selection_accuracy'], 4)} | "
        f"accept_beneficial={_fmt(ov_s['beneficial_refinement_accept_rate'], 4)} | "
        f"reject_harmful={_fmt(ov_s['harmful_refinement_reject_rate'], 4)}",
        flush=True,
    )
    print(
        f"  Exp3 (Single-edge judgment, ops={ov_o['total_ops']}): "
        f"overall_acc={_fmt(ov_o['overall_judgment_accuracy'], 4)} | "
        f"remove_acc={_fmt(ov_o['remove_judgment_accuracy'], 4)} | "
        f"add_acc={_fmt(ov_o['add_judgment_accuracy'], 4)} | "
        f"correct->pos={_fmt(ov_o['correct_ops_positive_gain_rate'], 4)} | "
        f"incorrect->neg={_fmt(ov_o['incorrect_ops_negative_gain_rate'], 4)} | "
        f"pos->correct={_fmt(ov_o['positive_gain_actual_correct_rate'], 4)} | "
        f"neg->incorrect={_fmt(ov_o['negative_gain_actual_incorrect_rate'], 4)} | "
        f"zero_gain={ov_o['zero_gain_ops_count']}",
        flush=True,
    )
    print(
        f"[RANK] Finished in {summary_payload['elapsed_seconds']:.2f}s. Outputs: {output_dir.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
