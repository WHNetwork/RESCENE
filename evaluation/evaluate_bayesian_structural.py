"""Formal evaluation script for Stage-2 Bayesian Structural Refinement.

Workflow:
  1. Fit global Platt scaling p_ij = sigmoid(a * Z_ij + b) (a > 0) once on the
     validation split using Stage-1 multiscale initial_logits and validation truth,
     then freeze (a, b) for all test samples.
  2. For each test sample, build A0 from Stage-1 initial_logits at the frozen
     initial threshold (0.95), split Query rollouts 40/20/20/20 (seed=42), and
     merge Fit (40%) + Selection (20%) into the 60% Bayesian Evidence Set.
  3. Maximize the approximate joint structural score
         S_total(A) = S_structure(A) + S_dynamics(A)
     via one complete Greedy REMOVE stage followed by one complete Greedy ADD stage.
  4. Report Search, Selection, and Independent observational Laplace NLLs (using
     the 40% Fit Set) alongside offline structural and edge-source recovery metrics.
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

# Default to single-threaded BLAS for clean CPU execution; user environment takes priority.
for thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(thread_variable, "1")

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loading.initialization_cache import (
    KERNEL_MODEL_VERSION,
    load_initialization_cache,
    save_initialization_cache,
)
from data_loading.large_dynamics import LargeDiscreteDynamicsDataset
from modeling.bayesian_structural_refiner import (
    bayesian_greedy_add,
    bayesian_greedy_remove,
)
from modeling.bayesian_structural_scorer import (
    BinaryTransitions,
    PlattPriorCalibration,
    compute_observational_laplace_nll,
    fit_platt_scaling_chunks,
    initial_adjacency,
    split_query_rollouts,
    symmetrize_stage1_logits,
)
from modeling.multiscale_initializer import (
    FrozenMultiscaleKernelInitializer,
    WINDOW_BATCH_SIZES,
)


DYNAMICS_ORDER = ("threshold", "voter", "sis", "ising")
FAMILY_ORDER = ("er", "ws", "ba")
STAGE_PREFIXES = ("initial", "after_remove", "final")

STAGE_METRICS = (
    "edge_count",
    "mean_degree",
    "precision",
    "recall",
    "f1",
    "true_positive",
    "false_positive",
    "false_negative",
    "structure_log_prior",
    "dynamics_log_marginal",
    "total_log_score",
    "search_nll",
    "selection_nll",
    "independent_nll",
)

DELTA_METRICS = (
    "delta_f1_remove",
    "delta_f1_add",
    "delta_f1_total",
    "delta_precision_remove",
    "delta_precision_add",
    "delta_precision_total",
    "delta_recall_remove",
    "delta_recall_add",
    "delta_recall_total",
    "delta_structure_log_prior_remove",
    "delta_structure_log_prior_add",
    "delta_structure_log_prior_total",
    "delta_dynamics_log_marginal_remove",
    "delta_dynamics_log_marginal_add",
    "delta_dynamics_log_marginal_total",
    "delta_total_log_score_remove",
    "delta_total_log_score_add",
    "delta_total_log_score_total",
)

OPERATION_AND_RECOVERY_METRICS = (
    "total_deleted_edges",
    "deleted_true_edges",
    "deleted_false_edges",
    "deleted_false_edge_ratio",
    "total_added_edges",
    "added_true_edges",
    "added_false_edges",
    "added_true_edge_ratio",
    "recovered_initial_missing_true_edges",
    "new_false_edges",
    "restored_deleted_true_edges",
    "restored_deleted_false_edges",
    "initial_missing_true_edges_recovery_rate",
    "deleted_true_edges_recovery_rate",
)

EFFICIENCY_METRICS = (
    "remove_iterations",
    "add_iterations",
    "total_iterations",
    "remove_stage_runtime_seconds",
    "add_stage_runtime_seconds",
    "total_runtime_seconds",
    "remove_initial_scoring_seconds",
    "remove_incremental_update_seconds",
    "add_initial_scoring_seconds",
    "add_incremental_update_seconds",
)

MACRO_AGGREGATE_METRICS = (
    "true_edge_count",
    *[f"{prefix}_{metric}" for prefix in STAGE_PREFIXES for metric in STAGE_METRICS],
    *DELTA_METRICS,
    *OPERATION_AND_RECOVERY_METRICS,
    *EFFICIENCY_METRICS,
)

PER_SAMPLE_FIELDS = [
    "sample_index",
    "relative_path",
    "graph_family",
    "target_mean_degree",
    "dynamics",
    "num_nodes",
    *MACRO_AGGREGATE_METRICS,
    "remove_stop_reason",
    "add_stop_reason",
]

INITIAL_EDGE_GAIN_FIELDS = [
    "source_node",
    "target_node",
    "initial_logit",
    "calibrated_prior_probability",
    "structure_gain",
    "dynamics_gain",
    "total_gain",
    "is_true_edge",
]

REMOVAL_HISTORY_FIELDS = [
    "iteration",
    "operation",
    "edge",
    "initial_logit",
    "calibrated_prior_probability",
    "structure_gain",
    "dynamics_gain",
    "total_gain",
    "structure_score_before",
    "structure_score_after",
    "dynamics_score_before",
    "dynamics_score_after",
    "total_score_before",
    "total_score_after",
    "edge_count",
    "reporting_precision",
    "reporting_recall",
    "reporting_f1",
    "is_true_edge",
]

ADDITION_HISTORY_FIELDS = [
    *REMOVAL_HISTORY_FIELDS,
    "existed_in_initial_graph",
    "was_removed_in_remove_stage",
]

OPTIONAL_RATIO_METRICS = (
    "deleted_false_edge_ratio",
    "added_true_edge_ratio",
    "initial_missing_true_edges_recovery_rate",
    "deleted_true_edges_recovery_rate",
)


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


def structural_counts_and_metrics(truth: torch.Tensor, predicted: torch.Tensor) -> dict[str, Any]:
    """Offline structural evaluation on the undirected upper triangle (i < j)."""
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
        "predicted_edge_count": pred_edges,
        "precision": tp / max(pred_edges, 1),
        "recall": tp / max(true_edges, 1),
        "f1": 2.0 * tp / max(true_edges + pred_edges, 1),
    }


def _macro_mean(values: list[float | None]) -> tuple[float | None, int]:
    valid = [float(value) for value in values if value is not None]
    if not valid:
        return None, 0
    return float(np.asarray(valid, dtype=np.float64).mean()), len(valid)


def aggregate_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Sample-level macro average across independent dynamics samples."""
    summary: dict[str, Any] = {"sample_count": len(samples)}
    for metric in MACRO_AGGREGATE_METRICS:
        mean_value, valid_count = _macro_mean([sample.get(metric) for sample in samples])
        summary[metric] = mean_value
        if metric in OPTIONAL_RATIO_METRICS:
            summary[f"{metric}_valid_samples"] = valid_count
    return summary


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


def build_grouped_summary(
    samples: list[dict[str, Any]],
    group_keys: tuple[str, ...],
) -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for sample in samples:
        key = tuple(sample[field] for field in group_keys)
        buckets.setdefault(key, []).append(sample)
    rows: list[dict[str, Any]] = []
    for key_values in sorted(buckets, key=lambda values: _group_sort_key(group_keys, values)):
        aggregated = aggregate_samples(buckets[key_values])
        rows.append({**dict(zip(group_keys, key_values)), **aggregated})
    return rows


def write_aggregated_outputs(
    output_dir: Path,
    completed_samples: list[dict[str, Any]],
    total_requested_samples: int,
    prior_calibration: dict[str, Any],
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Write overall summary.json and all required macro-averaged grouped CSV files."""
    overall = aggregate_samples(completed_samples)
    grouping_specs = (
        ("by_dynamics", ("dynamics",), "summary_by_dynamics.csv"),
        ("by_graph_family", ("graph_family",), "summary_by_graph_family.csv"),
        ("by_mean_degree", ("target_mean_degree",), "summary_by_mean_degree.csv"),
        ("by_dynamics_degree", ("dynamics", "target_mean_degree"), "summary_by_dynamics_degree.csv"),
    )
    grouped_json: dict[str, Any] = {}
    for section_name, group_keys, filename in grouping_specs:
        rows = build_grouped_summary(completed_samples, group_keys)
        grouped_json[section_name] = rows
        fieldnames = [*group_keys, "sample_count", *MACRO_AGGREGATE_METRICS]
        _write_csv(output_dir / filename, fieldnames, rows)

    summary_payload = {
        "completed_samples": len(completed_samples),
        "total_requested_samples": total_requested_samples,
        "completed_all_samples": len(completed_samples) == total_requested_samples,
        "aggregation_protocol": "Sample-level macro average across independent samples.",
        "prior_calibration": prior_calibration,
        "overall": overall,
        **grouped_json,
        "elapsed_seconds": elapsed_seconds,
        "samples": completed_samples,
    }
    write_json(output_dir / "summary.json", summary_payload)
    return summary_payload


def _load_or_populate_stage1_cache(
    cache_root: Path,
    dataset: LargeDiscreteDynamicsDataset,
    sample_index: int,
    kernel_checkpoint: Path,
    lazy_initializer_holder: dict[str, Any],
    stage1_device: torch.device,
) -> tuple[dict[str, torch.Tensor], bool]:
    """Load an existing Stage-1 cache entry, or compute it once via the frozen kernel if missing."""
    try:
        return load_initialization_cache(cache_root, dataset, sample_index, kernel_checkpoint), False
    except FileNotFoundError:
        initializer = lazy_initializer_holder.get("initializer")
        if initializer is None:
            ckpt = torch.load(kernel_checkpoint, map_location="cpu", weights_only=False)
            if ckpt.get("model_version") != KERNEL_MODEL_VERSION:
                raise ValueError(f"kernel checkpoint model_version must be {KERNEL_MODEL_VERSION!r}")
            initializer = FrozenMultiscaleKernelInitializer(
                small_model_config=dict(ckpt["model_config"]),
                pretrained_state_dict=ckpt["model_state_dict"],
            ).to(stage1_device)
            initializer.eval()
            lazy_initializer_holder["initializer"] = initializer

        support_x = dataset.load_support_x(sample_index).to(stage1_device)
        initialization = initializer(support_x, WINDOW_BATCH_SIZES)
        scale_logits = initialization["scale_logits"]
        tensors = {
            "z10": scale_logits[10],
            "z15": scale_logits[15],
            "z20": scale_logits[20],
            "lagged_correlation": initialization["lagged_correlation"],
            "initial_logits": initialization["initial_logits"],
        }
        save_initialization_cache(cache_root, dataset, sample_index, kernel_checkpoint, tensors)
        return load_initialization_cache(cache_root, dataset, sample_index, kernel_checkpoint), True


def calibrate_validation_prior(
    data_root: Path,
    cache_root: Path,
    kernel_checkpoint: Path,
    calibration_chunk_size: int,
    stage1_device: torch.device,
) -> tuple[PlattPriorCalibration, int]:
    """Fit global Platt scaling (a, b) once on all validation samples across all four dynamics."""
    validation_dataset = LargeDiscreteDynamicsDataset("validation", data_root)
    logit_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    node_counts: list[int] = []
    graph_paths: set[str] = set()
    newly_cached = 0
    lazy_holder: dict[str, Any] = {}

    progress = tqdm(
        range(len(validation_dataset)),
        desc="[PRIOR CALIBRATION]",
        unit="sample",
        dynamic_ncols=True,
    )
    for val_index in progress:
        meta = validation_dataset.sample_metadata(val_index)
        graph_paths.add(str(meta["relative_path"]))
        cache_values, was_created = _load_or_populate_stage1_cache(
            cache_root,
            validation_dataset,
            val_index,
            kernel_checkpoint,
            lazy_holder,
            stage1_device,
        )
        if was_created:
            newly_cached += 1
        z_sym = symmetrize_stage1_logits(cache_values["initial_logits"])
        truth = validation_dataset.load_adjacency(val_index).detach().cpu().numpy()
        num_nodes = int(z_sym.shape[0])
        node_counts.append(num_nodes)
        upper_u, upper_v = np.triu_indices(num_nodes, k=1)
        logit_chunks.append(z_sym[upper_u, upper_v].astype(np.float64, copy=True))
        label_chunks.append((truth[upper_u, upper_v] == 1).astype(np.uint8, copy=True))
        progress.set_postfix({
            "dyn": meta["dynamics"],
            "N": num_nodes,
            "new_cache": newly_cached,
        }, refresh=False)

    lazy_holder.clear()
    calibration = fit_platt_scaling_chunks(
        logit_chunks,
        label_chunks,
        validation_sample_count=len(validation_dataset),
        validation_graph_count=len(graph_paths),
        validation_node_counts=node_counts,
        chunk_size=calibration_chunk_size,
    )
    return calibration, newly_cached


def _stage_summary_fields(
    prefix: str,
    stats: dict[str, Any],
    num_nodes: int,
    structure_log_prior: float,
    dynamics_log_marginal: float,
    total_log_score: float,
    search_nll: float,
    selection_nll: float,
    independent_nll: float,
) -> dict[str, Any]:
    edge_count = int(stats["predicted_edge_count"])
    return {
        f"{prefix}_edge_count": edge_count,
        f"{prefix}_mean_degree": 2.0 * edge_count / num_nodes,
        f"{prefix}_precision": stats["precision"],
        f"{prefix}_recall": stats["recall"],
        f"{prefix}_f1": stats["f1"],
        f"{prefix}_true_positive": int(stats["tp"]),
        f"{prefix}_false_positive": int(stats["fp"]),
        f"{prefix}_false_negative": int(stats["fn"]),
        f"{prefix}_structure_log_prior": structure_log_prior,
        f"{prefix}_dynamics_log_marginal": dynamics_log_marginal,
        f"{prefix}_total_log_score": total_log_score,
        f"{prefix}_search_nll": search_nll,
        f"{prefix}_selection_nll": selection_nll,
        f"{prefix}_independent_nll": independent_nll,
    }


def evaluate_sample(
    dataset: LargeDiscreteDynamicsDataset,
    sample_index: int,
    cache_root: Path,
    kernel_checkpoint: Path,
    threshold: float,
    calibration: PlattPriorCalibration,
    seed: int,
    alpha: float,
    beta: float,
    edge_chunk_size: int,
    progress_bar: tqdm | None = None,
) -> dict[str, Any]:
    """Run Bayesian Structural Refinement on one sample and record all three-stage metrics."""
    metadata = dataset.sample_metadata(sample_index)
    cache_values = load_initialization_cache(cache_root, dataset, sample_index, kernel_checkpoint)
    raw_logits = cache_values["initial_logits"].detach().cpu()

    # Stage 0: Unchanged A0 thresholding + frozen Platt-calibrated edge prior log-odds.
    initial = initial_adjacency(raw_logits, threshold).detach().cpu()
    initial_bool = initial.bool()
    num_nodes = int(initial.shape[0])
    symmetric_logits = symmetrize_stage1_logits(raw_logits)
    prior_log_odds = calibration.log_odds_matrix(symmetric_logits)

    # Ground truth is loaded strictly for offline reporting; it never enters optimization.
    truth = dataset.load_adjacency(sample_index).detach().cpu()
    truth_bool = truth.bool()
    initial_stats = structural_counts_and_metrics(truth, initial)

    # Split complete Query rollouts 40/20/20/20 (seed=42), then merge Fit (40%) + Selection (20%)
    # into the 60% Bayesian Evidence Set without creating cross-rollout transitions.
    query = dataset.load_query_x(sample_index).detach().cpu()
    pools, split_ids = split_query_rollouts(query, seed)
    fit_transitions = BinaryTransitions.from_rollouts(pools["fit"], device="cpu")
    search_transitions = BinaryTransitions.from_rollouts(pools["search"], device="cpu")
    selection_transitions = BinaryTransitions.from_rollouts(pools["selection"], device="cpu")
    independent_transitions = BinaryTransitions.from_rollouts(pools["independent"], device="cpu")
    evidence_transitions = BinaryTransitions.concat((fit_transitions, selection_transitions))
    del query, pools

    # Offline observer state for live progress display and per-step history CSVs only.
    observer_tp = int(initial_stats["tp"])
    observer_pred_edges = int(initial_stats["predicted_edge_count"])
    observer_true_edges = int(initial_stats["true_edge_count"])

    removal_rows: list[dict[str, Any]] = []
    removed_edges_set: set[tuple[int, int]] = set()
    deleted_true = 0
    deleted_false = 0

    def on_remove_step(event: dict[str, Any]) -> None:
        nonlocal observer_tp, observer_pred_edges, deleted_true, deleted_false
        u, v = event["edge"]
        removed_edges_set.add((u, v))
        is_true = bool(truth_bool[u, v])
        observer_pred_edges -= 1
        if is_true:
            observer_tp -= 1
            deleted_true += 1
        else:
            deleted_false += 1
        precision = observer_tp / max(observer_pred_edges, 1)
        recall = observer_tp / max(observer_true_edges, 1)
        f1 = 2.0 * observer_tp / max(observer_true_edges + observer_pred_edges, 1)
        removal_rows.append({
            "iteration": event["iteration"],
            "operation": "REMOVE",
            "edge": json.dumps([u, v]),
            "initial_logit": event["initial_logit"],
            "calibrated_prior_probability": event["calibrated_prior_probability"],
            "structure_gain": event["structure_gain"],
            "dynamics_gain": event["dynamics_gain"],
            "total_gain": event["total_gain"],
            "structure_score_before": event["structure_score_before"],
            "structure_score_after": event["structure_score_after"],
            "dynamics_score_before": event["dynamics_score_before"],
            "dynamics_score_after": event["dynamics_score_after"],
            "total_score_before": event["total_score_before"],
            "total_score_after": event["total_score_after"],
            "edge_count": event["edge_count"],
            "reporting_precision": precision,
            "reporting_recall": recall,
            "reporting_f1": f1,
            "is_true_edge": is_true,
        })
        if progress_bar is not None and (event["iteration"] == 1 or event["iteration"] % 10 == 0):
            progress_bar.set_postfix({
                "del": event["iteration"],
                "edges": event["edge_count"],
                "gain": f"{event['total_gain']:.3f}",
                "score": f"{event['total_score_after']:.1f}",
                "F1": f"{f1:.4f}",
            }, refresh=True)

    addition_rows: list[dict[str, Any]] = []
    added_true = 0
    added_false = 0
    recovered_initial_missing_true = 0
    new_false_edges = 0
    restored_deleted_true = 0
    restored_deleted_false = 0

    def on_add_step(event: dict[str, Any]) -> None:
        nonlocal observer_tp, observer_pred_edges
        nonlocal added_true, added_false
        nonlocal recovered_initial_missing_true, new_false_edges
        nonlocal restored_deleted_true, restored_deleted_false
        u, v = event["edge"]
        is_true = bool(truth_bool[u, v])
        existed_in_initial = bool(initial_bool[u, v])
        was_removed = (u, v) in removed_edges_set
        observer_pred_edges += 1
        if is_true:
            observer_tp += 1
            added_true += 1
            if was_removed:
                restored_deleted_true += 1
            else:
                recovered_initial_missing_true += 1
        else:
            added_false += 1
            if was_removed:
                restored_deleted_false += 1
            else:
                new_false_edges += 1
        precision = observer_tp / max(observer_pred_edges, 1)
        recall = observer_tp / max(observer_true_edges, 1)
        f1 = 2.0 * observer_tp / max(observer_true_edges + observer_pred_edges, 1)
        addition_rows.append({
            "iteration": event["iteration"],
            "operation": "ADD",
            "edge": json.dumps([u, v]),
            "initial_logit": event["initial_logit"],
            "calibrated_prior_probability": event["calibrated_prior_probability"],
            "structure_gain": event["structure_gain"],
            "dynamics_gain": event["dynamics_gain"],
            "total_gain": event["total_gain"],
            "structure_score_before": event["structure_score_before"],
            "structure_score_after": event["structure_score_after"],
            "dynamics_score_before": event["dynamics_score_before"],
            "dynamics_score_after": event["dynamics_score_after"],
            "total_score_before": event["total_score_before"],
            "total_score_after": event["total_score_after"],
            "edge_count": event["edge_count"],
            "reporting_precision": precision,
            "reporting_recall": recall,
            "reporting_f1": f1,
            "is_true_edge": is_true,
            "existed_in_initial_graph": existed_in_initial,
            "was_removed_in_remove_stage": was_removed,
        })
        if progress_bar is not None and (event["iteration"] == 1 or event["iteration"] % 10 == 0):
            progress_bar.set_postfix({
                "add": event["iteration"],
                "edges": event["edge_count"],
                "gain": f"{event['total_gain']:.3f}",
                "score": f"{event['total_score_after']:.1f}",
                "F1": f"{f1:.4f}",
            }, refresh=True)

    # Stage 1: Greedy REMOVE maximizing S_total(A).
    if progress_bar is not None:
        progress_bar.set_description(f"[REMOVE] sample={sample_index:03d}", refresh=True)
    stage_started = time.perf_counter()
    remove_result = bayesian_greedy_remove(
        initial,
        symmetric_logits,
        prior_log_odds,
        evidence_transitions,
        alpha=alpha,
        beta=beta,
        edge_chunk_size=edge_chunk_size,
        on_step=on_remove_step,
    )
    after_remove = remove_result["after_remove_adjacency"]

    # Stage 2: Greedy ADD starting from A_remove maximizing S_total(A).
    if progress_bar is not None:
        progress_bar.set_description(f"[ADD]    sample={sample_index:03d}", refresh=True)
    add_result = bayesian_greedy_add(
        after_remove,
        symmetric_logits,
        prior_log_odds,
        evidence_transitions,
        alpha=alpha,
        beta=beta,
        edge_chunk_size=edge_chunk_size,
        on_step=on_add_step,
    )
    final_adj = add_result["final_adjacency"]
    total_runtime_seconds = time.perf_counter() - stage_started

    # Independent observational Laplace NLL reporting ONLY (fitted on 40% Fit Set).
    initial_search_nll = compute_observational_laplace_nll(initial, fit_transitions, search_transitions)
    after_remove_search_nll = compute_observational_laplace_nll(after_remove, fit_transitions, search_transitions)
    final_search_nll = compute_observational_laplace_nll(final_adj, fit_transitions, search_transitions)

    initial_selection_nll = compute_observational_laplace_nll(initial, fit_transitions, selection_transitions)
    after_remove_selection_nll = compute_observational_laplace_nll(after_remove, fit_transitions, selection_transitions)
    final_selection_nll = compute_observational_laplace_nll(final_adj, fit_transitions, selection_transitions)

    initial_independent_nll = compute_observational_laplace_nll(initial, fit_transitions, independent_transitions)
    after_remove_independent_nll = compute_observational_laplace_nll(after_remove, fit_transitions, independent_transitions)
    final_independent_nll = compute_observational_laplace_nll(final_adj, fit_transitions, independent_transitions)

    after_remove_stats = structural_counts_and_metrics(truth, after_remove)
    final_stats = structural_counts_and_metrics(truth, final_adj)

    total_deleted = len(removal_rows)
    total_added = len(addition_rows)
    initial_missing_true_total = int(initial_stats["fn"])

    init_struct = remove_result["initial_structure_log_prior"]
    init_dyn = remove_result["initial_dynamics_log_marginal"]
    init_tot = remove_result["initial_total_log_score"]

    rem_struct = remove_result["after_remove_structure_log_prior"]
    rem_dyn = remove_result["after_remove_dynamics_log_marginal"]
    rem_tot = remove_result["after_remove_total_log_score"]

    fin_struct = add_result["final_structure_log_prior"]
    fin_dyn = add_result["final_dynamics_log_marginal"]
    fin_tot = add_result["final_total_log_score"]

    if progress_bar is not None:
        progress_bar.set_description(f"[DONE]   sample={sample_index:03d}", refresh=False)
        progress_bar.set_postfix({
            "del": total_deleted,
            "add": total_added,
            "edges": add_result["final_edge_count"],
            "score": f"{fin_tot:.1f}",
            "F1": f"{final_stats['f1']:.4f}",
        }, refresh=True)

    initial_gain_rows = [
        {
            **row,
            "is_true_edge": bool(truth_bool[row["source_node"], row["target_node"]]),
        }
        for row in remove_result["initial_edge_gains"]
    ]

    sample_summary = {
        "sample_index": sample_index,
        "relative_path": str(metadata["relative_path"]),
        "graph_family": str(metadata["graph_family"]),
        "target_mean_degree": int(metadata["target_mean_degree"]),
        "dynamics": str(metadata["dynamics"]),
        "num_nodes": num_nodes,
        "true_edge_count": int(initial_stats["true_edge_count"]),
        **_stage_summary_fields(
            "initial",
            initial_stats,
            num_nodes,
            init_struct,
            init_dyn,
            init_tot,
            initial_search_nll,
            initial_selection_nll,
            initial_independent_nll,
        ),
        **_stage_summary_fields(
            "after_remove",
            after_remove_stats,
            num_nodes,
            rem_struct,
            rem_dyn,
            rem_tot,
            after_remove_search_nll,
            after_remove_selection_nll,
            after_remove_independent_nll,
        ),
        **_stage_summary_fields(
            "final",
            final_stats,
            num_nodes,
            fin_struct,
            fin_dyn,
            fin_tot,
            final_search_nll,
            final_selection_nll,
            final_independent_nll,
        ),
        "delta_f1_remove": after_remove_stats["f1"] - initial_stats["f1"],
        "delta_f1_add": final_stats["f1"] - after_remove_stats["f1"],
        "delta_f1_total": final_stats["f1"] - initial_stats["f1"],
        "delta_precision_remove": after_remove_stats["precision"] - initial_stats["precision"],
        "delta_precision_add": final_stats["precision"] - after_remove_stats["precision"],
        "delta_precision_total": final_stats["precision"] - initial_stats["precision"],
        "delta_recall_remove": after_remove_stats["recall"] - initial_stats["recall"],
        "delta_recall_add": final_stats["recall"] - after_remove_stats["recall"],
        "delta_recall_total": final_stats["recall"] - initial_stats["recall"],
        "delta_structure_log_prior_remove": rem_struct - init_struct,
        "delta_structure_log_prior_add": fin_struct - rem_struct,
        "delta_structure_log_prior_total": fin_struct - init_struct,
        "delta_dynamics_log_marginal_remove": rem_dyn - init_dyn,
        "delta_dynamics_log_marginal_add": fin_dyn - rem_dyn,
        "delta_dynamics_log_marginal_total": fin_dyn - init_dyn,
        "delta_total_log_score_remove": rem_tot - init_tot,
        "delta_total_log_score_add": fin_tot - rem_tot,
        "delta_total_log_score_total": fin_tot - init_tot,
        "total_deleted_edges": total_deleted,
        "deleted_true_edges": deleted_true,
        "deleted_false_edges": deleted_false,
        "deleted_false_edge_ratio": deleted_false / total_deleted if total_deleted > 0 else None,
        "total_added_edges": total_added,
        "added_true_edges": added_true,
        "added_false_edges": added_false,
        "added_true_edge_ratio": added_true / total_added if total_added > 0 else None,
        "recovered_initial_missing_true_edges": recovered_initial_missing_true,
        "new_false_edges": new_false_edges,
        "restored_deleted_true_edges": restored_deleted_true,
        "restored_deleted_false_edges": restored_deleted_false,
        "initial_missing_true_edges_recovery_rate": (
            recovered_initial_missing_true / initial_missing_true_total
            if initial_missing_true_total > 0
            else None
        ),
        "deleted_true_edges_recovery_rate": (
            restored_deleted_true / deleted_true if deleted_true > 0 else None
        ),
        "remove_iterations": remove_result["total_iterations"],
        "add_iterations": add_result["total_iterations"],
        "total_iterations": remove_result["total_iterations"] + add_result["total_iterations"],
        "remove_stage_runtime_seconds": remove_result["total_runtime_seconds"],
        "add_stage_runtime_seconds": add_result["total_runtime_seconds"],
        "total_runtime_seconds": total_runtime_seconds,
        "remove_initial_scoring_seconds": remove_result["initial_scoring_seconds"],
        "remove_incremental_update_seconds": remove_result["incremental_update_seconds"],
        "add_initial_scoring_seconds": add_result["initial_scoring_seconds"],
        "add_incremental_update_seconds": add_result["incremental_update_seconds"],
        "remove_stop_reason": remove_result["stop_reason"],
        "add_stop_reason": add_result["stop_reason"],
        "initial_threshold": threshold,
        "prior_platt_a": calibration.a,
        "prior_platt_b": calibration.b,
        "beta_prior_alpha": alpha,
        "beta_prior_beta": beta,
        "trajectory_indices": {
            **split_ids,
            "evidence": split_ids["fit"] + split_ids["selection"],
        },
        "split_rollout_counts": {
            "fit": fit_transitions.rollout_count,
            "search": search_transitions.rollout_count,
            "selection": selection_transitions.rollout_count,
            "independent": independent_transitions.rollout_count,
            "evidence": evidence_transitions.rollout_count,
        },
        "split_transition_counts": {
            "fit": fit_transitions.num_transitions,
            "search": search_transitions.num_transitions,
            "selection": selection_transitions.num_transitions,
            "independent": independent_transitions.num_transitions,
            "evidence": evidence_transitions.num_transitions,
        },
    }
    return {
        "summary": sample_summary,
        "initial_adjacency": remove_result["initial_adjacency"],
        "after_remove_adjacency": after_remove,
        "final_adjacency": final_adj,
        "initial_edge_gains": initial_gain_rows,
        "removal_history": removal_rows,
        "addition_history": addition_rows,
    }


def save_sample_outputs(sample_dir: Path, sample_output: dict[str, Any]) -> None:
    sample_dir.mkdir(parents=True, exist_ok=False)
    write_json(sample_dir / "summary.json", sample_output["summary"])
    torch.save(sample_output["initial_adjacency"], sample_dir / "initial_adjacency.pt")
    torch.save(sample_output["after_remove_adjacency"], sample_dir / "after_remove_adjacency.pt")
    torch.save(sample_output["final_adjacency"], sample_dir / "final_adjacency.pt")
    _write_csv(
        sample_dir / "initial_edge_gains.csv",
        INITIAL_EDGE_GAIN_FIELDS,
        sample_output["initial_edge_gains"],
    )
    _write_csv(
        sample_dir / "removal_history.csv",
        REMOVAL_HISTORY_FIELDS,
        sample_output["removal_history"],
    )
    _write_csv(
        sample_dir / "addition_history.csv",
        ADDITION_HISTORY_FIELDS,
        sample_output["addition_history"],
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
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for Query 40/20/20/20 complete-rollout splitting")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Beta(alpha, beta) prior alpha parameter for dynamics transitions")
    parser.add_argument("--beta", type=float, default=1.0,
                        help="Beta(alpha, beta) prior beta parameter for dynamics transitions")
    parser.add_argument("--edge-chunk-size", type=int, default=128,
                        help="Number of candidate edges evaluated per vectorized NumPy chunk")
    parser.add_argument("--calibration-chunk-size", type=int, default=262144,
                        help="Undirected edge-pair chunk size for validation Platt BCE fitting")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation/data/large_discrete",
    )
    parser.add_argument(
        "--kernel-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "runs/small_structural_obs1000_20261010-141518-408322/best.pt",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=PROJECT_ROOT / "runs/large_alternating_refinement/initialization_cache_20261226-150224-876543",
    )
    parser.add_argument(
        "--threshold-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "runs/large_discrete_prior_20261014-091144-202633/best.pt",
    )
    parser.add_argument(
        "--stage1-device",
        default="cuda:0",
        help="Device used ONLY if missing validation Stage-1 caches need one-time generation",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "runs/bayesian_structural_refinement_n100_all144",
    )
    args = parser.parse_args(argv)

    if args.seed < 0:
        parser.error("--seed must be a nonnegative integer")
    if not (math.isfinite(args.alpha) and args.alpha > 0.0 and math.isfinite(args.beta) and args.beta > 0.0):
        parser.error("--alpha and --beta must be finite and positive")
    if args.edge_chunk_size < 1 or args.calibration_chunk_size < 1:
        parser.error("--edge-chunk-size and --calibration-chunk-size must be positive integers")

    for name in ("data_root", "kernel_checkpoint", "cache_root", "threshold_checkpoint", "output"):
        path = getattr(args, name)
        path = path.expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        setattr(args, name, path.resolve())
    return args


def _resolve_stage1_device(requested: str) -> torch.device:
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return device


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    started = time.perf_counter()

    threshold_payload = torch.load(args.threshold_checkpoint, map_location="cpu", weights_only=False)
    threshold = float(threshold_payload["configuration"]["validation_initial_threshold"])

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

    print(f"[BAYESIAN] Repository root: {PROJECT_ROOT}", flush=True)
    print(f"[BAYESIAN] Data root: {args.data_root}", flush=True)
    print(f"[BAYESIAN] Kernel checkpoint: {args.kernel_checkpoint}", flush=True)
    print(f"[BAYESIAN] Initialization cache: {args.cache_root}", flush=True)
    print(f"[BAYESIAN] Threshold checkpoint: {args.threshold_checkpoint} (threshold={threshold})", flush=True)
    print(
        f"[BAYESIAN] Split={args.split} Dynamics={args.dynamics} Samples={len(indices)} "
        f"seed={args.seed} alpha={args.alpha} beta={args.beta} edge_chunk_size={args.edge_chunk_size}",
        flush=True,
    )
    print(f"[BAYESIAN] Output dir: {output_dir}", flush=True)

    stage1_device = _resolve_stage1_device(args.stage1_device)
    calibration, newly_cached_val = calibrate_validation_prior(
        data_root=args.data_root,
        cache_root=args.cache_root,
        kernel_checkpoint=args.kernel_checkpoint,
        calibration_chunk_size=args.calibration_chunk_size,
        stage1_device=stage1_device,
    )
    prior_calibration_dict = {
        **calibration.to_dict(),
        "newly_populated_validation_cache_entries": newly_cached_val,
    }
    write_json(output_dir / "prior_calibration.json", prior_calibration_dict)
    print(
        f"[BAYESIAN] Prior calibration frozen: a={calibration.a:.6f}, b={calibration.b:.6f} "
        f"(val_samples={calibration.validation_sample_count}, "
        f"pos_edges={calibration.positive_edge_count}, neg_edges={calibration.negative_edge_count}, "
        f"BCE={calibration.uncalibrated_bce:.6f}->{calibration.calibrated_bce:.6f}, "
        f"{calibration.calibration_seconds:.2f}s)",
        flush=True,
    )

    configuration = {
        "script": "evaluation/evaluate_bayesian_structural.py",
        "algorithm": "Bayesian Structural Refinement",
        "stages": [
            "Prior Calibration: Platt Scaling on validation split",
            "Stage 0: Frozen A0 from Stage-1 threshold",
            "Stage 1: Greedy REMOVE maximizing S_total",
            "Stage 2: Greedy ADD maximizing S_total",
        ],
        "alternating_rounds": False,
        "evaluator_backend": "NumPy/SciPy CPU",
        "joint_objective": "S_total(A) = S_structure(A) + S_dynamics(A)",
        "modeling_assumptions": (
            "Approximate joint structural log-score combining an independent Bernoulli edge prior "
            "(Platt-calibrated Stage-1 multiscale logits) with a node-wise local Beta-Bernoulli "
            "transition marginal likelihood P(x_i(t+1)=1 | x_i(t)=s, k_i(t)=k). Not claimed to be "
            "the exact posterior under the unknown true generative dynamics."
        ),
        "regularization": "none (no lambda_sparse, no degree/edge-count priors, no temperature tuning)",
        "query_split_protocol": (
            "40% fit / 20% search / 20% selection / 20% independent (complete rollouts, seed=42); "
            "Fit (40%) + Selection (20%) merged into 60% Bayesian Evidence Set for S_dynamics(A); "
            "Search and Independent sets reserved strictly for post-refinement reporting."
        ),
        "observational_nll_reporting": (
            "Legacy point-estimate Laplace NLL fitted on 40% Fit Set and evaluated on Search, "
            "Selection, and Independent sets strictly for fair comparison reporting."
        ),
        "beta_prior": {"alpha": args.alpha, "beta": args.beta},
        "edge_chunk_size": args.edge_chunk_size,
        "initial_threshold": threshold,
        "threshold_source": {
            "checkpoint": str(args.threshold_checkpoint),
            "field": "configuration.validation_initial_threshold",
        },
        "prior_calibration": prior_calibration_dict,
        "arguments": {
            name: str(value) if isinstance(value, Path) else value
            for name, value in vars(args).items()
        },
        "sample_count": len(indices),
        "sample_indices": indices,
        "output_dir": str(output_dir),
    }
    write_json(output_dir / "configuration.json", configuration)

    per_sample_path = output_dir / "per_sample.csv"
    with per_sample_path.open("w", encoding="utf-8", newline="") as handle:
        csv.DictWriter(handle, fieldnames=PER_SAMPLE_FIELDS).writeheader()

    completed_samples: list[dict[str, Any]] = []
    progress_bar = tqdm(indices, desc="[REMOVE] Init", unit="sample", dynamic_ncols=True)
    for sample_index in progress_bar:
        sample_output = evaluate_sample(
            dataset=dataset,
            sample_index=sample_index,
            cache_root=args.cache_root,
            kernel_checkpoint=args.kernel_checkpoint,
            threshold=threshold,
            calibration=calibration,
            seed=args.seed,
            alpha=args.alpha,
            beta=args.beta,
            edge_chunk_size=args.edge_chunk_size,
            progress_bar=progress_bar,
        )
        sample_summary = sample_output["summary"]
        completed_samples.append(sample_summary)

        # Immediately persist sample artifacts, per_sample.csv row, and refreshed macro summaries.
        save_sample_outputs(output_dir / f"sample_{sample_index:04d}", sample_output)
        with per_sample_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=PER_SAMPLE_FIELDS)
            writer.writerow({key: _csv_value(sample_summary.get(key)) for key in PER_SAMPLE_FIELDS})
            handle.flush()
        summary_payload = write_aggregated_outputs(
            output_dir,
            completed_samples,
            len(indices),
            prior_calibration_dict,
            time.perf_counter() - started,
        )

        tqdm.write(
            f"sample={sample_index:03d} dyn={sample_summary['dynamics']:<9s} "
            f"fam={sample_summary['graph_family']:<2s} k={sample_summary['target_mean_degree']:>2d} | "
            f"Initial_F1={sample_summary['initial_f1']:.4f} "
            f"After_REMOVE_F1={sample_summary['after_remove_f1']:.4f} "
            f"Final_F1={sample_summary['final_f1']:.4f} "
            f"(dF1={sample_summary['delta_f1_total']:+.4f}) | "
            f"dStruct={sample_summary['delta_structure_log_prior_total']:+.2f} "
            f"dDyn={sample_summary['delta_dynamics_log_marginal_total']:+.2f} "
            f"dTotal={sample_summary['delta_total_log_score_total']:+.2f} | "
            f"Deleted={sample_summary['total_deleted_edges']} "
            f"Added={sample_summary['total_added_edges']} | "
            f"Runtime={sample_summary['total_runtime_seconds']:.2f}s"
        )

    overall = summary_payload["overall"]
    print("\n[BAYESIAN] Overall Macro Average:", flush=True)
    print(
        f"  Samples={overall['sample_count']} | "
        f"Edges: {_fmt(overall['initial_edge_count'], 2)} -> "
        f"{_fmt(overall['after_remove_edge_count'], 2)} -> "
        f"{_fmt(overall['final_edge_count'], 2)} (True: {_fmt(overall['true_edge_count'], 2)})",
        flush=True,
    )
    print(
        f"  P: {_fmt(overall['initial_precision'], 4)} -> "
        f"{_fmt(overall['after_remove_precision'], 4)} -> "
        f"{_fmt(overall['final_precision'], 4)} | "
        f"R: {_fmt(overall['initial_recall'], 4)} -> "
        f"{_fmt(overall['after_remove_recall'], 4)} -> "
        f"{_fmt(overall['final_recall'], 4)} | "
        f"F1: {_fmt(overall['initial_f1'], 4)} -> "
        f"{_fmt(overall['after_remove_f1'], 4)} -> "
        f"{_fmt(overall['final_f1'], 4)} "
        f"(dF1_tot={_fmt(overall['delta_f1_total'], 4)})",
        flush=True,
    )
    print(
        f"  StructureLogPrior: {_fmt(overall['initial_structure_log_prior'], 2)} -> "
        f"{_fmt(overall['after_remove_structure_log_prior'], 2)} -> "
        f"{_fmt(overall['final_structure_log_prior'], 2)} | "
        f"DynamicsLogMarginal: {_fmt(overall['initial_dynamics_log_marginal'], 2)} -> "
        f"{_fmt(overall['after_remove_dynamics_log_marginal'], 2)} -> "
        f"{_fmt(overall['final_dynamics_log_marginal'], 2)} | "
        f"TotalLogScore: {_fmt(overall['initial_total_log_score'], 2)} -> "
        f"{_fmt(overall['after_remove_total_log_score'], 2)} -> "
        f"{_fmt(overall['final_total_log_score'], 2)}",
        flush=True,
    )
    print(
        f"  IndependentNLL: {_fmt(overall['initial_independent_nll'], 4)} -> "
        f"{_fmt(overall['after_remove_independent_nll'], 4)} -> "
        f"{_fmt(overall['final_independent_nll'], 4)} | "
        f"Deleted={_fmt(overall['total_deleted_edges'], 2)} "
        f"(false_ratio={_fmt(overall['deleted_false_edge_ratio'], 4)}) | "
        f"Added={_fmt(overall['total_added_edges'], 2)} "
        f"(true_ratio={_fmt(overall['added_true_edge_ratio'], 4)}) | "
        f"Total time={summary_payload['elapsed_seconds']:.2f}s | Outputs: {output_dir.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
