"""Evaluate frozen parallel multi-step MCTS and greedy global graph refinement."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import sys

# Default to one BLAS thread per worker; explicit server settings take priority.
# These must be set BEFORE importing NumPy/BLAS.
for thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(thread_variable, "1")

import numpy as np

# Required by deterministic CUDA matrix multiplication; set before CUDA work.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loading.initialization_cache import load_initialization_cache
from data_loading.large_dynamics import LargeDiscreteDynamicsDataset
from modeling.dynamics_discrete_markov import SharedDiscreteMarkovGCN
from modeling.mcts_refiner import (
    IncrementalDynamicsScorer, SearchConfig, initial_adjacency,
    refine_graph, split_query_rollouts,
)
from modeling.empirical_sis_scorer import (
    EmpiricalLocalTransitionScorer, FrozenLocalTransitionTable, LocalTransitions,
)
from modeling.nodewise_local_scorer import (
    NodewiseLocalTransitionScorer, NodewiseTransitions, split_nodewise_query_rollouts,
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def structural_metrics(truth, predicted):
    upper = torch.triu_indices(len(truth), len(truth), 1)
    labels = truth[upper[0], upper[1]].bool()
    predictions = predicted[upper[0], upper[1]].bool()
    tp = int((labels & predictions).sum())
    return {"precision": tp / max(int(predictions.sum()), 1),
            "recall": tp / max(int(labels.sum()), 1),
            "f1": 2 * tp / max(int(labels.sum() + predictions.sum()), 1)}


def edit_correctness_statistics(truth, initial, refined, edit_history):
    """Post-search edit correctness against ground truth; never used during search."""
    truth_cpu = truth.detach().cpu().bool()
    initial_cpu = initial.detach().cpu().bool()
    refined_cpu = refined.detach().cpu().bool()
    upper = torch.triu_indices(len(truth_cpu), len(truth_cpu), 1)
    y_true = truth_cpu[upper[0], upper[1]]
    y_init = initial_cpu[upper[0], upper[1]]
    y_ref = refined_cpu[upper[0], upper[1]]

    net_removed = y_init & ~y_ref
    net_added = ~y_init & y_ref
    net_deleted_true = int((net_removed & y_true).sum())
    net_deleted_false = int((net_removed & ~y_true).sum())
    net_added_true = int((net_added & y_true).sum())
    net_added_false = int((net_added & ~y_true).sum())

    deleted_true = deleted_false = added_true = added_false = 0
    remove_total = remove_true = remove_false = 0
    replace_total = replace_false_to_true = replace_false_to_false = 0
    replace_true_to_true = replace_true_to_false = 0
    add_total = add_true = add_false = 0

    for event in edit_history:
        for edit in event["edit_sequence"]:
            operation = edit["operation"]
            if operation == "REMOVE":
                u, v = edit["old"]
                remove_total += 1
                if bool(truth_cpu[u, v]):
                    remove_true += 1
                    deleted_true += 1
                else:
                    remove_false += 1
                    deleted_false += 1
            elif operation == "ADD":
                u, v = edit["new"]
                add_total += 1
                if bool(truth_cpu[u, v]):
                    add_true += 1
                    added_true += 1
                else:
                    add_false += 1
                    added_false += 1
            elif operation == "REPLACE":
                u_old, v_old = edit["old"]
                u_new, v_new = edit["new"]
                old_is_true = bool(truth_cpu[u_old, v_old])
                new_is_true = bool(truth_cpu[u_new, v_new])
                replace_total += 1
                if old_is_true:
                    deleted_true += 1
                else:
                    deleted_false += 1
                if new_is_true:
                    added_true += 1
                else:
                    added_false += 1
                if (not old_is_true) and new_is_true:
                    replace_false_to_true += 1
                elif (not old_is_true) and (not new_is_true):
                    replace_false_to_false += 1
                elif old_is_true and new_is_true:
                    replace_true_to_true += 1
                else:
                    replace_true_to_false += 1

    return {
        "deleted_true_edges": deleted_true,
        "deleted_false_edges": deleted_false,
        "added_true_edges": added_true,
        "added_false_edges": added_false,
        "net_deleted_true_edges": net_deleted_true,
        "net_deleted_false_edges": net_deleted_false,
        "net_added_true_edges": net_added_true,
        "net_added_false_edges": net_added_false,
        "remove_total": remove_total,
        "remove_true_edges": remove_true,
        "remove_false_edges": remove_false,
        "remove_false_edge_ratio": remove_false / remove_total if remove_total else None,
        "add_total": add_total,
        "add_true_edges": add_true,
        "add_false_edges": add_false,
        "replace_total": replace_total,
        "replace_false_to_true": replace_false_to_true,
        "replace_false_to_false": replace_false_to_false,
        "replace_true_to_true": replace_true_to_true,
        "replace_true_to_false": replace_true_to_false,
        "replace_false_to_true_ratio": (
            replace_false_to_true / replace_total if replace_total else None
        ),
    }


def select_validation_threshold(dataset, indices, cache_root, kernel):
    """Macro F1 on validation graphs only; never inspect test labels here."""
    if dataset.split != "validation":
        raise ValueError("threshold selection requires the validation split")
    thresholds = np.linspace(.05, .95, 19)
    totals = np.zeros(len(thresholds))
    for index in indices:
        values = load_initialization_cache(cache_root, dataset, index, kernel)
        truth = dataset.load_adjacency(index)
        for position, threshold in enumerate(thresholds):
            prediction = initial_adjacency(values["initial_logits"], float(threshold))
            totals[position] += structural_metrics(truth, prediction)["f1"]
    if not indices:
        raise ValueError("no validation samples for threshold selection")
    best = int(totals.argmax())
    return float(thresholds[best]), {
        "split": "validation", "sample_count": len(indices),
        "macro_f1": (totals / len(indices)).tolist(), "thresholds": thresholds.tolist(),
    }


def save_result(output, result):
    output.mkdir(parents=True, exist_ok=False)
    table = result.pop("empirical_local_transition_table", None)
    if table is not None:
        artifact = output / "empirical_local_transition_table.pt"
        try:
            # One post-search export in the main thread. Only the persistent
            # NumPy table arrays become independent CPU tensors for PT export;
            # no Query or candidate state is saved and no CUDA work is performed.
            payload = {
                name: torch.from_numpy(getattr(table, name).copy())
                for name in ("feature_keys", "probabilities", "counts", "support_counts",
                             "p_base", "log_one", "log_zero", "log_base_one", "log_base_zero")
            }
            payload.update({
                "alpha": table.alpha,
                "probability_clip": table.probability_clip,
                "transition_count": table.transition_count,
                "num_nodes": table.num_nodes,
                "statistics_backend": table.statistics_backend,
                "feature_index": "s*N + k",
                "local_features": ["current_state", "neighbor_state_one_count"],
            })
            torch.save(payload, artifact)
        except Exception as error:
            raise RuntimeError(f"Failed to save empirical transition table: {artifact}") from error
        result["summary"]["transition_table_artifact"] = artifact.name
    for name in ("initial_adjacency", "refined_adjacency"):
        torch.save(result[name], output / f"{name}.pt")
    for name in ("search_history", "agent_history", "global_selection_history",
                 "edit_history", "summary"):
        write_json(output / f"{name}.json", result[name])


def evaluate_sample(model, values, query_loader, config, threshold, progress=None,
                    reporting_adjacency=None, *, evaluator="gnn",
                    empirical_alpha=20.0, empirical_fit_chunk_size=4096, round_output=None):
    if evaluator == "empirical_sis":
        evaluator = "empirical_local"
    initial = initial_adjacency(values["initial_logits"], threshold)
    if evaluator in ("empirical_local", "nodewise_local"):
        # One explicit Stage-1 -> Stage-2 boundary. All graph/routing work and
        # candidate adjacency tensors stay on CPU throughout NumPy CPU search.
        initial = initial.detach().cpu()
        routing_scores = values["lagged_correlation"].detach().cpu()
    else:
        routing_scores = values["lagged_correlation"]
    initial_metrics = None
    initial_edge_count = int(initial.sum()) // 2
    initial_mean_degree = float(initial.sum()) / len(initial)
    if reporting_adjacency is not None:
        # Report Stage-1 reconstruction before fitting or searching Stage-2.
        initial_metrics = structural_metrics(reporting_adjacency.detach().cpu(), initial.detach().cpu())
        print(
            f"[EVAL] Stage-1 initial graph: Precision={initial_metrics['precision']:.6f} "
            f"Recall={initial_metrics['recall']:.6f} F1={initial_metrics['f1']:.6f}"
            + (
                f" Edges={initial_edge_count} MeanDegree={initial_mean_degree:.4f}"
                if evaluator == "nodewise_local"
                else ""
            ),
            flush=True,
        )
    query = query_loader()
    scorer_factory = None
    loss_name = "bce"
    if evaluator == "empirical_local":
        query = query.detach().cpu()
        rollout_count = len(query)
        query_transitions = LocalTransitions.from_rollouts(query, device="cpu")
        # The loader/main retain no Tensor reference. Converted float64/bool
        # observations own their storage, so raw float32 rollouts can be freed.
        del query
        # Fit exactly once, before any scorer/agent is created. The table and
        # observations are immutable and shared by every Stage-2 scorer.
        transition_table = FrozenLocalTransitionTable.fit(
            query_transitions, initial, alpha=empirical_alpha,
            chunk_size=empirical_fit_chunk_size,
        )
        print(
            "[EVAL] Empirical Local Transition Scorer; Evaluator backend: NumPy CPU; "
            "Query storage: NumPy; Transition table storage: NumPy; "
            "Probability model: P(x,k); Fit source: Full Query; Fit structure: Initial A0; "
            "Frozen during search: True; "
            f"table bytes: {transition_table.storage_bytes}; "
            f"statistics: {transition_table.statistics_backend}", flush=True,
        )

        def scorer_factory(_trajectories):
            # Every local/global scorer shares the SAME read-only NumPy Query.
            # Mutable statistics, scalar caches and counters remain instance-local.
            return EmpiricalLocalTransitionScorer(
                query_transitions, transition_table,
                incremental_nll_enabled=config.incremental_nll_enabled,
            )

        # Factory supplies the shared observations; refine_graph does not need
        # the original rollouts in empirical mode.
        local_query = global_query = None
    elif evaluator == "nodewise_local":
        query = query.detach().cpu()
        pools, ids = split_nodewise_query_rollouts(query, config.seed)
        fit_transitions = NodewiseTransitions.from_rollouts(pools["fit"], device="cpu")
        search_transitions = NodewiseTransitions.from_rollouts(pools["search"], device="cpu")
        selection_transitions = NodewiseTransitions.from_rollouts(pools["selection"], device="cpu")
        independent_transitions = NodewiseTransitions.from_rollouts(pools["independent"], device="cpu")
        del query, pools
        loss_name = "nll"
        print(
            "[EVAL] Node-wise Dynamic Local Transition Scorer; Evaluator backend: NumPy CPU; "
            "Query storage: NumPy; Probability model: Node-wise Dynamic P_i(1 | s, k); "
            "Smoothing: Laplace (+1/+2); Frozen during search: False; "
            f"Rollout split (fit/search/selection/independent): "
            f"{fit_transitions.rollout_count}/{search_transitions.rollout_count}/"
            f"{selection_transitions.rollout_count}/{independent_transitions.rollout_count}; "
            f"Transitions: {fit_transitions.num_transitions}/{search_transitions.num_transitions}/"
            f"{selection_transitions.num_transitions}/{independent_transitions.num_transitions}",
            flush=True,
        )

        def scorer_factory(eval_transitions):
            # All scorers share the SAME read-only Fit Set and their assigned
            # read-only Evaluation Set (Search for workers, Selection for global).
            # Independent Set is never passed into search or selection scorers.
            return NodewiseLocalTransitionScorer(
                fit_transitions,
                eval_transitions,
                incremental_nll_enabled=config.incremental_nll_enabled,
            )

        local_query, global_query = search_transitions, selection_transitions
    else:
        query = query.to(initial.device)
        pools, ids = split_query_rollouts(query, config.seed)
        local_query, global_query = pools["search"], pools["selection"]
    # This independent CPU copy is for display only. Ground truth is captured
    # solely by this observer and is never an input to refine_graph or a scorer.
    reporting_graph = initial.detach().cpu().clone() if reporting_adjacency is not None else None

    def report_round(row):
        if evaluator == "empirical_local":
            row["evaluator"] = "empirical_local"
            row["evaluator_name"] = "Empirical Local Transition Scorer"
            row["local_features"] = ["current_state", "neighbor_state_one_count"]
            row["feature_index"] = "s*N + k"
        elif evaluator == "nodewise_local":
            row["evaluator"] = "nodewise_local"
            row["evaluator_name"] = "Node-wise Dynamic Local Transition Scorer"
            row["local_features"] = ["current_state", "neighbor_state_one_count"]
            if row["round"] == 1:
                init_struct = (
                    f" Initial_Precision={initial_metrics['precision']:.6f}"
                    f" Initial_Recall={initial_metrics['recall']:.6f}"
                    f" Initial_F1={initial_metrics['f1']:.6f}"
                    if initial_metrics is not None
                    else ""
                )
                tqdm.write(
                    f"[EVAL] Initialization: "
                    f"Initial_Search_NLL={row['search_nll_before']:.6f} "
                    f"Initial_Selection_NLL={row['selection_nll_before']:.6f}"
                    f"{init_struct} "
                    f"Initial_Edge_Count={initial_edge_count} "
                    f"Initial_Mean_Degree={initial_mean_degree:.4f}"
                )
        if reporting_graph is not None:
            for sequence in row["accepted_edit_sequences"]:
                for edit in sequence:
                    for edge, value in ((edit["old"], 0), (edit["new"], 1)):
                        if edge is not None:
                            u, v = edge
                            reporting_graph[u, v] = reporting_graph[v, u] = value
            metrics = structural_metrics(reporting_adjacency, reporting_graph)
            # Stored in search_history for reporting. These fields are not read
            # by candidate ranking, global acceptance, budget or patience logic.
            row.update({f"reporting_{name}": value for name, value in metrics.items()})
        if round_output is not None:
            round_output.mkdir(parents=True, exist_ok=True)
            write_json(round_output / f"round_{row['round']:04d}.json", row)
            if reporting_graph is not None:
                torch.save(reporting_graph, round_output / f"round_{row['round']:04d}_adjacency.pt")
        if progress is not None:
            progress(row)

    result = refine_graph(
        model, initial, routing_scores, local_query,
        global_query, config, report_round,
        scorer_factory=scorer_factory,
        # Retain the existing generic MCTS NLL reporting route. No dynamics
        # identifier or dynamics-specific formula enters this factory or search.
        evaluator="query_fitted_transition" if evaluator == "empirical_local" else evaluator,
    )
    result["summary"]["initial_threshold"] = threshold
    if evaluator == "empirical_local":
        # Kept outside the JSON summary. save_result exports this table once,
        # after all scoring is complete, without changing the NumPy arrays.
        result["empirical_local_transition_table"] = transition_table
        result["summary"].update({
            "evaluator": "empirical_local",
            "evaluator_name": "Empirical Local Transition Scorer",
            "evaluator_backend": "NumPy CPU",
            "query_storage": "NumPy",
            "transition_table_storage": "NumPy",
            "probability_model": "P(x,k)",
            "fit_source": "Full Query",
            "fit_structure": "Initial A0",
            "frozen_during_search": True,
            "local_features": ["current_state", "neighbor_state_one_count"],
            "feature_index": "s*N + k",
            "probability_fit_graph": "stage1_initial_graph",
            "probability_fit_rollouts": rollout_count,
            "probability_fit_transition_count": transition_table.transition_count,
            "alpha": empirical_alpha,
            "empirical_alpha": empirical_alpha,
            "empirical_fit_chunk_size": empirical_fit_chunk_size,
            "num_nodes": transition_table.num_nodes,
            "transition_count": transition_table.transition_count,
            "statistics_backend": transition_table.statistics_backend,
            "feature_table_size": transition_table.feature_keys.size,
            "feature_table_storage_bytes": transition_table.storage_bytes,
            "transition_table_storage_bytes": transition_table.storage_bytes,
            "supported_feature_combinations": transition_table.feature_keys.size,
            "feature_support_semantics": (
                "Counts actual table lookups in computed node losses, including repeated features, "
                "initial/context scoring and zero-support fallbacks. Cache hits and reused unchanged "
                "node losses add no lookups. Minimum/mean support include zero-support lookups."
            ),
            "transition_statistics_backend": transition_table.statistics_backend,
            "nll_reduction": "sum over all nodes and full Query transitions",
            "probability_clip": transition_table.probability_clip,
            "empirical_data_pool": "full_query",
            "empirical_rollout_count": rollout_count,
            "empirical_zero_state_transitions": query_transitions.zero_state_count,
        })
        # Rename observation-only plan fields; the MCTS plan representation and
        # ranking stay unchanged. No dataset-subset loss is reported in this mode.
        for round_record in result["agent_history"]:
            for agent in round_record["agents"]:
                for plan in agent["plans"]:
                    plan["nll"] = plan.pop("search_dynamics_loss")
    elif evaluator == "nodewise_local":
        # Evaluate the untouched Independent Set strictly after Stage-2 search completes.
        independent = NodewiseLocalTransitionScorer(
            fit_transitions,
            independent_transitions,
            incremental_nll_enabled=config.incremental_nll_enabled,
        )
        initial_independent_nll = independent.full_score(initial)
        refined_independent_nll = independent.full_score(result["refined_adjacency"].detach().cpu())
        result["summary"].update({
            "evaluator": "nodewise_local",
            "evaluator_name": "Node-wise Dynamic Local Transition Scorer",
            "evaluator_backend": "NumPy CPU",
            "query_storage": "NumPy",
            "probability_model": "Node-wise Dynamic P_i(1 | s, k)",
            "smoothing": "Laplace (+1/+2)",
            "frozen_during_search": False,
            "local_features": ["current_state", "neighbor_state_one_count"],
            "nll_reduction": "mean over evaluation transitions per node, then sum over all nodes",
            "num_nodes": fit_transitions.num_nodes,
            "trajectory_indices": ids,
            "split_rollout_counts": {
                "fit": fit_transitions.rollout_count,
                "search": search_transitions.rollout_count,
                "selection": selection_transitions.rollout_count,
                "independent": independent_transitions.rollout_count,
            },
            "split_transition_counts": {
                "fit": fit_transitions.num_transitions,
                "search": search_transitions.num_transitions,
                "selection": selection_transitions.num_transitions,
                "independent": independent_transitions.num_transitions,
            },
            "initial_independent_nll": initial_independent_nll,
            "refined_independent_nll": refined_independent_nll,
            "independent_evaluations": independent.evaluations,
            "total_evaluations_with_independent": (
                result["summary"]["total_evaluations"] + independent.evaluations
            ),
        })
    else:
        # Preserve GNN trajectory isolation and post-search independent evaluation.
        independent = IncrementalDynamicsScorer(model, pools["independent"])
        result["summary"].update({
            "trajectory_indices": ids,
            f"initial_independent_{loss_name}": independent.full_score(initial),
            f"refined_independent_{loss_name}": independent.full_score(result["refined_adjacency"].to(initial.device)),
            "independent_evaluations": independent.evaluations,
            "total_evaluations_with_independent": result["summary"]["total_evaluations"] + independent.evaluations,
        })
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Relative paths are resolved from the RESCENE repository root, not the launch directory.",
    )
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "runs/large_discrete_dynamics/best.pt")
    parser.add_argument("--evaluator", choices=("gnn", "empirical_local", "empirical_sis", "nodewise_local"),
                        default="gnn",
                        help="gnn: pretrained GNN scorer; empirical_local: frozen global P(x,k) scorer "
                             "(empirical_sis alias); nodewise_local: dynamic per-node Laplace P_i(1|s,k) scorer")
    parser.add_argument("--empirical-alpha", type=float, default=20.0,
                        help="Positive pseudo-count for the full Query/A0 frozen transition table")
    parser.add_argument("--empirical-fit-chunk-size", type=int, default=4096,
                        help="Positive Query transition-row chunk size for empirical table fitting only")
    parser.add_argument("--kernel-checkpoint", type=Path, default=PROJECT_ROOT / "runs/small_structural_obs1000/best.pt")
    parser.add_argument("--cache-root", type=Path, default=PROJECT_ROOT / "runs/large_alternating_refinement/initialization_cache")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data_generation/data/large_discrete")
    parser.add_argument("--threshold-checkpoint", type=Path,
                        help="Reuse validation_initial_threshold for this Stage-1 kernel; otherwise calibrate validation caches")
    parser.add_argument("--split", default="test_n100",
                        choices=("test_n100", "test_n200", "test_n500", "test_n1000"))
    parser.add_argument("--dynamics", default="threshold",
                        choices=("threshold", "voter", "sis", "ising", "all"))
    parser.add_argument("--sample-limit", type=int, default=None)
    parser.add_argument("--sample-index", type=int, default=None)
    parser.add_argument("--device", default="cuda:0",
                        help="Evaluation device; CUDA failures are errors. CPU requires explicit --device cpu")
    parser.add_argument("--threads", type=int, default=4,
                        help="PyTorch intra-op threads; agent concurrency is controlled by --num-agents")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--lambda-sparse", type=float, required=True,
        help="Nonnegative finite mean-degree penalty; explicitly use 0.0 for the ablation",
    )
    defaults = SearchConfig()
    parser.add_argument("--enabled-operations", nargs="+", choices=("ADD", "REMOVE", "REPLACE"),
                        default=defaults.enabled_operations,
                        help="Enabled edits; default: REMOVE REPLACE. Include ADD for the three-operation ablation")
    parser.add_argument("--incremental-nll-enabled", action=argparse.BooleanOptionalAction,
                        default=defaults.incremental_nll_enabled,
                        help="Empirical/nodewise evaluators: exact affected-node NLL updates; "
                             "--no-incremental-nll-enabled forces full local scoring")
    for name in ("window_size", "num_agents", "top_k_plans", "mcts_simulations",
                 "max_edit_depth", "patience", "remove_batch_size",
                 "replacement_candidates", "seed"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("exploration", "widening"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    args = parser.parse_args(argv)
    if args.evaluator == "empirical_sis":
        args.evaluator = "empirical_local"
    if len(set(args.enabled_operations)) != len(args.enabled_operations):
        parser.error("--enabled-operations must not contain duplicates")
    args.enabled_operations = tuple(args.enabled_operations)
    if args.threads < 1 or (args.sample_limit is not None and args.sample_limit < 1):
        parser.error("threads and sample-limit must be positive")
    if not math.isfinite(args.lambda_sparse) or args.lambda_sparse < 0:
        parser.error("--lambda-sparse must be finite and nonnegative; use 0.0 for the ablation")
    if not math.isfinite(args.empirical_alpha) or args.empirical_alpha <= 0:
        parser.error("--empirical-alpha must be finite and positive")
    if args.empirical_fit_chunk_size < 1:
        parser.error("--empirical-fit-chunk-size must be a positive integer")
    # Apply the same rule to both CLI values and defaults. Absolute paths are
    # retained; relative paths never depend on an IDE/terminal working directory.
    for name in ("checkpoint", "kernel_checkpoint", "cache_root", "data_root",
                 "threshold_checkpoint", "output"):
        path = getattr(args, name)
        if path is not None:
            path = path.expanduser()
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            setattr(args, name, path.resolve())
    return args


def main(argv=None):
    args = parse_args(argv)
    config = SearchConfig(**{name: getattr(args, name) for name in SearchConfig.__dataclass_fields__})
    print(f"[EVAL] Repository root: {PROJECT_ROOT}", flush=True)
    print(f"[EVAL] Evaluator: {args.evaluator}", flush=True)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device {device} is unavailable; CPU fallback is disabled")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise RuntimeError(f"Requested CUDA index {index} does not exist")
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        raise ValueError("--device must specify CPU or CUDA")
    if args.evaluator in ("empirical_local", "nodewise_local"):
        print(f"[EVAL] Stage-1/cache device: {device}; Stage-2 evaluator: NumPy CPU", flush=True)
    else:
        print(f"[EVAL] Device: {device}", flush=True)
    if args.evaluator == "gnn":
        print(f"[EVAL] Dynamics checkpoint: {args.checkpoint}", flush=True)
    elif args.evaluator == "nodewise_local":
        print(
            "[EVAL] Node-wise Dynamic Local Transition Scorer: NumPy CPU, per-node Laplace CPT "
            "rebuilt dynamically from Fit Set (40/20/20/20 rollout split)",
            flush=True,
        )
        print("[EVAL] BLAS thread environment: " + ", ".join(
            f"{name}={os.environ[name]}" for name in
            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        ), flush=True)
    else:
        print(f"[EVAL] Empirical Local Transition Scorer: NumPy CPU, fit once at A0, frozen during search, alpha={args.empirical_alpha}", flush=True)
        print("[EVAL] BLAS thread environment: " + ", ".join(
            f"{name}={os.environ[name]}" for name in
            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        ), flush=True)
    print(f"[EVAL] Kernel checkpoint: {args.kernel_checkpoint}", flush=True)
    print(f"[EVAL] Initialization cache: {args.cache_root}", flush=True)
    print(f"[EVAL] Data root: {args.data_root}", flush=True)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    model = None
    if args.evaluator == "gnn":
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model = SharedDiscreteMarkovGCN(**checkpoint["configuration"]["dynamics_model_config"]).to(device)
        model.load_state_dict(checkpoint["dynamics_model_state_dict"], strict=True)
        model.eval().requires_grad_(False)
    dataset = LargeDiscreteDynamicsDataset(args.split, args.data_root)

    def selected_indices(source):
        return [i for i in range(len(source)) if args.dynamics == "all"
                or source.sample_metadata(i)["dynamics"] == args.dynamics]

    if args.threshold_checkpoint:
        threshold_checkpoint = torch.load(args.threshold_checkpoint, map_location="cpu", weights_only=False)
        threshold = float(threshold_checkpoint["configuration"]["validation_initial_threshold"])
        threshold_source = {
            "checkpoint": str(args.threshold_checkpoint.resolve()),
            "field": "configuration.validation_initial_threshold",
        }
    else:
        validation = LargeDiscreteDynamicsDataset("validation", args.data_root)
        threshold, threshold_source = select_validation_threshold(
            validation, selected_indices(validation), args.cache_root, args.kernel_checkpoint,
        )
    output = args.output or PROJECT_ROOT / "runs" / (
        "mcts_refiner_" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "configuration.json", {
        "search": asdict(config),
        "arguments": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "threshold": threshold, "threshold_source": threshold_source,
        "evaluator": args.evaluator,
        "local_features": (["current_state", "neighbor_state_one_count"]
                           if args.evaluator in ("empirical_local", "nodewise_local") else None),
        "feature_index": "s*N + k" if args.evaluator == "empirical_local" else None,
        "probability_model": (
            "Node-wise Dynamic P_i(1 | s, k)"
            if args.evaluator == "nodewise_local"
            else ("P(x,k)" if args.evaluator == "empirical_local" else None)
        ),
        "smoothing": "Laplace (+1/+2)" if args.evaluator == "nodewise_local" else None,
        "query_split_protocol": (
            "40% fit / 20% search / 20% selection / 20% independent (complete rollouts)"
            if args.evaluator == "nodewise_local"
            else ("full_query" if args.evaluator == "empirical_local"
                  else "60% search / 20% selection / 20% independent (complete rollouts)")
        ),
        "stage1_device": str(device),
        "evaluator_device": "cpu" if args.evaluator in ("empirical_local", "nodewise_local") else str(device),
        "evaluator_backend": "NumPy CPU" if args.evaluator in ("empirical_local", "nodewise_local") else "PyTorch",
        "empirical_alpha": args.empirical_alpha if args.evaluator == "empirical_local" else None,
        "empirical_fit_chunk_size": args.empirical_fit_chunk_size if args.evaluator == "empirical_local" else None,
        "empirical_data_pool": "full_query" if args.evaluator == "empirical_local" else None,
        "dynamics_checkpoint_used": str(args.checkpoint) if args.evaluator == "gnn" else None,
        "evaluation_count_semantics": (
            "Counts only, without a Stage-2 evaluation limit. Each round searches every window, "
            "then immediately commits improving REMOVE batches and greedy complete plans. "
            "Stop after patience complete rounds with no accepted modification."
        ),
    })
    indices = selected_indices(dataset)
    if args.sample_index is not None:
        if args.sample_index not in indices:
            raise ValueError("sample-index must belong to the requested split and dynamics")
        indices = [args.sample_index]
    if args.sample_limit is not None:
        indices = indices[:args.sample_limit]
    summaries = []
    for index in indices:
        values = {
            name: value.to(device) for name, value in load_initialization_cache(
                args.cache_root, dataset, index, args.kernel_checkpoint,
            ).items()
        }
        # Truth is read early ONLY for per-round observation, never search input.
        truth = dataset.load_adjacency(index)

        def progress(row):
            accepted_operations = {
                operation: sum(edit["operation"] == operation
                               for sequence in row["accepted_edit_sequences"] for edit in sequence)
                for operation in ("ADD", "REMOVE", "REPLACE")
            }
            if args.evaluator == "nodewise_local":
                round_progress.set_description(f"sample={index} completed round={row['round']}", refresh=False)
                round_progress.set_postfix({
                    "P": f"{row['reporting_precision']:.4f}",
                    "R": f"{row['reporting_recall']:.4f}",
                    "F1": f"{row['reporting_f1']:.4f}",
                    "SelNLL": f"{row['selection_nll']:.4f}",
                    "stale": f"{row['final_stale']}/{row['patience']}",
                }, refresh=False)
                round_progress.update(row["completed_rounds"] - round_progress.n)
                tqdm.write(
                    f"sample={index} round={row['round']} "
                    f"search_NLL={row['search_nll']:.6f} "
                    f"selection_NLL={row['selection_nll']:.6f} "
                    f"nll_improvement={row['nll_improvement']:.6f} "
                    f"Precision={row['reporting_precision']:.6f} "
                    f"Recall={row['reporting_recall']:.6f} F1={row['reporting_f1']:.6f} "
                    f"edges={row['edge_count']} mean_degree={row['mean_degree']:.4f} "
                    f"accepted_plans={row['accepted_plan_count']} "
                    f"accepted_remove_batches={row['accepted_remove_batch_count']} "
                    f"accepted_edits={row['accepted_edit_count']} "
                    f"accepted_ADD={accepted_operations['ADD']} "
                    f"accepted_REMOVE={accepted_operations['REMOVE']} "
                    f"accepted_REPLACE={accepted_operations['REPLACE']} "
                    f"evaluated_candidates={row['evaluated_candidate_count']} "
                    f"cache_hit_rate={row['cache_hit_rate']:.4f} "
                    f"windows={row['completed_windows']}/{row['total_windows']} "
                    f"candidate_pairs={row['evaluated_candidate_pairs']}/{row['total_possible_pairs']} "
                    f"workers={row['num_workers']} K={row['effective_top_k']} "
                    f"stale={row['final_stale']}/{row['patience']} "
                    f"evaluations={row['evaluations']} "
                    f"round_seconds={row['elapsed_seconds']:.3f} "
                    f"total_seconds={row['total_elapsed_seconds']:.3f}",
                )
                return
            loss_label = "BCE" if row["evaluator_loss_name"] == "bce" else row["evaluator_loss_name"]
            loss_key = "nll" if args.evaluator == "empirical_local" else "selection_dynamics_loss"
            loss_display = "NLL" if args.evaluator == "empirical_local" else "selection_BCE"
            edge_display = f"edges={row['edge_count']} " if args.evaluator == "empirical_local" else ""
            device_display = (
                f"backend={row['evaluator_backend']} device={row['scorer_device']} "
                f"cpu_evaluations={row['cpu_evaluation_count']} "
                f"feature_support_coverage={row['feature_support_coverage']:.6f} "
                f"zero_support_lookups={row['zero_support_feature_lookups']} "
                if args.evaluator == "empirical_local" else ""
            )
            round_progress.set_description(f"sample={index} completed round={row['round']}", refresh=False)
            round_progress.set_postfix({
                "P": f"{row['reporting_precision']:.4f}",
                "R": f"{row['reporting_recall']:.4f}",
                "F1": f"{row['reporting_f1']:.4f}",
                loss_label: f"{row[loss_key]:.6f}",
                "stale": f"{row['final_stale']}/{row['patience']}",
            }, refresh=False)
            round_progress.update(row["completed_rounds"] - round_progress.n)
            tqdm.write(
                f"sample={index} round={row['round']} "
                f"Precision={row['reporting_precision']:.6f} "
                f"Recall={row['reporting_recall']:.6f} F1={row['reporting_f1']:.6f} "
                f"{loss_display}={row[loss_key]:.6f} "
                f"{edge_display}"
                f"{device_display}"
                f"objective={row['global_objective']:.6f} "
                f"accepted_plans={row['accepted_plan_count']} "
                f"accepted_remove_batches={row['accepted_remove_batch_count']} "
                f"accepted_edits={row['accepted_edit_count']} "
                f"accepted_ADD={accepted_operations['ADD']} "
                f"accepted_REMOVE={accepted_operations['REMOVE']} "
                f"accepted_REPLACE={accepted_operations['REPLACE']} "
                f"windows={row['completed_windows']}/{row['total_windows']} "
                f"window_coverage={row['window_coverage']:.3f} "
                f"candidate_pairs={row['evaluated_candidate_pairs']}/{row['total_possible_pairs']} "
                f"candidate_pair_coverage={row['candidate_pair_coverage']:.3f} "
                f"workers={row['num_workers']} K={row['effective_top_k']} "
                f"stale={row['final_stale']}/{row['patience']} "
                f"evaluations={row['evaluations']} "
                f"round_evaluations={row['evaluations_per_round']} "
                f"round_seconds={row['elapsed_seconds']:.3f}",
            )

        # Round count is unbounded; advance only after a complete full-window round.
        with tqdm(total=None, desc=f"sample={index} completed rounds",
                  unit="round", dynamic_ncols=True) as round_progress:
            result = evaluate_sample(
                model, values, lambda sample_index=index: dataset.load_query_x(sample_index),
                config, threshold, progress,
                reporting_adjacency=truth,
                evaluator=args.evaluator, empirical_alpha=args.empirical_alpha,
                empirical_fit_chunk_size=args.empirical_fit_chunk_size,
                round_output=output / "rounds" / f"sample_{index:04d}",
            )
            round_progress.update(result["summary"]["completed_rounds"] - round_progress.n)
            round_progress.set_description(f"sample={index} completed rounds ({result['summary']['stop_reason']})")
        metadata = dataset.sample_metadata(index)
        initial_metrics = structural_metrics(truth, result["initial_adjacency"])
        refined_metrics = structural_metrics(truth, result["refined_adjacency"])
        result["summary"].update({
            "initial": initial_metrics,
            "refined": refined_metrics,
            "sample_index": index, "relative_path": metadata["relative_path"],
            "num_nodes": int(values["initial_logits"].shape[0]),
            "source_num_nodes": metadata["source_num_nodes"], "dynamics": metadata["dynamics"],
        })
        if args.evaluator in ("empirical_local", "nodewise_local"):
            result["summary"].update({
                **{f"initial_{name}": value for name, value in initial_metrics.items()},
                **{f"refined_{name}": value for name, value in refined_metrics.items()},
                "initial_edge_count": int(result["initial_adjacency"].sum()) // 2,
                "refined_edge_count": int(result["refined_adjacency"].sum()) // 2,
            })
        if args.evaluator == "nodewise_local":
            result["summary"]["edit_correctness"] = edit_correctness_statistics(
                truth,
                result["initial_adjacency"],
                result["refined_adjacency"],
                result["edit_history"],
            )
        sample_output = output / f"sample_{index:04d}"
        save_result(sample_output, result)
        combined_summary = dict(result["summary"])
        if "transition_table_artifact" in combined_summary:
            # Sample JSON uses a sibling filename; root JSON uses a path
            # relative to the run directory. Both reference the same PT file.
            combined_summary["transition_table_artifact"] = (
                sample_output.relative_to(output) / combined_summary["transition_table_artifact"]
            ).as_posix()
        summaries.append(combined_summary)
        summary = result["summary"]
        loss_name = summary["evaluator_loss_name"]
        if args.evaluator == "empirical_local":
            print(
                f"sample={index} evaluator=empirical_local empirical_data_pool=full_query "
                f"empirical_rollout_count={summary['empirical_rollout_count']} "
                f"alpha={summary['empirical_alpha']} "
                f"initial_nll={summary['initial_nll']:.6f} "
                f"refined_nll={summary['refined_nll']:.6f}",
                flush=True,
            )
        elif args.evaluator == "nodewise_local":
            edit_stats = summary["edit_correctness"]
            remove_ratio = (
                f"{edit_stats['remove_false_edge_ratio']:.4f}"
                if edit_stats["remove_false_edge_ratio"] is not None
                else "N/A"
            )
            replace_ratio = (
                f"{edit_stats['replace_false_to_true_ratio']:.4f}"
                if edit_stats["replace_false_to_true_ratio"] is not None
                else "N/A"
            )
            print(
                f"sample={index} evaluator=nodewise_local "
                f"initial_search_nll={summary['initial_search_nll']:.6f} "
                f"refined_search_nll={summary['refined_search_nll']:.6f} "
                f"initial_selection_nll={summary['initial_selection_nll']:.6f} "
                f"refined_selection_nll={summary['refined_selection_nll']:.6f} "
                f"initial_independent_nll={summary['initial_independent_nll']:.6f} "
                f"refined_independent_nll={summary['refined_independent_nll']:.6f}",
                flush=True,
            )
            print(
                f"sample={index} "
                f"initial_P/R/F1={summary['initial_precision']:.6f}/"
                f"{summary['initial_recall']:.6f}/{summary['initial_f1']:.6f} "
                f"refined_P/R/F1={summary['refined_precision']:.6f}/"
                f"{summary['refined_recall']:.6f}/{summary['refined_f1']:.6f} "
                f"initial_edges={summary['initial_edge_count']} "
                f"refined_edges={summary['refined_edge_count']} "
                f"initial_mean_degree={summary['initial_mean_degree']:.4f} "
                f"refined_mean_degree={summary['refined_mean_degree']:.4f}",
                flush=True,
            )
            print(
                f"sample={index} edit_correctness: "
                f"deleted_true={edit_stats['deleted_true_edges']} "
                f"deleted_false={edit_stats['deleted_false_edges']} "
                f"added_true={edit_stats['added_true_edges']} "
                f"added_false={edit_stats['added_false_edges']} "
                f"remove_false_ratio={remove_ratio} "
                f"({edit_stats['remove_false_edges']}/{edit_stats['remove_total']}) "
                f"replace_false_to_true_ratio={replace_ratio} "
                f"({edit_stats['replace_false_to_true']}/{edit_stats['replace_total']})",
                flush=True,
            )
        else:
            print(
                f"sample={index} evaluator={summary['evaluator']} "
                f"initial_selection_{loss_name}={summary[f'initial_selection_{loss_name}']:.6f} "
                f"refined_selection_{loss_name}={summary[f'refined_selection_{loss_name}']:.6f} "
                f"initial_independent_{loss_name}={summary[f'initial_independent_{loss_name}']:.6f} "
                f"refined_independent_{loss_name}={summary[f'refined_independent_{loss_name}']:.6f}",
                flush=True,
            )
        print(
            f"sample={index} completed_windows={summary['completed_windows']}/"
            f"{summary['total_windows']} window_coverage={summary['window_coverage']:.6f} "
            f"evaluated_candidate_pairs={summary['evaluated_candidate_pairs']}/"
            f"{summary['total_possible_pairs']} candidate_pair_coverage={summary['candidate_pair_coverage']:.6f} "
            f"completed_window_passes={summary['completed_window_passes']} "
            f"full_window_coverage_completed={summary['full_window_coverage_completed']}",
            flush=True,
        )
        print(
            f"sample={index} total_evaluations={summary['total_evaluations']} "
            f"incremental_nll_evaluations={summary['incremental_nll_evaluations']} "
            f"full_nll_evaluations={summary['full_nll_evaluations']} "
            f"workers={summary['effective_num_agents']} "
            f"remove_batches_accepted={summary['remove_batches_accepted']} "
            f"remove_edges_accepted={summary['remove_edges_accepted']} "
            f"search_seconds={summary['total_search_seconds']:.3f}",
            flush=True,
        )
        print(
            f"sample={index} completed_rounds={summary['completed_rounds']} "
            f"first_full_window_coverage_round={summary['first_full_window_coverage_round']} "
            f"patience={summary['patience']} final_stale={summary['final_stale']} "
            f"stop_reason={summary['stop_reason']}",
            flush=True,
        )
    write_json(output / "summary.json", {"samples": summaries})
    print(f"Outputs: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
