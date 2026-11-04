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
    EmpiricalSISTransitionScorer, FrozenTransitionTable, SISTransitions,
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
    for name in ("initial_adjacency", "refined_adjacency"):
        torch.save(result[name], output / f"{name}.pt")
    for name in ("search_history", "agent_history", "global_selection_history",
                 "edit_history", "summary"):
        write_json(output / f"{name}.json", result[name])


def evaluate_sample(model, values, query, config, threshold, progress=None,
                    reporting_adjacency=None, *, evaluator="gnn",
                    empirical_alpha=20.0):
    initial = initial_adjacency(values["initial_logits"], threshold)
    scorer_factory = None
    loss_name = "bce"
    if evaluator == "empirical_sis":
        query_transitions = SISTransitions.from_rollouts(query)
        # Fit exactly once, before any scorer/agent is created. The table and
        # observations are immutable and shared by every Stage-2 scorer.
        transition_table = FrozenTransitionTable.fit(query_transitions, initial, alpha=empirical_alpha)

        def scorer_factory(_trajectories):
            # Every local/global scorer shares the SAME immutable full Query.
            # Mutable statistics, scalar caches and counters remain instance-local.
            return EmpiricalSISTransitionScorer(
                query_transitions, transition_table,
                incremental_nll_enabled=config.incremental_nll_enabled,
            )

        local_query = global_query = query
    else:
        pools, ids = split_query_rollouts(query, config.seed)
        local_query, global_query = pools["search"], pools["selection"]
    # This independent CPU copy is for display only. Ground truth is captured
    # solely by this observer and is never an input to refine_graph or a scorer.
    reporting_graph = initial.detach().cpu().clone() if reporting_adjacency is not None else None

    def report_round(row):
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
        if progress is not None:
            progress(row)

    result = refine_graph(
        model, initial, values["lagged_correlation"], local_query,
        global_query, config, report_round,
        scorer_factory=scorer_factory,
        evaluator="query_fitted_transition" if evaluator == "empirical_sis" else evaluator,
    )
    result["summary"]["initial_threshold"] = threshold
    if evaluator == "empirical_sis":
        result["summary"].update({
            "probability_model": "frozen_empirical_transition_table",
            "probability_fit_graph": "stage1_initial_graph",
            "probability_fit_rollouts": len(query),
            "probability_fit_transition_count": transition_table.transition_count,
            "alpha": empirical_alpha,
            "empirical_alpha": empirical_alpha,
            "frozen_transition_table": {
                "probabilities_next_one": transition_table.probabilities.tolist(),
                "counts_s_k_y": transition_table.counts.tolist(),
                "p_base_by_state": transition_table.p_base.tolist(),
            },
            "nll_reduction": "sum over all nodes and full Query transitions",
            "probability_clip": transition_table.probability_clip,
            "empirical_data_pool": "full_query",
            "empirical_rollout_count": len(query),
            "empirical_susceptible_transitions": query_transitions.healthy_count,
        })
        # Rename observation-only plan fields; the MCTS plan representation and
        # ranking stay unchanged. No dataset-subset loss is reported in this mode.
        for round_record in result["agent_history"]:
            for agent in round_record["agents"]:
                for plan in agent["plans"]:
                    plan["nll"] = plan.pop("search_dynamics_loss")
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
    parser.add_argument("--evaluator", choices=("gnn", "empirical_sis"), default="gnn")
    parser.add_argument("--empirical-alpha", type=float, default=20.0,
                        help="Positive pseudo-count for the full Query/A0 frozen transition table")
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
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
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
                        help="Empirical evaluator: exact endpoint NLL updates; --no-incremental-nll-enabled forces full local scoring")
    for name in ("window_size", "num_agents", "top_k_plans", "mcts_simulations",
                 "max_edit_depth", "patience", "max_evaluations",
                 "replacement_candidates", "seed"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("exploration", "widening"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    args = parser.parse_args(argv)
    if len(set(args.enabled_operations)) != len(args.enabled_operations):
        parser.error("--enabled-operations must not contain duplicates")
    args.enabled_operations = tuple(args.enabled_operations)
    if args.threads < 1 or (args.sample_limit is not None and args.sample_limit < 1):
        parser.error("threads and sample-limit must be positive")
    if not math.isfinite(args.lambda_sparse) or args.lambda_sparse < 0:
        parser.error("--lambda-sparse must be finite and nonnegative; use 0.0 for the ablation")
    if args.evaluator == "empirical_sis" and args.dynamics != "sis":
        parser.error("--evaluator empirical_sis requires --dynamics sis")
    if not math.isfinite(args.empirical_alpha) or args.empirical_alpha <= 0:
        parser.error("--empirical-alpha must be finite and positive")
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
    if args.evaluator == "gnn":
        print(f"[EVAL] Dynamics checkpoint: {args.checkpoint}", flush=True)
    else:
        print(f"[EVAL] Query-fitted transition: CPU, fit once at A0, frozen during search, alpha={args.empirical_alpha}", flush=True)
    print(f"[EVAL] Kernel checkpoint: {args.kernel_checkpoint}", flush=True)
    print(f"[EVAL] Initialization cache: {args.cache_root}", flush=True)
    print(f"[EVAL] Data root: {args.data_root}", flush=True)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device) if args.evaluator == "gnn" else torch.device("cpu")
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
        "evaluator": "query_fitted_transition" if args.evaluator == "empirical_sis" else args.evaluator,
        "empirical_alpha": args.empirical_alpha if args.evaluator == "empirical_sis" else None,
        "empirical_data_pool": "full_query" if args.evaluator == "empirical_sis" else None,
        "dynamics_checkpoint_used": str(args.checkpoint) if args.evaluator == "gnn" else None,
        "budget_semantics": (
            "All Stage-2 graph loss computations, including search contexts, uncached agent "
            "candidates, global selection and post-acceptance full evaluations. "
            "Each round first reserves K*n*(n+1)/2+n global calls and enough local scores "
            "for a first complete rollout per nonempty agent. K is reduced before agent count. "
            "Unused reservations are released. One evaluation is reserved for final search "
            "reporting. "
            + ("Full Query/A0 fits one frozen transition table; all evaluations use full Query." if args.evaluator == "empirical_sis"
               else "Independent reporting is separate.")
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
        query = dataset.load_query_x(index).to(device)
        # Truth is read early ONLY for per-round observation, never search input.
        truth = dataset.load_adjacency(index)

        def progress(row):
            loss_label = "BCE" if row["evaluator_loss_name"] == "bce" else row["evaluator_loss_name"]
            loss_key = "nll" if args.evaluator == "empirical_sis" else "selection_dynamics_loss"
            loss_display = "NLL" if args.evaluator == "empirical_sis" else "selection_BCE"
            accepted_operations = {
                operation: sum(edit["operation"] == operation
                               for sequence in row["accepted_edit_sequences"] for edit in sequence)
                for operation in ("ADD", "REMOVE", "REPLACE")
            }
            edge_display = f"edges={row['edge_count']} " if args.evaluator == "empirical_sis" else ""
            round_progress.set_description(f"sample={index} round={row['round']} eval budget", refresh=False)
            round_progress.set_postfix({
                "P": f"{row['reporting_precision']:.4f}",
                "R": f"{row['reporting_recall']:.4f}",
                "F1": f"{row['reporting_f1']:.4f}",
                loss_label: f"{row[loss_key]:.6f}",
                "stale": f"{row['final_stale']}/{row['patience']}",
            }, refresh=False)
            round_progress.update(row["evaluations"] - round_progress.n)
            tqdm.write(
                f"sample={index} round={row['round']} "
                f"Precision={row['reporting_precision']:.6f} "
                f"Recall={row['reporting_recall']:.6f} F1={row['reporting_f1']:.6f} "
                f"{loss_display}={row[loss_key]:.6f} "
                f"{edge_display}"
                f"objective={row['global_objective']:.6f} "
                f"accepted_plans={row['accepted_plan_count']} "
                f"accepted_ADD={accepted_operations['ADD']} "
                f"accepted_REMOVE={accepted_operations['REMOVE']} "
                f"accepted_REPLACE={accepted_operations['REPLACE']} "
                f"windows={row['completed_windows']}/{row['total_windows']} "
                f"window_coverage={row['window_coverage']:.3f} "
                f"candidate_pairs={row['evaluated_candidate_pairs']}/{row['total_possible_pairs']} "
                f"candidate_pair_coverage={row['candidate_pair_coverage']:.3f} "
                f"agents={row['effective_num_agents']} K={row['effective_top_k']} "
                f"local={row['local_search_budget_used']}/{row['local_search_budget_reserved']} "
                f"global={row['global_selection_budget_used']}/{row['global_selection_budget_reserved']} "
                f"unused_reserved={row['unused_reserved_budget']} "
                f"stale={row['final_stale']}/{row['patience']} "
                f"evaluations={row['evaluations']}/{row['total_evaluation_budget']}",
            )

        # Round count is unbounded; show actual Stage-2 evaluation budget usage.
        with tqdm(total=config.max_evaluations, desc=f"sample={index} eval budget",
                  unit="eval", dynamic_ncols=True) as round_progress:
            result = evaluate_sample(
                model, values, query, config, threshold, progress,
                reporting_adjacency=truth,
                evaluator=args.evaluator, empirical_alpha=args.empirical_alpha,
            )
            round_progress.update(result["summary"]["total_evaluations"] - round_progress.n)
            round_progress.set_description(f"sample={index} eval budget ({result['summary']['stop_reason']})")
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
        if args.evaluator == "empirical_sis":
            result["summary"].update({
                **{f"initial_{name}": value for name, value in initial_metrics.items()},
                **{f"refined_{name}": value for name, value in refined_metrics.items()},
                "initial_edge_count": int(result["initial_adjacency"].sum()) // 2,
                "refined_edge_count": int(result["refined_adjacency"].sum()) // 2,
            })
        save_result(output / f"sample_{index:04d}", result)
        summaries.append(result["summary"])
        summary = result["summary"]
        loss_name = summary["evaluator_loss_name"]
        if args.evaluator == "empirical_sis":
            print(
                f"sample={index} evaluator=query_fitted_transition empirical_data_pool=full_query "
                f"empirical_rollout_count={summary['empirical_rollout_count']} "
                f"alpha={summary['empirical_alpha']} "
                f"initial_nll={summary['initial_nll']:.6f} "
                f"refined_nll={summary['refined_nll']:.6f}",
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
            f"sample={index} total_evaluation_budget={summary['total_evaluation_budget']} "
            f"reservation_accounting=cumulative_round_reservations "
            f"local_search_budget_reserved={summary['local_search_budget_reserved']} "
            f"global_selection_budget_reserved={summary['global_selection_budget_reserved']} "
            f"local_search_budget_used={summary['local_search_budget_used']} "
            f"global_selection_budget_used={summary['global_selection_budget_used']} "
            f"unused_reserved_budget={summary['unused_reserved_budget']} "
            f"unspent_evaluation_budget={summary['unspent_evaluation_budget']} "
            f"effective_num_agents={summary['effective_num_agents']} "
            f"effective_top_k={summary['effective_top_k']} budget_exhausted={summary['budget_exhausted']}",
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
