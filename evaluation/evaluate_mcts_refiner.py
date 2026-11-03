"""Evaluate frozen Parallel Local MCTS + Global Beam Search on discrete graphs."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

# Required by deterministic CUDA matrix multiplication; set before CUDA work.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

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


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def structural_metrics(truth, predicted):
    upper = torch.triu_indices(len(truth), len(truth), 1)
    labels, predictions = truth[upper[0], upper[1]].bool(), predicted[upper[0], upper[1]].bool()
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
            totals[position] += structural_metrics(truth, initial_adjacency(values["initial_logits"], float(threshold)))["f1"]
    if not indices:
        raise ValueError("no validation samples for threshold selection")
    best = int(totals.argmax())
    return float(thresholds[best]), {"split": "validation", "sample_count": len(indices),
                                   "macro_f1": (totals / len(indices)).tolist(),
                                   "thresholds": thresholds.tolist()}


def save_result(output, result):
    output.mkdir(parents=True, exist_ok=False)
    for name in ("initial_adjacency", "refined_adjacency", "beam_history"):
        torch.save(result[name], output / f"{name}.pt")
    for name in ("search_history", "edit_history", "summary"):
        write_json(output / f"{name}.json", result[name])


def evaluate_sample(model, values, query, config, threshold, progress=None):
    pools, ids = split_query_rollouts(query, config.seed)
    initial = initial_adjacency(values["initial_logits"], threshold)
    result = refine_graph(model, initial, values["lagged_correlation"], pools["search"], pools["selection"], config, progress)
    # Construct the independent evaluator only AFTER search and model selection.
    independent = IncrementalDynamicsScorer(model, pools["independent"])
    result["summary"].update({"trajectory_indices": ids, "initial_threshold": threshold,
        "initial_independent_bce": independent.full_score(initial),
        "refined_independent_bce": independent.full_score(result["refined_adjacency"].to(initial.device))})
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "runs/large_discrete_dynamics/best.pt")
    parser.add_argument("--kernel-checkpoint", type=Path, default=PROJECT_ROOT / "runs/small_structural_obs1000/best.pt")
    parser.add_argument("--cache-root", type=Path, default=PROJECT_ROOT / "runs/large_alternating_refinement/initialization_cache")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data_generation/data/large_discrete")
    parser.add_argument("--threshold-checkpoint", type=Path, help="Reuse its validation_initial_threshold; otherwise calibrate on val caches")
    parser.add_argument("--split", default="test_n100", choices=("test_n100", "test_n200", "test_n500", "test_n1000"))
    parser.add_argument("--dynamics", default="threshold", choices=("threshold", "voter", "sis", "ising", "all"))
    parser.add_argument("--sample-limit", type=int, default=None)
    parser.add_argument("--sample-index", type=int, default=None, help="Evaluate one manifest sample index")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--compare-enumeration", action="store_true")
    for name in ("searchers", "top_k", "beam_width", "simulations", "replacement_candidates", "max_rounds", "patience", "coverage_passes", "max_evaluations", "seed"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(SearchConfig(), name))
    for name in ("exploration", "widening", "sparsity"):
        parser.add_argument("--" + name, type=float, default=getattr(SearchConfig(), name))
    parser.add_argument("--method", choices=("mcts", "enumerate"), default="mcts")
    args = parser.parse_args(argv)
    if args.threads < 1 or (args.sample_limit is not None and args.sample_limit < 1):
        parser.error("threads and sample-limit must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    config = SearchConfig(**{name: getattr(args, name) for name in SearchConfig.__dataclass_fields__})
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = SharedDiscreteMarkovGCN(**checkpoint["configuration"]["dynamics_model_config"]).to(device)
    model.load_state_dict(checkpoint["dynamics_model_state_dict"], strict=True)
    model.eval().requires_grad_(False)
    dataset = LargeDiscreteDynamicsDataset(args.split, args.data_root)

    def selected_indices(source):
        return [i for i in range(len(source)) if args.dynamics == "all" or source.sample_metadata(i)["dynamics"] == args.dynamics]

    if args.threshold_checkpoint:
        threshold_checkpoint = torch.load(args.threshold_checkpoint, map_location="cpu", weights_only=False)
        threshold = float(threshold_checkpoint["configuration"]["validation_initial_threshold"])
        threshold_source = {"checkpoint": str(args.threshold_checkpoint.resolve()), "field": "configuration.validation_initial_threshold"}
    else:
        validation = LargeDiscreteDynamicsDataset("validation", args.data_root)
        threshold, threshold_source = select_validation_threshold(validation, selected_indices(validation), args.cache_root, args.kernel_checkpoint)
    output = args.output or PROJECT_ROOT / "runs" / ("mcts_refiner_" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "configuration.json", {"search": asdict(config), "arguments": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "threshold": threshold, "threshold_source": threshold_source,
        "budget_semantics": "Equal upper bound on uncached candidate graph BCE evaluations, including beam trials; parent preparation and selection calls reported separately."})
    summaries = []
    indices = selected_indices(dataset)
    if args.sample_index is not None:
        if args.sample_index not in indices:
            raise ValueError("sample-index must belong to the requested split and dynamics")
        indices = [args.sample_index]
    if args.sample_limit is not None:
        indices = indices[:args.sample_limit]
    for index in indices:
        values = {name: value.to(device) for name, value in load_initialization_cache(args.cache_root, dataset, index, args.kernel_checkpoint).items()}
        query = dataset.load_query_x(index).to(device)
        methods = ("mcts", "enumerate") if args.compare_enumeration else (config.method,)
        for method in methods:
            def progress(row):
                print(f"sample={index} {method} round={row['round']} BCE={row['beam_best_bce']:.6f} coverage={row['pair_coverage']:.3f} evaluations={row['evaluations']}", flush=True)
            result = evaluate_sample(model, values, query, replace(config, method=method), threshold, progress)
            # Ground-truth adjacency is loaded for reporting only after search.
            truth = dataset.load_adjacency(index)
            result["summary"].update({"initial": structural_metrics(truth, result["initial_adjacency"]),
                "refined": structural_metrics(truth, result["refined_adjacency"]),
                "sample_index": index, "relative_path": dataset.sample_metadata(index)["relative_path"],
                "num_nodes": int(values["initial_logits"].shape[0]),
                "source_num_nodes": dataset.sample_metadata(index)["source_num_nodes"],
                "dynamics": dataset.sample_metadata(index)["dynamics"], "method": method})
            save_result(output / f"sample_{index:04d}_{method}", result)
            summaries.append(result["summary"])
    write_json(output / "summary.json", {"samples": summaries})
    print(f"Outputs: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
