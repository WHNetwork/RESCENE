#!/usr/bin/env python3
"""Independent frozen P(y|x,k) diagnostics for SIS, Ising, Voter and Threshold.

Read raw large-discrete Query data and existing Stage-1 initialization caches.
Select ONE threshold on all four dynamics in validation using the official
select_validation_threshold implementation. For each selected target sample,
recover A0, fit the existing NumPy CPU probability table once on full Query +
A0, freeze it, and evaluate single-edge counterfactuals with the same scorer.
Target ground truth is used only for offline structure metrics and edge labels.
NLL and Brier are in-sample metrics, not independent generalization estimates.

Defaults target the supplied /home/wh/Rescene data/cache/checkpoint locations.
--sample-limit is per dynamics (None = all); it never limits validation samples.
Missing validation cache files are listed and excluded only after checking for
misplaced matching files; each dynamics must retain validation samples. Target
cache files and all cache metadata must remain valid; they are never skipped.
No simulations, training, search, cache generation or model inference are run.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DYNAMICS = ("sis", "ising", "voter", "threshold")
CATEGORIES = ("remove_true_existing_edge", "remove_false_positive_edge",
              "add_true_missing_edge", "add_false_missing_edge")
NORMALIZED_STATISTICS = ("mean_delta_nll_per_transition", "median_delta_nll_per_transition",
                         "std_delta_nll_per_transition")

def to_numpy(value, name: str) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError(f"{name} must be a square 2-D adjacency matrix; got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    if not np.all((array == 0) | (array == 1)):
        raise ValueError(f"{name} must be binary")
    if not np.array_equal(array, array.T):
        raise ValueError(f"{name} must be symmetric")
    if np.any(np.diag(array) != 0):
        raise ValueError(f"{name} must have a zero diagonal")
    return array.astype(np.uint8, copy=False)


def structural_counts(truth: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    n = len(truth)
    upper = np.triu_indices(n, 1)
    y = truth[upper].astype(bool)
    p = prediction[upper].astype(bool)
    tp = int(np.count_nonzero(y & p))
    fp = int(np.count_nonzero(~y & p))
    fn = int(np.count_nonzero(y & ~p))
    tn = int(np.count_nonzero(~y & ~p))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return {
        "nodes": n,
        "edges": int(prediction.sum(dtype=np.int64) // 2),
        "true_edges": int(truth.sum(dtype=np.int64) // 2),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": precision, "recall": recall, "f1": f1,
    }


def state_nll_components(transitions, table, counts: np.ndarray,
                         nodes: list[int] | None = None) -> dict[str, float]:
    if nodes is None:
        nodes = list(range(transitions.current.shape[1]))
        selected_counts = counts
    else:
        # Accept either the full [transitions, N] count matrix or the local
        # [transitions, len(nodes)] endpoint slice used for one-edge deltas.
        selected_counts = counts if counts.shape[1] == len(nodes) else counts[:, nodes]
    states = transitions.current[:, nodes].astype(np.int64)
    following = transitions.following[:, nodes]
    k = selected_counts.astype(np.int64)
    log_one, log_zero, _ = table.lookup(states, k)
    losses = -np.where(following, log_one, log_zero)
    return {
        "current_state_0": float(losses[states == 0].sum()),
        "current_state_1": float(losses[states == 1].sum()),
        "total": float(losses.sum()),
    }


def edge_state_delta(transitions, table, prepared, u: int, v: int,
                     sign: int) -> dict[str, float]:
    """
    Exact state-wise NLL change for one undirected edge edit. This mirrors the
    repository scorer's sparse update: changing (u,v) changes only the state-one
    neighbor counts of endpoint u and endpoint v.
    """
    nodes = [u, v]
    base_counts = prepared.payload.counts[:, nodes]
    candidate_counts = base_counts.copy()
    candidate_counts[:, 0] += sign * transitions.current[:, v]
    candidate_counts[:, 1] += sign * transitions.current[:, u]

    before = state_nll_components(transitions, table, prepared.payload.counts, nodes)
    after = state_nll_components(transitions, table, candidate_counts, nodes)
    return {
        "current_state_0": after["current_state_0"] - before["current_state_0"],
        "current_state_1": after["current_state_1"] - before["current_state_1"],
        "sum": after["total"] - before["total"],
    }


def table_diagnostics(table, minimum_bin_support: int = 20) -> tuple[dict, list[dict]]:
    """Expand compact observed keys only for export; missing keys use lookup fallback."""
    n = table.num_nodes
    support = np.zeros((2, n), dtype=np.int64)
    counts = np.zeros((2, n, 2), dtype=np.int64)
    support.reshape(-1)[table.feature_keys] = table.support_counts
    counts.reshape(-1, 2)[table.feature_keys] = table.counts
    states = np.repeat(np.arange(2), n)
    ks = np.tile(np.arange(n), 2)
    log_one, _, _ = table.lookup(states, ks)
    probabilities = np.exp(log_one).reshape(2, n)
    rows, state_results = [], {}
    for state in (0, 1):
        weights, probs = support[state], probabilities[state]
        occupied = weights > 0
        supported = weights >= minimum_bin_support
        mean = float(np.average(probs[occupied], weights=weights[occupied])) if occupied.any() else None
        std = (float(np.sqrt(np.average((probs[occupied] - mean) ** 2, weights=weights[occupied])))
               if occupied.any() else None)
        differences = np.diff(probs)
        adjacent = supported[:-1] & supported[1:]
        ranges = []
        # Fixed k intervals are descriptive; every individual bin is also exported.
        for lower in range(0, n, 10):
            upper = min(lower + 10, n)
            ranges.append({"k_min": lower, "k_max": upper - 1,
                           "observations": int(weights[lower:upper].sum()),
                           "occupied_bins": int(occupied[lower:upper].sum()),
                           "minimum_support_bins": int(supported[lower:upper].sum()),
                           "possible_bins": upper - lower})
        state_results[str(state)] = {
            "total_observations": int(weights.sum()), "possible_k_bins": n,
            "occupied_k_bins": int(occupied.sum()),
            "unobserved_k_bins": int((~occupied).sum()),
            "low_support_k_bins": int((occupied & ~supported).sum()),
            "k_bins_with_minimum_support": int(supported.sum()),
            "bin_coverage": float(occupied.mean()),
            "minimum_support_bin_coverage": float(supported.mean()),
            "weighted_probability_mean": mean, "weighted_probability_std": std,
            "probability_min_observed": float(probs[occupied].min()) if occupied.any() else None,
            "probability_max_observed": float(probs[occupied].max()) if occupied.any() else None,
            "observed_probability_range": float(np.ptp(probs[occupied])) if occupied.any() else None,
            "supported_adjacent_pairs": int(adjacent.sum()),
            "supported_adjacent_increases": int((adjacent & (differences > 0)).sum()),
            "supported_adjacent_decreases": int((adjacent & (differences < 0)).sum()),
            "fallback_probability": float(np.exp(table.log_base_one[state])),
            "k_intervals": ranges,
        }
        raw = counts[state, occupied, 1] / weights[occupied]
        state_results[str(state)]["weighted_absolute_smoothing_difference"] = (
            float(np.average(np.abs(probs[occupied] - raw), weights=weights[occupied]))
            if occupied.any() else None)
        state_results[str(state)]["probability_intervals"] = [
            {"probability_min": lower / 10, "probability_max": (lower + 1) / 10,
             "upper_endpoint_inclusive": lower == 9,
             "observations": int(weights[(probs >= lower / 10) &
                 ((probs < (lower + 1) / 10) if lower < 9 else (probs <= 1))].sum()),
             "observed_bins": int((occupied & (probs >= lower / 10) &
                 ((probs < (lower + 1) / 10) if lower < 9 else (probs <= 1))).sum())}
            for lower in range(10)]
        for k in range(n):
            total = int(weights[k])
            rows.append({"x": state, "k": k, "observations": total,
                         "next_zero_count": int(counts[state, k, 0]),
                         "next_one_count": int(counts[state, k, 1]),
                         "observations_for_k_all_states": int(support[:, k].sum()),
                         "raw_empirical_probability": float(counts[state, k, 1] / total) if total else None,
                         "frozen_probability": float(probs[k]),
                         "smoothed_minus_raw_probability": (
                             float(probs[k] - counts[state, k, 1] / total) if total else None),
                         "minimum_bin_support_met": bool(supported[k]),
                         "low_support": bool(occupied[k] and not supported[k]),
                         "uses_fallback": not bool(occupied[k])})
    return {"minimum_bin_support": minimum_bin_support, "states": state_results,
            "possible_feature_bins": 2 * n, "observed_feature_bins": len(table.feature_keys),
            "bin_coverage": len(table.feature_keys) / (2 * n),
            "coverage_definition": "observed (x,k) / (2*N), k=0..N-1; includes unobserved high k",
            "weighted_statistics_population": "all observed bins, weighted by observation count",
            "interpretation": "Variation and signed adjacent differences are descriptive, not validity tests",
            "fallback_rule": "Only unobserved keys use p_base; low-support observed keys remain smoothed"}, rows

def sample_edges(indices: tuple[np.ndarray, np.ndarray], limit: int,
                 rng: np.random.Generator) -> list[tuple[int, int]]:
    us, vs = indices
    count = len(us)
    if count == 0:
        return []
    if count > limit:
        chosen = rng.choice(count, size=limit, replace=False)
        return [(int(us[i]), int(vs[i])) for i in chosen]
    return [(int(u), int(v)) for u, v in zip(us, vs)]


def counterfactual_for_graph(base: np.ndarray, truth: np.ndarray,
                              transitions, table, scorer, prepared,
                              sample_limit: int, seed: int) -> tuple[dict, list[dict]]:
    from modeling.mcts_refiner import Edit
    n = len(base)
    transition_observations = transitions.current.size
    upper = np.triu_indices(n, 1)
    predicted = base[upper].astype(bool)
    labels = truth[upper].astype(bool)

    # `predicted` and `labels` are 1-D masks over the upper triangle.
    # Convert each mask back to a pair of endpoint-index arrays (u, v).
    upper_u, upper_v = upper

    def endpoints(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return upper_u[mask], upper_v[mask]

    category_indices = {
        "remove_true_existing_edge": (
            endpoints(predicted & labels), -1, +1,
        ),
        "remove_false_positive_edge": (
            endpoints(predicted & ~labels), -1, -1,
        ),
        "add_true_missing_edge": (
            endpoints(~predicted & labels), +1, -1,
        ),
        "add_false_missing_edge": (
            endpoints(~predicted & ~labels), +1, +1,
        ),
    }

    baseline_nll = float(prepared.loss)

    rng = np.random.default_rng(seed)
    category_results: dict[str, Any] = {}
    sample_rows: list[dict] = []

    for category, (indices, sign, expected_sign) in category_indices.items():
        edges = sample_edges(indices, sample_limit, rng)
        deltas, delta_s0, delta_s1 = [], [], []
        for u, v in edges:
            edit = Edit("REMOVE", old=(u, v)) if sign < 0 else Edit("ADD", new=(u, v))
            candidate_nll = float(scorer.score_edits(prepared, (edit,)))
            delta_nll = candidate_nll - baseline_nll
            state_delta = edge_state_delta(
                transitions, table, prepared, u, v, sign
            )
            deltas.append(delta_nll)
            delta_s0.append(state_delta["current_state_0"])
            delta_s1.append(state_delta["current_state_1"])

            sample_rows.append({
                "base_graph": "initial",
                "category": category,
                "u": u, "v": v,
                "delta_nll": delta_nll,
                "delta_nll_per_transition": delta_nll / transition_observations,
                "delta_nll_current_state_0": state_delta["current_state_0"],
                "delta_nll_current_state_1": state_delta["current_state_1"],
                "component_sum_error": delta_nll - state_delta["sum"],
            })

        values = np.asarray(deltas, dtype=np.float64)
        s0_values = np.asarray(delta_s0, dtype=np.float64)
        s1_values = np.asarray(delta_s1, dtype=np.float64)
        if len(values):
            correct_fraction = float(np.mean(values * expected_sign > 0))
            category_results[category] = {
                "available_edges": int(len(indices[0])),
                "sampled_edges": int(len(values)),
                "expected_delta_sign": "positive" if expected_sign > 0 else "negative",
                "mean_delta_nll": float(values.mean()),
                "median_delta_nll": float(np.median(values)),
                "std_delta_nll": float(values.std()),
                "mean_delta_nll_per_transition": float(values.mean()) / transition_observations,
                "median_delta_nll_per_transition": float(np.median(values)) / transition_observations,
                "std_delta_nll_per_transition": float(values.std()) / transition_observations,
                "min_delta_nll": float(values.min()),
                "max_delta_nll": float(values.max()),
                "correct_direction_fraction": correct_fraction,
                "mean_delta_nll_current_state_0": float(s0_values.mean()),
                "mean_delta_nll_current_state_1": float(s1_values.mean()),
                "median_delta_nll_current_state_0": float(np.median(s0_values)),
                "median_delta_nll_current_state_1": float(np.median(s1_values)),
            }
        else:
            category_results[category] = {
                "available_edges": int(len(indices[0])),
                "sampled_edges": 0,
                "expected_delta_sign": "positive" if expected_sign > 0 else "negative",
                **{key: None for key in ("mean_delta_nll", "median_delta_nll", "std_delta_nll",
                    "mean_delta_nll_per_transition", "median_delta_nll_per_transition",
                    "std_delta_nll_per_transition",
                    "min_delta_nll", "max_delta_nll", "correct_direction_fraction",
                    "mean_delta_nll_current_state_0", "mean_delta_nll_current_state_1",
                    "median_delta_nll_current_state_0", "median_delta_nll_current_state_1")},
                "note": "No edges in this category for this base graph.",
            }

    remove_true = category_results["remove_true_existing_edge"]
    remove_false = category_results["remove_false_positive_edge"]
    add_true = category_results["add_true_missing_edge"]
    add_false = category_results["add_false_missing_edge"]

    def median_or_none(item):
        return item.get("median_delta_nll")

    removal_separation = None
    if median_or_none(remove_true) is not None and median_or_none(remove_false) is not None:
        removal_separation = median_or_none(remove_true) - median_or_none(remove_false)
    addition_separation = None
    if median_or_none(add_true) is not None and median_or_none(add_false) is not None:
        addition_separation = median_or_none(add_false) - median_or_none(add_true)

    return {
        "baseline_nll_recomputed": baseline_nll,
        "mean_nll_per_transition": baseline_nll / transitions.current.size,
        "counterfactual_categories": category_results,
        "median_separation": {
            "remove_true_median_minus_remove_false_median": removal_separation,
            "add_false_median_minus_add_true_median": addition_separation,
            "removal_separation_per_transition": (
                removal_separation / transition_observations if removal_separation is not None else None),
            "addition_separation_per_transition": (
                addition_separation / transition_observations if addition_separation is not None else None),
        },
    }, sample_rows


def query_graph_diagnostics(transitions, table, prepared, minimum_bin_support: int) -> dict:
    """Reuse frozen lookup logs for decomposition/Brier; total NLL comes from scorer."""
    state_losses = {str(state): 0.0 for state in (0, 1)}
    usage = {str(state): Counter() for state in (0, 1)}
    minima = {str(state): None for state in (0, 1)}
    brier_sum = 0.0
    for start in range(0, table.num_nodes, 64):
        stop = min(start + 64, table.num_nodes)
        current = transitions.current[:, start:stop].astype(np.int64)
        following = transitions.following[:, start:stop]
        log_one, log_zero, support = table.lookup(current, prepared.payload.counts[:, start:stop])
        brier_sum += float(((np.exp(log_one) - following) ** 2).sum())
        losses = -np.where(following, log_one, log_zero)
        for state in (0, 1):
            key = str(state)
            selected = support[current == state]
            state_losses[key] += float(losses[current == state].sum())
            usage[key].update({"observations": int(selected.size),
                "fallback_lookups": int((selected == 0).sum()),
                "low_support_lookups": int(((selected > 0) & (selected < minimum_bin_support)).sum()),
                "minimum_support_lookups": int((selected >= minimum_bin_support).sum()),
                "observed_bin_lookups": int((selected > 0).sum()),
                "support_sum": int(selected.sum())})
            if selected.size:
                value = int(selected.min())
                minima[key] = value if minima[key] is None else min(minima[key], value)
    total = transitions.current.size
    for state in ("0", "1"):
        count = usage[state]["observations"]
        usage[state]["mean_lookup_support"] = usage[state]["support_sum"] / count if count else None
        usage[state]["minimum_lookup_support"] = minima[state]
        usage[state]["fallback_lookup_fraction"] = usage[state]["fallback_lookups"] / count if count else None
    return {
        "metric_scope": "in-sample full Query used for fitting; not independent generalization",
        "NLL": float(prepared.loss), "mean_NLL_per_transition": float(prepared.loss) / total,
        "Brier_score": brier_sum / total, "transition_observations": total,
        "minimum_bin_support": minimum_bin_support,
        "nll_state_decomposition": {"current_state_0": state_losses["0"],
            "current_state_1": state_losses["1"], "total": sum(state_losses.values())},
        "lookup_usage_by_state": {key: dict(value) for key, value in usage.items()},
        "fallback_lookup_fraction": sum(value["fallback_lookups"] for value in usage.values()) / total,
    }


def select_sample_indices(dataset, requested_dynamics: tuple[str, ...], limit: int | None) -> list[int]:
    """Select in manifest order, applying the limit independently to each dynamics."""
    counts = Counter()
    indices = []
    for index in range(len(dataset)):
        dynamics = dataset.sample_metadata(index)["dynamics"]
        if dynamics not in DYNAMICS:
            raise ValueError(f"Unsupported dynamics at {dataset.split} sample {index}: {dynamics}")
        if dynamics in requested_dynamics and (limit is None or counts[dynamics] < limit):
            indices.append(index)
            counts[dynamics] += 1
    missing = [key for key in requested_dynamics if counts[key] == 0]
    if missing:
        raise ValueError(f"No samples for requested dynamics {missing} in split {dataset.split!r}")
    return indices


def audit_initialization_cache_paths(dataset, indices: list[int], cache_root: Path,
                                     allow_missing_validation: bool = False) -> tuple[list[int], dict]:
    """Use the official path mapping and report detected root/layout conflicts.

    Inspect filenames only, without tensor deserialization or cache mutation.
    The official loader subsequently validates metadata/checkpoint identity.
    Only genuinely absent validation files may be excluded from calibration.
    """
    from data_loading.initialization_cache import initialization_cache_path

    if allow_missing_validation and dataset.split != "validation":
        raise ValueError("Missing-cache filtering is allowed only for validation threshold calibration")
    root = cache_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Initialization cache root does not exist or is not a directory: {root}. "
                                "Check --cache-root and the server mount; no samples were skipped.")
    records, valid_indices, missing_records = [], [], []
    for index in indices:
        metadata = dataset.sample_metadata(index)
        expected = initialization_cache_path(root, dataset, index)
        record = {"sample_index": index, "split": metadata["split"],
            "dynamics": metadata["dynamics"], "relative_path": metadata["relative_path"],
            "expected_cache_path": str(expected), "exists": expected.is_file()}
        records.append(record)
        if record["exists"]:
            valid_indices.append(index)
        else:
            missing_records.append(record)
    # A relocated/nested cache root or case-mismatched filename is a mapping
    # error, not permission to discard a validation sample. Do not choose another
    # cache/checkpoint silently. Exclude identical graph names in other splits.
    misplaced = []
    if missing_records:
        requested = {(Path(record["relative_path"]).stem.casefold(), record["dynamics"].casefold())
                     for record in missing_records}
        alternatives = {}
        for candidate in root.rglob("*.[pP][tT]"):
            if not candidate.is_file():
                continue
            key = (candidate.parent.name.casefold(), candidate.stem.casefold())
            if key not in requested:
                continue
            parts = [part.casefold() for part in candidate.relative_to(root).parts[:-2]]
            if dataset.split.casefold() in parts or root.name.casefold() == dataset.split.casefold():
                alternatives.setdefault(key, []).append(str(candidate))
        for record in missing_records:
            key = (Path(record["relative_path"]).stem.casefold(), record["dynamics"].casefold())
            if key in alternatives:
                misplaced.append({**record, "matching_paths": alternatives[key]})
    if misplaced:
        raise ValueError("Initialization cache path mapping/layout mismatch; no missing files were skipped. "
            "Check --cache-root, split/family directory levels and filename case. Matching graph/dynamics "
            "files must use the official relative path and pass the official loader metadata checks:\n" +
            json.dumps(misplaced, indent=2, ensure_ascii=False))
    requested_counts = Counter(record["dynamics"] for record in records)
    valid_counts = Counter(dataset.sample_metadata(index)["dynamics"] for index in valid_indices)
    missing_counts = Counter(record["dynamics"] for record in missing_records)
    audit = {"cache_root": str(root), "split": dataset.split,
        "path_rule": "cache_root / Path(metadata.relative_path).with_suffix('') / (metadata.dynamics + '.pt')",
        "file_names": [f"{dynamics}.pt" for dynamics in DYNAMICS],
        "requested_count": len(indices), "existing_file_count": len(valid_indices),
        "missing_count": len(missing_records),
        "requested_counts_by_dynamics": {key: requested_counts[key] for key in DYNAMICS},
        "existing_counts_by_dynamics": {key: valid_counts[key] for key in DYNAMICS},
        "missing_counts_by_dynamics": {key: missing_counts[key] for key in DYNAMICS},
        "missing_samples": missing_records, "sample_paths": records,
        "metadata_validation": "performed by load_initialization_cache; errors are never skipped"}
    if not allow_missing_validation and missing_records:
        raise FileNotFoundError("Target samples cannot be skipped: missing initialization cache files. "
            "Check --cache-root and cache contents; this script does not regenerate caches:\n" +
            json.dumps(audit, indent=2, ensure_ascii=False))
    if allow_missing_validation:
        print("[VALIDATION CACHE] existing/missing per dynamics: " + ", ".join(
            f"{key}={valid_counts[key]}/{missing_counts[key]}" for key in DYNAMICS), flush=True)
        for record in missing_records:
            print(f"[MISSING VALIDATION CACHE] index={record['sample_index']} "
                  f"dynamics={record['dynamics']} relative_path={record['relative_path']} "
                  f"expected={record['expected_cache_path']}", file=sys.stderr)
        absent = [key for key in DYNAMICS if valid_counts[key] == 0]
        if absent:
            raise ValueError(f"Cannot calibrate a unified threshold: no validation cache files for {absent}. "
                "Check the cache root/layout before treating this as missing data:\n" +
                json.dumps(audit, indent=2, ensure_ascii=False))
    return valid_indices, audit


def analyze_sample(dataset, index: int, threshold: float, args) -> tuple[dict, dict]:
    from data_loading.initialization_cache import initialization_cache_path, load_initialization_cache
    from modeling.mcts_refiner import initial_adjacency
    from modeling.empirical_sis_scorer import (
        EmpiricalLocalTransitionScorer, FrozenLocalTransitionTable, LocalTransitions,
    )

    metadata = dataset.sample_metadata(index)
    values = load_initialization_cache(args.cache_root, dataset, index, args.kernel_checkpoint)
    initial = to_numpy(initial_adjacency(values["initial_logits"].detach().cpu(), threshold), "initial")
    del values
    query = dataset.load_query_x(index).detach().cpu()
    query_shape = list(query.shape)
    transitions = LocalTransitions.from_rollouts(query, device="cpu")
    del query
    if initial.shape != (transitions.current.shape[1], transitions.current.shape[1]):
        raise ValueError(f"{metadata['relative_path']} ({metadata['dynamics']}): A0/Query node mismatch")
    # The ONLY fit call: this sample's full Query + A0, before reading target labels.
    # Existing fit returns read-only arrays; every candidate shares this exact table.
    table = FrozenLocalTransitionTable.fit(
        transitions, initial, alpha=args.empirical_alpha, chunk_size=args.empirical_fit_chunk_size)
    scorer = EmpiricalLocalTransitionScorer(transitions, table)
    prepared = scorer.prepare(initial)
    query_metrics = query_graph_diagnostics(transitions, table, prepared, args.minimum_bin_support)
    table_metrics, probability_rows = table_diagnostics(table, args.minimum_bin_support)
    truth = to_numpy(dataset.load_adjacency(index), "offline_truth")
    if truth.shape != initial.shape:
        raise ValueError(f"{metadata['relative_path']} ({metadata['dynamics']}): truth/A0 node mismatch")
    counterfactuals, counterfactual_rows = counterfactual_for_graph(
        initial, truth, transitions, table, scorer, prepared, args.sample_per_category, args.seed + index)
    report = {
        "input": {"dynamics": metadata["dynamics"], "split": metadata["split"], "sample_index": index,
            "relative_path": metadata["relative_path"],
            "data_path": str(dataset.data_root / str(metadata["relative_path"])),
            "cache_path": str(initialization_cache_path(args.cache_root, dataset, index)),
            "num_nodes": len(initial), "query_shape": query_shape,
            "transition_observations": transitions.current.size,
            "threshold": threshold, "counterfactual_seed": args.seed + index},
        "metadata": metadata,
        "probability_model": {"backend": "NumPy CPU", "fit_source": "Full Query",
            "form": "P(y|x,k)",
            "features": ["current_state", "neighbor_state_one_count"],
            "fit_structure": "Initial A0", "fit_count": 1, "frozen_after_fit": True,
            "alpha": table.alpha, "probability_clip": table.probability_clip,
            "fit_chunk_size": args.empirical_fit_chunk_size,
            "statistics_backend": table.statistics_backend, "table_storage_bytes": table.storage_bytes},
        "initial_structure": structural_counts(truth, initial),
        "query_metrics": query_metrics, "transition_table": table_metrics,
        "counterfactual_nll": counterfactuals,
    }
    return report, {"probability_table_diagnostics": probability_rows,
                    "counterfactual_samples": counterfactual_rows}


def operation_direction_accuracy(categories: dict, names: tuple[str, str]) -> float | None:
    """Within a sample, balance the two edge classes; require both to be observed."""
    values = [categories[name]["correct_direction_fraction"] for name in names]
    return float(np.mean(values)) if all(value is not None for value in values) else None


def comparison_metrics(report: dict) -> dict:
    structure, query = report["initial_structure"], report["query_metrics"]
    table, cf = report["transition_table"], report["counterfactual_nll"]
    categories, separation = cf["counterfactual_categories"], cf["median_separation"]
    metrics = {"Initial F1": structure["f1"], "Mean NLL": query["mean_NLL_per_transition"],
        "Brier Score": query["Brier_score"], "Probability Table Coverage": table["bin_coverage"],
        "Fallback Fraction": query["fallback_lookup_fraction"],
        "REMOVE Correct Direction": operation_direction_accuracy(categories, CATEGORIES[:2]),
        "ADD Correct Direction": operation_direction_accuracy(categories, CATEGORIES[2:]),
        "Removal Separation": separation["remove_true_median_minus_remove_false_median"],
        "Addition Separation": separation["add_false_median_minus_add_true_median"],
        "removal_separation_per_transition": separation["removal_separation_per_transition"],
        "addition_separation_per_transition": separation["addition_separation_per_transition"]}
    for category in CATEGORIES:
        for statistic in ("correct_direction_fraction", "mean_delta_nll", "median_delta_nll",
                          "std_delta_nll", *NORMALIZED_STATISTICS):
            metrics[f"{category}.{statistic}"] = categories[category][statistic]
    return metrics


def validate_comparison_scale(reports: list[dict]) -> None:
    """Keep the target comparison homogeneous; validation is never included here."""
    reference = reports[0]["input"]
    errors = []
    for report in reports[1:]:
        sample = report["input"]
        for field in ("split", "num_nodes", "query_shape"):
            if sample[field] != reference[field]:
                errors.append(f"{sample['data_path']} ({sample['dynamics']}, index={sample['sample_index']}): "
                    f"{field}={sample[field]!r}; reference {reference['data_path']} "
                    f"({reference['dynamics']}, index={reference['sample_index']}): {field}={reference[field]!r}")
    if errors:
        raise ValueError("Cannot aggregate inconsistent experiment scales:\n" + "\n".join(errors))


def dynamics_comparison(reports: list[dict]) -> list[dict]:
    validate_comparison_scale(reports)
    metrics = [comparison_metrics(report) for report in reports]
    counts = Counter(report["input"]["dynamics"] for report in reports)
    count_row = {"metric": "Sample Count"}
    for dynamics in DYNAMICS:
        count_row.update({dynamics: str(counts[dynamics]), f"{dynamics}_mean": counts[dynamics],
            f"{dynamics}_std": 0.0 if counts[dynamics] else None,
            f"{dynamics}_valid_samples": counts[dynamics], f"{dynamics}_total_samples": counts[dynamics]})
    rows = [count_row]
    for metric in metrics[0]:
        row = {"metric": metric}
        for dynamics in DYNAMICS:
            values = [value[metric] for report, value in zip(reports, metrics)
                      if report["input"]["dynamics"] == dynamics and value[metric] is not None]
            mean, std = (float(np.mean(values)), float(np.std(values))) if values else (None, None)
            row.update({dynamics: f"{mean:.10g} +/- {std:.10g}" if values else "unavailable",
                f"{dynamics}_mean": mean, f"{dynamics}_std": std,
                f"{dynamics}_valid_samples": len(values), f"{dynamics}_total_samples": counts[dynamics]})
        rows.append(row)
    return rows


def sample_metrics(report: dict) -> dict:
    query, structure = report["query_metrics"], report["initial_structure"]
    row = {**report["input"], **comparison_metrics(report),
        "edge_count": structure["edges"], "TP": structure["TP"], "FP": structure["FP"],
        "FN": structure["FN"], "precision": structure["precision"], "recall": structure["recall"],
        "Full Query NLL": query["NLL"],
        "NLL current state 0": query["nll_state_decomposition"]["current_state_0"],
        "NLL current state 1": query["nll_state_decomposition"]["current_state_1"]}
    for state in ("0", "1"):
        for field, value in query["lookup_usage_by_state"][state].items():
            row[f"state_{state}_{field}"] = value
        for field in ("occupied_k_bins", "low_support_k_bins", "unobserved_k_bins", "k_bins_with_minimum_support"):
            row[f"state_{state}_{field}"] = report["transition_table"]["states"][state][field]
    for category in CATEGORIES:
        values = report["counterfactual_nll"]["counterfactual_categories"][category]
        for field in ("available_edges", "sampled_edges", "min_delta_nll", "max_delta_nll",
                      "mean_delta_nll_current_state_0", "mean_delta_nll_current_state_1",
                      "median_delta_nll_current_state_0", "median_delta_nll_current_state_1"):
            row[f"{category}.{field}"] = values[field]
    return row


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(output_dir: Path, reports: list[dict], tables: list[dict], comparison: list[dict]) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        reason = f"matplotlib unavailable; plots were not generated: {error}"
        print(reason, file=sys.stderr)
        return {"available": False, "reason": reason}
    colors = dict(zip(DYNAMICS, ("tab:blue", "tab:orange", "tab:green", "tab:red")))
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    labeled = set()
    for report, data in zip(reports, tables):
        dynamics = report["input"]["dynamics"]
        for state, ax in enumerate(axes):
            rows = [row for row in data["probability_table_diagnostics"] if row["x"] == state]
            first = (dynamics, state) not in labeled
            # Dashed: COMPLETE lookup curve, including smoothed observed and fallback unobserved bins.
            # Scatter: only frozen probabilities with actual observation support.
            ax.plot([row["k"] for row in rows], [row["frozen_probability"] for row in rows],
                color=colors[dynamics], alpha=.25, linestyle="--",
                label=f"{dynamics}: full lookup (smoothed + fallback)" if first else None)
            observed = [row for row in rows if row["observations"]]
            if observed:
                ax.scatter([row["k"] for row in observed], [row["frozen_probability"] for row in observed],
                    color=colors[dynamics], s=9, alpha=.6,
                    label=f"{dynamics}: observed frozen probabilities" if first else None)
            labeled.add((dynamics, state))
    for state, ax in enumerate(axes):
        ax.set(title=f"x={state}: observed frozen points; dashed full lookup\n"
                     "Smoothed at observed bins; fallback at unobserved bins",
               xlabel="k", ylabel="P(y=1|x,k)", ylim=(0, 1))
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_dir / "probability_curves.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(19, 5))
    for ax, category in zip(axes, CATEGORIES):
        groups, labels = [], []
        for dynamics in DYNAMICS:
            values = [row["delta_nll_per_transition"] for report, data in zip(reports, tables)
                if report["input"]["dynamics"] == dynamics
                for row in data["counterfactual_samples"] if row["category"] == category]
            if values:
                groups.append(values)
                labels.append(dynamics)
        if groups:
            ax.boxplot(groups, showfliers=True)
            ax.set_xticks(range(1, len(labels) + 1))
            ax.set_xticklabels(labels, rotation=30)
        else:
            ax.text(.5, .5, "unavailable: no sampled edges", transform=ax.transAxes, ha="center")
        ax.axhline(0, color="gray", linewidth=.7)
        ax.set(title=category.replace("_", " "), ylabel="Delta NLL / transition observations")
    fig.suptitle("A0 single-edge diagnostics: pooled sampled edges; tabulated aggregates use sample Macro Average")
    fig.tight_layout()
    fig.savefig(output_dir / "counterfactual_distributions.png", dpi=160)
    plt.close(fig)
    metrics = ("Initial F1", "Mean NLL", "Brier Score", "Probability Table Coverage", "Fallback Fraction",
               "REMOVE Correct Direction", "ADD Correct Direction", "removal_separation_per_transition",
               "addition_separation_per_transition")
    lookup = {row["metric"]: row for row in comparison}
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    for ax, metric in zip(axes.flat, metrics):
        row = lookup[metric]
        for position, dynamics in enumerate(DYNAMICS):
            mean = row[f"{dynamics}_mean"]
            if mean is not None:
                ax.errorbar(position, mean, yerr=row[f"{dynamics}_std"], color=colors[dynamics],
                            fmt="o", capsize=4)
                ax.annotate(f"n={row[f'{dynamics}_valid_samples']}", (position, mean),
                            xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
            else:
                ax.text(position, .05, "unavailable", transform=ax.get_xaxis_transform(),
                        ha="center", rotation=90, fontsize=7)
        ax.set_xticks(range(len(DYNAMICS)))
        ax.set_xticklabels(DYNAMICS, rotation=20)
        ax.set_title(metric.replace("_", " "), fontsize=10)
        ax.grid(axis="y", alpha=.2)
        ax.margins(y=.2)
    fig.suptitle("Sample Macro Average +/- population std; NLL/Brier are in-sample full Query metrics")
    fig.tight_layout()
    fig.savefig(output_dir / "dynamics_comparison.png", dpi=160)
    plt.close(fig)
    return {"available": True, "files": ["plots/probability_curves.png",
        "plots/counterfactual_distributions.png", "plots/dynamics_comparison.png"]}


def write_text_report(path: Path, report: dict) -> None:
    lines = ["INDEPENDENT FROZEN P(y|x,k) DIAGNOSTICS",
        "NLL and Brier: in-sample full Query metrics, not independent generalization performance.",
        "All aggregates: sample Macro Average; population standard deviation (ddof=0).",
        "REMOVE/ADD accuracy: within each sample, equal mean of its two edge-class accuracies;",
        "both classes must have observations. Missing metrics are excluded with valid sample counts.",
        "Coverage: observed (x,k) / (2*N), k=0..N-1, including unobserved high-k bins.",
        "Zero fallback usage on A0 is expected: fitting and evaluation use the same features.",
        "Validation threshold (all four dynamics): " + str(report["threshold_selection"]["threshold"]),
        "Validation cache root: " + report["threshold_selection"]["cache_path_audit"]["cache_root"],
        "Missing validation caches: " + str(report["threshold_selection"]["cache_path_audit"]["missing_count"]),
        "Missing validation caches by dynamics: " + str(
            report["threshold_selection"]["cache_path_audit"]["missing_counts_by_dynamics"]),
        "Missing dynamics: " + str(report["missing_dynamics"]), ""]
    for sample in report["threshold_selection"]["cache_path_audit"]["missing_samples"]:
        lines.append(f"MISSING validation index={sample['sample_index']} dynamics={sample['dynamics']} "
                     f"relative_path={sample['relative_path']} expected={sample['expected_cache_path']}")
    lines.extend(["", "metric | SIS | Ising | Voter | Threshold"])
    for row in report["dynamics_comparison"]:
        lines.append(" | ".join([row["metric"], *(row[key] for key in DYNAMICS)]))
        lines.append("  valid/total: " + ", ".join(
            f"{key}={row[f'{key}_valid_samples']}/{row[f'{key}_total_samples']}" for key in DYNAMICS))
    for sample in report["samples"]:
        lines.extend(["", f"{sample['input']['dynamics']} | {sample['input']['data_path']} | "
            f"index={sample['input']['sample_index']}",
            json.dumps(sample, indent=2, ensure_ascii=False, allow_nan=False)])
    lines.extend(["", "Plots: " + str(report["plots"])])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_reports(output_dir: Path, reports: list[dict], tables: list[dict], configuration: dict,
                 threshold_selection: dict) -> None:
    comparison = dynamics_comparison(reports)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows = [sample_metrics(report) for report in reports]
    write_csv(output_dir / "sample_metrics.csv", metrics_rows, list(metrics_rows[0]))
    fields = {
        "probability_table_diagnostics": ["x", "k", "observations", "next_zero_count", "next_one_count",
            "observations_for_k_all_states", "raw_empirical_probability", "frozen_probability",
            "smoothed_minus_raw_probability", "minimum_bin_support_met", "low_support", "uses_fallback"],
        "counterfactual_samples": ["base_graph", "category", "u", "v", "delta_nll", "delta_nll_per_transition",
            "delta_nll_current_state_0", "delta_nll_current_state_1", "component_sum_error"],
    }
    identity_fields = ["dynamics", "split", "sample_index", "data_path", "cache_path", "num_nodes",
                       "transition_observations", "query_shape"]
    for name, columns in fields.items():
        rows = []
        for sample, data in zip(reports, tables):
            identity = {key: sample["input"][key] for key in identity_fields}
            rows.extend({**identity, **row} for row in data[name])
        write_csv(output_dir / f"{name}.csv", rows, identity_fields + columns)
    write_csv(output_dir / "dynamics_comparison.csv", comparison, list(comparison[0]))
    plots = plot_comparison(output_dir / "plots", reports, tables, comparison)
    report = {"configuration": configuration, "threshold_selection": threshold_selection,
        "metric_scope": "Full Query in-sample diagnostics, not independent generalization performance",
        "aggregation": "Sample Macro Average, population std (ddof=0); unavailable excluded with valid counts",
        "operation_direction_accuracy": "Per sample, equal mean of both class fractions; unavailable if either class is empty",
        "missing_dynamics": [key for key in DYNAMICS if not any(r["input"]["dynamics"] == key for r in reports)],
        "samples": reports, "dynamics_comparison": comparison, "plots": plots}
    (output_dir / "analysis_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    write_text_report(output_dir / "analysis_report.txt", report)


def parse_sample_limit(value: str) -> int | None:
    if value.lower() == "none":
        return None
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("sample-limit must be None or a positive integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("sample-limit must be None or a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
        default=Path("/home/wh/Rescene/data_generation/data/large_discrete"))
    parser.add_argument("--cache-root", type=Path,
        default=Path("/home/wh/Rescene/runs/large_alternating_refinement/initialization_cache_20261012-102612-329542"))
    parser.add_argument("--kernel-checkpoint", type=Path,
        default=Path("/home/wh/Rescene/runs/small_structural_obs1000_20261010-141518-408322/best.pt"))
    parser.add_argument("--split", default="test_n500")
    parser.add_argument("--dynamics", choices=("all", *DYNAMICS), default="all")
    parser.add_argument("--sample-limit", type=parse_sample_limit, default=None,
                        help="Maximum samples PER dynamics; None = all. Validation always uses all four dynamics.")
    parser.add_argument("--sample-per-category", type=int, default=100)
    parser.add_argument("--minimum-bin-support", type=int, default=20)
    parser.add_argument("--empirical-alpha", type=float, choices=(20.0,), default=20.0,
                        help="Fixed at 20 to preserve the requested probability model")
    parser.add_argument("--empirical-fit-chunk-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("/home/wh/Rescene/analysis_diagnostics"))
    args = parser.parse_args()
    if min(args.sample_per_category, args.minimum_bin_support, args.empirical_fit_chunk_size) < 1 or args.seed < 0:
        parser.error("sample-per-category, minimum-bin-support and fit-chunk-size must be positive; seed must be nonnegative")
    for name in ("data_root", "cache_root", "kernel_checkpoint", "output_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    from data_loading.large_dynamics import LargeDiscreteDynamicsDataset
    from evaluation.evaluate_mcts_refiner import select_validation_threshold

    # Exact official threshold grid, Macro-F1 criterion and tie-breaking.
    # All four validation dynamics are used even when target --dynamics selects one.
    # Filter missing FILES only; corrupt tensors/metadata/checkpoint errors must fail.
    validation = LargeDiscreteDynamicsDataset("validation", args.data_root)
    validation_indices = select_sample_indices(validation, DYNAMICS, None)
    validation_indices, validation_cache_audit = audit_initialization_cache_paths(
        validation, validation_indices, args.cache_root, allow_missing_validation=True)
    threshold, source = select_validation_threshold(
        validation, validation_indices, args.cache_root, args.kernel_checkpoint)
    validation_counts = Counter(validation.sample_metadata(index)["dynamics"] for index in validation_indices)
    threshold_selection = {"threshold": threshold, **source,
        "dynamics_sample_counts": dict(validation_counts),
        "cache_path_audit": validation_cache_audit,
        "implementation": "evaluation.evaluate_mcts_refiner.select_validation_threshold"}
    del validation
    dataset = LargeDiscreteDynamicsDataset(args.split, args.data_root)
    requested = DYNAMICS if args.dynamics == "all" else (args.dynamics,)
    indices = select_sample_indices(dataset, requested, args.sample_limit)
    indices, target_cache_audit = audit_initialization_cache_paths(dataset, indices, args.cache_root)
    reports, tables = [], []
    for index in indices:
        report, data = analyze_sample(dataset, index, threshold, args)
        reports.append(report)
        tables.append(data)
    configuration = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    configuration.update({"support_observation_budget": dataset.support_observation_budget,
                          "query_observation_budget": dataset.query_observation_budget,
                          "target_cache_audit": target_cache_audit})
    save_reports(args.output_dir, reports, tables, configuration, threshold_selection)
    print(f"[DONE] {len(reports)} samples; threshold={threshold:.2f}; output={args.output_dir}")


if __name__ == "__main__":
    main()
