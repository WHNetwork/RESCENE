"""Evaluate empirical discrete networks using frozen validation thresholds."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    jaccard_score,
    precision_recall_curve,
    roc_auc_score,
)
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from empirical.precompute import load_empirical_initialization_cache as load_initialization_cache
from data_loading.large_dynamics import LargeDiscreteDynamicsDataset  # noqa: E402
from data_loading.structural import DYNAMICS_FIELDS  # noqa: E402
from modeling.dynamics_discrete_markov import (  # noqa: E402
    SharedDiscreteMarkovGCN,
    discrete_markov_dynamics_loss,
    discrete_markov_next_step_accuracy,
)
from empirical.refiner import EmpiricalLargeGraphRefiner as SharedLargeGraphRefiner  # noqa: E402
from empirical.graph_io import NETWORKS, SKIPPED_INFERENCE_NETWORKS, attach_network_metadata
from empirical.reporting import (
    add_swanlab_arguments, aggregate, complete_records, network_macro,
    publish, sample_figures,
)


DATA_ROOT = PROJECT_ROOT / "empirical" / "data" / "discrete"
INITIALIZATION_CACHE_ROOT = PROJECT_ROOT / "empirical" / "cache" / "discrete"
KERNEL_CHECKPOINT = (
    PROJECT_ROOT / "runs" / "small_structural_obs1000" / "best.pt"
)
DEVICE = "cuda:3"
MARKOV_MODEL_VERSION = (
    "large_discrete_markov_gcn_pretrained_bounded_alpha_prior_v4"
)
INITIALIZER_OBSERVATION_BUDGET = 1000
DYNAMICS_OBSERVATION_BUDGET = 1000


def _top_e_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float | None]:
    num_true_edges = int(labels.sum())
    if num_true_edges == 0:
        return {
            "f1_at_true_edges": None,
            "jaccard_at_true_edges": None,
            "top_e_overlap": None,
        }
    order = np.argsort(-scores, kind="stable")
    top_k = order[:num_true_edges]
    predictions = np.zeros(labels.shape, dtype=bool)
    predictions[top_k] = True
    overlap = int(np.count_nonzero(labels[predictions]))
    overlap_fraction = overlap / num_true_edges
    return {
        "f1_at_true_edges": float(overlap_fraction),
        "jaccard_at_true_edges": float(
            overlap / (2 * num_true_edges - overlap)
        ),
        "top_e_overlap": float(overlap_fraction),
    }


def _edge_metrics(
    adjacency: torch.Tensor,
    soft_adjacency: torch.Tensor,
    threshold: float,
) -> dict[str, float | None]:
    num_nodes = int(adjacency.shape[0])
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    labels = adjacency[upper[0], upper[1]].detach().cpu().numpy()
    scores = soft_adjacency[upper[0], upper[1]].detach().cpu().numpy()
    predictions = (scores >= threshold).astype(np.float32)
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "pr_auc": float(auc(recall[::-1], precision[::-1])),
        "roc_auc": (
            float(roc_auc_score(labels, scores))
            if np.unique(labels).size == 2
            else None
        ),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "jaccard": float(jaccard_score(labels, predictions, zero_division=0)),
        **_top_e_metrics(labels, scores),
        "true_density": float(labels.mean()),
        "predicted_density": float(predictions.mean()),
    }


def _markov_dynamics_metrics(
    prediction_logits: torch.Tensor,
    next_state: torch.Tensor,
) -> dict[str, float | None]:
    bce = discrete_markov_dynamics_loss(prediction_logits, next_state)
    accuracy = discrete_markov_next_step_accuracy(
        prediction_logits,
        next_state,
    )
    target_flat = next_state[..., 0].detach().cpu().numpy().reshape(-1)
    probability_flat = (
        torch.sigmoid(prediction_logits).detach().cpu().numpy().reshape(-1)
    )
    prediction_flat = probability_flat >= 0.5
    return {
        "bce": float(bce.item()),
        "accuracy": float(accuracy.item()),
        "f1": float(
            f1_score(target_flat, prediction_flat, zero_division=0)
        ),
        "average_precision": float(
            average_precision_score(target_flat, probability_flat)
        ),
        "roc_auc": (
            float(roc_auc_score(target_flat, probability_flat))
            if np.unique(target_flat).size == 2
            else None
        ),
    }


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    return aggregate(records, "discrete")


def _flatten(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat = {}
    for key, item in value.items():
        name = f"{prefix}{key}"
        if isinstance(item, dict):
            flat.update(_flatten(item, f"{name}_"))
        else:
            flat[name] = item
    return flat


def _network_macro(records: list[dict[str, Any]]) -> dict[str, Any]:
    return network_macro(records, "discrete")


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _evaluate_target(
    name: str,
    split: str,
    checkpoint: dict[str, Any],
    checkpoint_path: Path,
    output_root: Path,
    refiner: SharedLargeGraphRefiner,
    dynamics_model: SharedDiscreteMarkovGCN,
    device: torch.device,
    network: str | None = None,
    save_predictions: bool = False,
    swanlab_options: argparse.Namespace | None = None,
) -> None:
    configuration = checkpoint["configuration"]
    # Reuse each output's already-selected validation threshold without retuning.
    initial_threshold = float(configuration["validation_initial_threshold"])
    refined_threshold = float(configuration["validation_refined_threshold"])
    dataset = LargeDiscreteDynamicsDataset(
        split=split,
        data_root=DATA_ROOT,
        support_observation_budget=INITIALIZER_OBSERVATION_BUDGET,
        query_observation_budget=DYNAMICS_OBSERVATION_BUDGET,
    )
    attach_network_metadata(dataset, network, SKIPPED_INFERENCE_NETWORKS)
    output_dir = output_root
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"result directory is not empty: {output_dir}; choose --output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    sample_paths: list[Path] = []
    swanlab_enabled = swanlab_options is not None and swanlab_options.swanlab_mode != "disabled"
    progress = tqdm(
        range(len(dataset)),
        desc=f"Evaluate {name}",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    for sample_index in progress:
        metadata = dataset.sample_metadata(sample_index)
        values = {
            field: value.to(device)
            for field, value in load_initialization_cache(
                INITIALIZATION_CACHE_ROOT,
                dataset,
                sample_index,
                KERNEL_CHECKPOINT,
            ).items()
        }
        query_x = dataset.load_query_x(sample_index).to(device)
        with torch.no_grad():
            initial_adjacency = torch.sigmoid(values["initial_logits"])
            diagonal = torch.eye(
                int(initial_adjacency.shape[0]),
                dtype=torch.bool,
                device=device,
            )
            initial_adjacency = initial_adjacency.masked_fill(diagonal, 0.0)
            refined_output = refiner(
                values["z10"],
                values["z15"],
                values["z20"],
                values["lagged_correlation"],
            )
            current_state = query_x[:, :, :-1, :].permute(0, 2, 1, 3)
            next_state = query_x[:, :, 1:, :].permute(0, 2, 1, 3)
            initial_prediction_logits = dynamics_model(
                current_state,
                initial_adjacency,
            )
            refined_prediction_logits = dynamics_model(
                current_state,
                refined_output["adjacency"],
            )
            initial_dynamics_metrics = _markov_dynamics_metrics(
                initial_prediction_logits,
                next_state,
            )
            refined_dynamics_metrics = _markov_dynamics_metrics(
                refined_prediction_logits,
                next_state,
            )
        adjacency = dataset.load_adjacency(sample_index).to(device)
        initial_metrics = _edge_metrics(
            adjacency,
            initial_adjacency,
            initial_threshold,
        )
        refined_metrics = _edge_metrics(
            adjacency,
            refined_output["adjacency"],
            refined_threshold,
        )
        if swanlab_enabled:
            sample_paths.extend(sample_figures(
                output_dir, metadata, adjacency,
                initial_adjacency, refined_output["adjacency"],
            ))
        dynamics_bce_delta = (
            refined_dynamics_metrics["bce"]
            - initial_dynamics_metrics["bce"]
        )
        dynamics_bce_relative_improvement = (
            (
                initial_dynamics_metrics["bce"]
                - refined_dynamics_metrics["bce"]
            )
            / initial_dynamics_metrics["bce"]
            if initial_dynamics_metrics["bce"] > 1.0e-12
            else None
        )
        if save_predictions:
            prediction_dir = output_dir / "predictions"
            prediction_dir.mkdir(parents=True, exist_ok=True)
            prediction_path = prediction_dir / f"{metadata['network_name']}_{metadata['dynamics']}.npz"
            with np.load(dataset.data_root / str(metadata["relative_path"]), allow_pickle=False) as source:
                original_node_ids = source["original_node_ids"].copy()
            with prediction_path.open("xb") as handle:
                np.savez_compressed(
                    handle,
                    initial_adjacency=initial_adjacency.detach().cpu().numpy(),
                    refined_adjacency=refined_output["adjacency"].detach().cpu().numpy(),
                    original_node_ids=original_node_ids,
                    network_name=metadata["network_name"], dynamics=metadata["dynamics"],
                )
        records.append(
            {
                **metadata,
                "initial_selected_threshold": initial_threshold,
                "refined_selected_threshold": refined_threshold,
                "dynamics_bce": refined_dynamics_metrics["bce"],
                "next_step_accuracy": refined_dynamics_metrics["accuracy"],
                **{
                    f"initial_dynamics_{field}": value
                    for field, value in initial_dynamics_metrics.items()
                },
                **{
                    f"refined_dynamics_{field}": value
                    for field, value in refined_dynamics_metrics.items()
                },
                "dynamics_bce_delta": dynamics_bce_delta,
                "dynamics_bce_relative_improvement": (
                    dynamics_bce_relative_improvement
                ),
                "dynamics_accuracy_delta": (
                    refined_dynamics_metrics["accuracy"]
                    - initial_dynamics_metrics["accuracy"]
                ),
                "dynamics_f1_delta": (
                    refined_dynamics_metrics["f1"]
                    - initial_dynamics_metrics["f1"]
                ),
                "dynamics_average_precision_delta": (
                    refined_dynamics_metrics["average_precision"]
                    - initial_dynamics_metrics["average_precision"]
                ),
                "dynamics_roc_auc_delta": (
                    refined_dynamics_metrics["roc_auc"]
                    - initial_dynamics_metrics["roc_auc"]
                    if (
                        refined_dynamics_metrics["roc_auc"] is not None
                        and initial_dynamics_metrics["roc_auc"] is not None
                    )
                    else None
                ),
                "alpha": float(refined_output["alpha"].item()),
                "delta_log_degree": float(
                    refined_output["delta_log_degree"].item()
                ),
                "degree_scale": float(refined_output["degree_scale"].item()),
                "initial_mean_soft_degree": float(
                    refined_output["initial_mean_soft_degree"].item()
                ),
                "target_mean_soft_degree": float(
                    refined_output["target_mean_soft_degree"].item()
                ),
                "refined_mean_soft_degree": float(
                    refined_output["refined_mean_soft_degree"].item()
                ),
                "calibration_bias": float(
                    refined_output["calibration_bias"].item()
                ),
                **{
                    f"initial_{field}": value
                    for field, value in initial_metrics.items()
                },
                **{
                    f"refined_{field}": value
                    for field, value in refined_metrics.items()
                },
            }
        )

    complete_records(records, "discrete")
    graph_families = sorted({str(record["graph_family"]) for record in records})
    graph_records = list(
        {
            str(record["relative_path"]): record
            for record in records
        }.values()
    )
    actual_num_nodes = [int(record["num_nodes"]) for record in graph_records]
    actual_mean_degrees = [
        float(record["actual_mean_degree"])
        for record in graph_records
    ]
    edge_densities = [float(record["edge_density"]) for record in graph_records]
    maximum_degrees = [int(record["maximum_degree"]) for record in graph_records]
    summary = {
        "legacy_dynamics_bce_field": "refined_dynamics_bce",
        "legacy_next_step_accuracy_field": "refined_dynamics_accuracy",
        "actual_num_nodes": {
            "min": min(actual_num_nodes),
            "mean": float(np.mean(actual_num_nodes)),
            "max": max(actual_num_nodes),
        },
        "actual_mean_degree": {
            "min": min(actual_mean_degrees),
            "mean": float(np.mean(actual_mean_degrees)),
            "max": max(actual_mean_degrees),
        },
        "edge_density": {
            "min": min(edge_densities),
            "mean": float(np.mean(edge_densities)),
            "max": max(edge_densities),
        },
        "maximum_degree": {
            "min": min(maximum_degrees),
            "mean": float(np.mean(maximum_degrees)),
            "max": max(maximum_degrees),
        },
        "overall": _network_macro(records),
        "by_dynamics": {
            dynamics: _network_macro(
                [record for record in records if record["dynamics"] == dynamics]
            )
            for dynamics in DYNAMICS_FIELDS
        },
        "by_graph_family": {
            family: _network_macro(
                [
                    record
                    for record in records
                    if record["graph_family"] == family
                ]
            )
            for family in graph_families
        },
    }
    summary["by_network"] = {
        network_name: _aggregate([row for row in records if row["network_name"] == network_name])
        for network_name in sorted({str(row["network_name"]) for row in records})
    }
    summary.update({
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "model_version": checkpoint["model_version"],
        "kernel_checkpoint": str(KERNEL_CHECKPOINT.resolve()),
        "split": split,
        "data_root": str(DATA_ROOT.resolve()),
        "initialization_cache_root": str(INITIALIZATION_CACHE_ROOT.resolve()),
        "validation_initial_threshold": initial_threshold,
        "validation_refined_threshold": refined_threshold,
        "metric_aggregation": "per_network_dynamics_then_equal_network_macro",
        "network_statistics": {
            row["network_name"]: {
                key: row[key] for key in (
                    "source_num_nodes", "num_nodes", "source_num_edges", "actual_num_edges",
                    "actual_mean_degree", "maximum_degree", "edge_density", "degree_variance",
                    "clustering_coefficient", "connected_component_count", "raw_path",
                )
            } for row in graph_records
        },
    })
    for group in ("by_network", "by_dynamics"):
        _write_csv(output_dir / f"{group}.csv", [
            {group.removeprefix("by_"): key, **_flatten(value)}
            for key, value in summary[group].items()
        ])
    _write_json(
        output_dir / "config.json",
        {
            "checkpoint": str(checkpoint_path.resolve()),
            "model_version": checkpoint["model_version"],
            "kernel_checkpoint": str(KERNEL_CHECKPOINT.resolve()),
            "split": split,
            "data_root": str(DATA_ROOT.resolve()),
            "initialization_cache_root": str(INITIALIZATION_CACHE_ROOT.resolve()),
            "validation_initial_threshold": initial_threshold,
            "validation_refined_threshold": refined_threshold,
            "legacy_dynamics_bce_field": "refined_dynamics_bce",
            "legacy_next_step_accuracy_field": (
                "refined_dynamics_accuracy"
            ),
            "sample_count": len(records),
        },
    )
    _write_csv(output_dir / "per_sample.csv", records)
    _write_json(output_dir / "summary.json", summary)
    publish(records, summary, "discrete", output_dir, swanlab_options, sample_paths)


def main() -> None:
    global DATA_ROOT, INITIALIZATION_CACHE_ROOT, KERNEL_CHECKPOINT
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=(
            "runs/large_discrete_prior/"
            "bounded_alpha4_lambda_1e-2/best.pt"
        ),
    )
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--cache-root", type=Path, default=INITIALIZATION_CACHE_ROOT)
    parser.add_argument("--kernel-checkpoint", type=Path, default=KERNEL_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "empirical" / "results" / "discrete")
    parser.add_argument("--network", choices=NETWORKS)
    parser.add_argument("--save-predictions", action="store_true")
    add_swanlab_arguments(parser)
    args = parser.parse_args()
    DATA_ROOT = args.data_root.resolve()
    INITIALIZATION_CACHE_ROOT = args.cache_root.resolve()
    KERNEL_CHECKPOINT = args.kernel_checkpoint.expanduser()
    if not KERNEL_CHECKPOINT.is_absolute():
        KERNEL_CHECKPOINT = PROJECT_ROOT / KERNEL_CHECKPOINT
    KERNEL_CHECKPOINT = KERNEL_CHECKPOINT.resolve()
    checkpoint_path = Path(args.checkpoint).expanduser()
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()
    output_root = args.output_dir.resolve()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    required_fields = (
        "model_version",
        "shared_refiner_state_dict",
        "configuration",
    )
    for field in required_fields:
        if field not in checkpoint:
            raise KeyError(f"checkpoint is missing required key: {field}")
    if checkpoint["model_version"] != MARKOV_MODEL_VERSION:
        raise ValueError(
            f"evaluate_large.py requires {MARKOV_MODEL_VERSION}; "
            f"received {checkpoint['model_version']}"
        )

    configuration = checkpoint["configuration"]
    if "dynamics_model_state_dict" not in checkpoint:
        raise KeyError(
            "Markov checkpoint is missing dynamics_model_state_dict"
        )
    dynamics_model = SharedDiscreteMarkovGCN(
        **configuration["dynamics_model_config"]
    ).to(device)
    dynamics_model.load_state_dict(
        checkpoint["dynamics_model_state_dict"],
        strict=True,
    )
    refiner = SharedLargeGraphRefiner(**configuration["refiner_config"]).to(device)
    refiner.load_state_dict(checkpoint["shared_refiner_state_dict"], strict=True)
    refiner.requires_grad_(False)
    dynamics_model.requires_grad_(False)
    refiner.eval()
    dynamics_model.eval()

    _evaluate_target(
        "empirical", "test_empirical", checkpoint, checkpoint_path,
        output_root, refiner, dynamics_model, device,
        network=args.network, save_predictions=args.save_predictions,
        swanlab_options=args,
    )


if __name__ == "__main__":
    main()
