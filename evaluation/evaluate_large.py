"""Evaluate a refactored large model with validation-selected thresholds."""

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

from data_loading.initialization_cache import load_initialization_cache  # noqa: E402
from data_loading.large_dynamics import LargeDiscreteDynamicsDataset  # noqa: E402
from data_loading.structural import DYNAMICS_FIELDS  # noqa: E402
from modeling.dynamics import (  # noqa: E402
    SharedDynamicsCfC,
    SharedDynamicsTCN,
    SharedOneLayerGCN,
    dynamics_prediction_loss,
    next_step_accuracy,
)
from modeling.large_refiner import SharedLargeGraphRefiner  # noqa: E402


DATA_ROOT = PROJECT_ROOT / "data_generation" / "data" / "large_discrete"
INITIALIZATION_CACHE_ROOT = (
    PROJECT_ROOT
    / "runs"
    / "large_alternating_refinement"
    / "initialization_cache"
)
KERNEL_CHECKPOINT = (
    PROJECT_ROOT / "runs" / "small_structural_obs1000" / "best.pt"
)
DEVICE = "cuda:3"
MODEL_VERSION = "large_shared_refiner_temporal_gcn_small_kernel"
INITIALIZER_OBSERVATION_BUDGET = 1000
DYNAMICS_OBSERVATION_BUDGET = 1000
EVALUATION_TARGETS = (
    ("n100", "test_n100", 100),
    ("n200", "test_n200", 200),
    ("n500", "test_n500", 500),
    ("n1000", "test_n1000", 1000),
)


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
        "true_density": float(labels.mean()),
        "predicted_density": float(predictions.mean()),
    }


def _mean_optional(values: list[float | None]) -> float | None:
    retained = [value for value in values if value is not None]
    return float(np.mean(retained)) if retained else None


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    scalar_fields = (
        "dynamics_bce",
        "next_step_accuracy",
        "alpha",
        "delta_log_degree",
        "degree_scale",
        "initial_mean_soft_degree",
        "target_mean_soft_degree",
        "refined_mean_soft_degree",
        "calibration_bias",
    )
    structural_fields = (
        "average_precision",
        "pr_auc",
        "roc_auc",
        "f1",
        "jaccard",
        "true_density",
        "predicted_density",
    )
    return {
        "sample_count": len(records),
        **{
            field: float(np.mean([record[field] for record in records]))
            for field in scalar_fields
        },
        "initial": {
            field: _mean_optional(
                [record[f"initial_{field}"] for record in records]
            )
            for field in structural_fields
        },
        "refined": {
            field: _mean_optional(
                [record[f"refined_{field}"] for record in records]
            )
            for field in structural_fields
        },
    }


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
    source_num_nodes_filter: int,
    checkpoint: dict[str, Any],
    checkpoint_path: Path,
    output_root: Path,
    refiner: SharedLargeGraphRefiner,
    temporal_encoder: torch.nn.Module,
    gcn: SharedOneLayerGCN,
    device: torch.device,
) -> None:
    configuration = checkpoint["configuration"]
    validation_threshold = float(configuration["validation_threshold"])
    dataset = LargeDiscreteDynamicsDataset(
        split=split,
        data_root=DATA_ROOT,
        support_observation_budget=INITIALIZER_OBSERVATION_BUDGET,
        query_observation_budget=DYNAMICS_OBSERVATION_BUDGET,
        source_num_nodes_filter=source_num_nodes_filter,
    )
    records: list[dict[str, Any]] = []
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
        adjacency = dataset.load_adjacency(sample_index).to(device)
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
            prediction_logits = gcn(
                temporal_encoder(query_x),
                refined_output["adjacency"],
            )
            dynamics_bce = dynamics_prediction_loss(prediction_logits, query_x)
            accuracy = next_step_accuracy(prediction_logits, query_x)
        initial_metrics = _edge_metrics(
            adjacency,
            initial_adjacency,
            validation_threshold,
        )
        refined_metrics = _edge_metrics(
            adjacency,
            refined_output["adjacency"],
            validation_threshold,
        )
        records.append(
            {
                **metadata,
                "dynamics_bce": float(dynamics_bce.item()),
                "next_step_accuracy": float(accuracy.item()),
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
        "source_num_nodes": source_num_nodes_filter,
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
        "overall": _aggregate(records),
        "by_dynamics": {
            dynamics: _aggregate(
                [record for record in records if record["dynamics"] == dynamics]
            )
            for dynamics in DYNAMICS_FIELDS
        },
        "by_graph_family": {
            family: _aggregate(
                [
                    record
                    for record in records
                    if record["graph_family"] == family
                ]
            )
            for family in graph_families
        },
    }
    output_dir = output_root / name
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        output_dir / "config.json",
        {
            "checkpoint": str(checkpoint_path.resolve()),
            "model_version": checkpoint["model_version"],
            "split": split,
            "source_num_nodes_filter": source_num_nodes_filter,
            "data_root": str(DATA_ROOT.resolve()),
            "initialization_cache_root": str(INITIALIZATION_CACHE_ROOT.resolve()),
            "validation_threshold": validation_threshold,
            "sample_count": len(records),
        },
    )
    _write_csv(output_dir / "per_sample.csv", records)
    _write_json(output_dir / "summary.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="runs/large_refinement_cfc/best.pt",
    )
    parser.add_argument("--device", default=DEVICE)
    args = parser.parse_args()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path
    output_root = checkpoint_path.parent / "evaluation"

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    required_fields = (
        "model_version",
        "shared_refiner_state_dict",
        "temporal_encoder_state_dict",
        "one_layer_gcn_state_dict",
        "configuration",
    )
    for field in required_fields:
        if field not in checkpoint:
            raise KeyError(f"checkpoint is missing required key: {field}")
    if checkpoint["model_version"] != MODEL_VERSION:
        raise ValueError("evaluate_large.py only supports refactored checkpoints")

    configuration = checkpoint["configuration"]
    temporal_backbone = configuration["temporal_backbone"]
    temporal_config = configuration["temporal_encoder_config"]
    if temporal_backbone == "tcn":
        temporal_encoder = SharedDynamicsTCN(**temporal_config).to(device)
    elif temporal_backbone == "cfc":
        temporal_encoder = SharedDynamicsCfC(**temporal_config).to(device)
    else:
        raise ValueError("checkpoint temporal_backbone must be 'tcn' or 'cfc'")
    refiner = SharedLargeGraphRefiner(**configuration["refiner_config"]).to(device)
    gcn = SharedOneLayerGCN(**configuration["gcn_config"]).to(device)
    refiner.load_state_dict(checkpoint["shared_refiner_state_dict"], strict=True)
    temporal_encoder.load_state_dict(
        checkpoint["temporal_encoder_state_dict"],
        strict=True,
    )
    gcn.load_state_dict(checkpoint["one_layer_gcn_state_dict"], strict=True)
    refiner.eval()
    temporal_encoder.eval()
    gcn.eval()

    for name, split, source_num_nodes_filter in EVALUATION_TARGETS:
        _evaluate_target(
            name,
            split,
            source_num_nodes_filter,
            checkpoint,
            checkpoint_path,
            output_root,
            refiner,
            temporal_encoder,
            gcn,
            device,
        )


if __name__ == "__main__":
    main()
