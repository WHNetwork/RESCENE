"""Train the shared large refiner through blind next-step dynamics prediction."""

from __future__ import annotations

import argparse
import csv
import json
import random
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

from data_loading.initialization_cache import (  # noqa: E402
    KERNEL_MODEL_VERSION,
    KERNEL_SCALES,
    load_initialization_cache,
)
from data_loading.large_dynamics import (  # noqa: E402
    DATASET_VERSION,
    LargeDiscreteDynamicsDataset,
)
from data_loading.structural import DYNAMICS_FIELDS  # noqa: E402
from modeling.dynamics import (  # noqa: E402
    SharedDynamicsCfC,
    SharedDynamicsTCN,
    SharedOneLayerGCN,
    dynamics_prediction_loss,
    next_step_accuracy,
)
from modeling.large_refiner import SharedLargeGraphRefiner  # noqa: E402


SEED = 42
DATA_ROOT = PROJECT_ROOT / "data_generation" / "data" / "large_discrete"
KERNEL_CHECKPOINT = (
    PROJECT_ROOT / "runs" / "small_structural_obs1000" / "best.pt"
)
INITIALIZATION_CACHE_ROOT = (
    PROJECT_ROOT
    / "runs"
    / "large_alternating_refinement"
    / "initialization_cache"
)
DEVICE = "cuda:3"
TEMPORAL_BACKBONE = "cfc"
SOURCE_NUM_NODES_FILTER = 500
INITIALIZER_OBSERVATION_BUDGET = 1000
DYNAMICS_OBSERVATION_BUDGET = 1000
SELECTED_SUPPORT_ROLLOUTS = 100
SELECTED_QUERY_ROLLOUTS = 100
NUM_STEPS_PER_ROLLOUT = 10
WARMUP_STEPS = 400
CYCLES = 40
REFINER_STEPS = 50
DYNAMICS_STEPS = 50
LR_REFINER = 1.0e-3
LR_DYNAMICS = 1.0e-3
WEIGHT_DECAY = 1.0e-4
THRESHOLD_CANDIDATES = tuple(np.linspace(0.05, 0.95, 19).tolist())
TCN_CONFIG = {
    "input_dim": 1,
    "hidden_dim": 128,
    "tcn_layers": 2,
    "dropout": 0.1,
}
CFC_CONFIG = {
    "input_dim": 1,
    "hidden_dim": 128,
}
GCN_CONFIG = {
    "hidden_dim": 128,
}
REFINER_CONFIG = {
    "pair_hidden_dim": 64,
    "head_hidden_dim": 128,
    "dropout": 0.0,
}
MODEL_VERSION = "large_shared_refiner_temporal_gcn_small_kernel"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _set_trainable(module: torch.nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)
        if not enabled:
            parameter.grad = None


def _to_device_initialization(
    values: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {field: value.to(device) for field, value in values.items()}


def _load_initialization(
    dataset: LargeDiscreteDynamicsDataset,
    sample_index: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return _to_device_initialization(
        load_initialization_cache(
            INITIALIZATION_CACHE_ROOT,
            dataset,
            sample_index,
            KERNEL_CHECKPOINT,
        ),
        device,
    )


def _refine(
    refiner: SharedLargeGraphRefiner,
    values: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return refiner(
        values["z10"],
        values["z15"],
        values["z20"],
        values["lagged_correlation"],
    )


def warmup_dynamics_predictor(
    refiner: SharedLargeGraphRefiner,
    temporal_encoder: torch.nn.Module,
    gcn: SharedOneLayerGCN,
    dataset: LargeDiscreteDynamicsDataset,
    sample_indices: list[int],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    steps: int,
) -> float:
    _set_trainable(refiner, False)
    _set_trainable(temporal_encoder, True)
    _set_trainable(gcn, True)
    refiner.eval()
    temporal_encoder.train()
    gcn.train()
    losses: list[float] = []
    progress = tqdm(
        range(steps),
        desc="Dynamics warm-up",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    for _ in progress:
        sample_index = random.choice(sample_indices)
        values = _load_initialization(dataset, sample_index, device)
        query_x = dataset.load_query_x(sample_index).to(device)
        optimizer.zero_grad(set_to_none=True)
        adjacency = torch.sigmoid(values["initial_logits"])
        diagonal = torch.eye(
            int(adjacency.shape[0]),
            dtype=torch.bool,
            device=adjacency.device,
        )
        adjacency = adjacency.masked_fill(diagonal, 0.0)
        prediction_logits = gcn(temporal_encoder(query_x), adjacency)
        loss = dynamics_prediction_loss(prediction_logits, query_x)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        progress.set_postfix(loss=f"{loss.item():.4f}")
    return float(np.mean(losses))


def train_refiner_phase(
    refiner: SharedLargeGraphRefiner,
    temporal_encoder: torch.nn.Module,
    gcn: SharedOneLayerGCN,
    dataset: LargeDiscreteDynamicsDataset,
    sample_indices: list[int],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    steps: int,
) -> float:
    _set_trainable(refiner, True)
    _set_trainable(temporal_encoder, False)
    _set_trainable(gcn, False)
    refiner.train()
    temporal_encoder.eval()
    gcn.eval()
    losses: list[float] = []
    progress = tqdm(
        range(steps),
        desc="Refiner phase",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    for _ in progress:
        sample_index = random.choice(sample_indices)
        values = _load_initialization(dataset, sample_index, device)
        query_x = dataset.load_query_x(sample_index).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            temporal_hidden = temporal_encoder(query_x)
        refined_output = _refine(refiner, values)
        prediction_logits = gcn(
            temporal_hidden,
            refined_output["adjacency"],
        )
        loss = dynamics_prediction_loss(prediction_logits, query_x)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        progress.set_postfix(loss=f"{loss.item():.4f}")
    return float(np.mean(losses))


def train_dynamics_phase(
    refiner: SharedLargeGraphRefiner,
    temporal_encoder: torch.nn.Module,
    gcn: SharedOneLayerGCN,
    dataset: LargeDiscreteDynamicsDataset,
    sample_indices: list[int],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    steps: int,
) -> float:
    _set_trainable(refiner, False)
    _set_trainable(temporal_encoder, True)
    _set_trainable(gcn, True)
    refiner.eval()
    temporal_encoder.train()
    gcn.train()
    losses: list[float] = []
    progress = tqdm(
        range(steps),
        desc="Dynamics phase",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    for _ in progress:
        sample_index = random.choice(sample_indices)
        values = _load_initialization(dataset, sample_index, device)
        query_x = dataset.load_query_x(sample_index).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            refined_adjacency = _refine(refiner, values)["adjacency"]
        prediction_logits = gcn(
            temporal_encoder(query_x),
            refined_adjacency,
        )
        loss = dynamics_prediction_loss(prediction_logits, query_x)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        progress.set_postfix(loss=f"{loss.item():.4f}")
    return float(np.mean(losses))


def _edge_arrays(
    adjacency: torch.Tensor,
    soft_adjacency: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    num_nodes = int(adjacency.shape[0])
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    labels = adjacency[upper[0], upper[1]].detach().cpu().numpy()
    scores = soft_adjacency[upper[0], upper[1]].detach().cpu().numpy()
    return labels, scores


def _ranking_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float | None]:
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "pr_auc": float(auc(recall[::-1], precision[::-1])),
        "roc_auc": (
            float(roc_auc_score(labels, scores))
            if np.unique(labels).size == 2
            else None
        ),
    }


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


def _threshold_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    predictions = (scores >= threshold).astype(np.float32)
    return {
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "jaccard": float(jaccard_score(labels, predictions, zero_division=0)),
        "true_density": float(labels.mean()),
        "predicted_density": float(predictions.mean()),
    }


def _discrete_dynamics_metrics(
    prediction_logits: torch.Tensor,
    query_x: torch.Tensor,
) -> dict[str, float | None]:
    bce = dynamics_prediction_loss(prediction_logits, query_x)
    accuracy = next_step_accuracy(prediction_logits, query_x)
    target = query_x[:, :, 1:, 0].permute(0, 2, 1)
    probabilities = torch.sigmoid(prediction_logits)
    predictions = probabilities >= 0.5
    target_flat = target.detach().cpu().numpy().reshape(-1)
    probability_flat = probabilities.detach().cpu().numpy().reshape(-1)
    prediction_flat = predictions.detach().cpu().numpy().reshape(-1)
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


def _select_global_threshold(
    graph_scores: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    threshold_results: list[tuple[float, float, float]] = []
    for threshold in THRESHOLD_CANDIDATES:
        per_graph = [
            _threshold_metrics(labels, scores, threshold)
            for labels, scores in graph_scores
        ]
        threshold_results.append(
            (
                threshold,
                float(np.mean([values["f1"] for values in per_graph])),
                float(np.mean([values["jaccard"] for values in per_graph])),
            )
        )
    selected = max(
        threshold_results,
        key=lambda values: (values[1], values[2], -values[0]),
    )
    return float(selected[0])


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
        "f1_at_true_edges",
        "jaccard_at_true_edges",
        "top_e_overlap",
        "true_density",
        "predicted_density",
    )
    dynamics_fields = (
        "bce",
        "accuracy",
        "f1",
        "average_precision",
        "roc_auc",
    )
    dynamics_delta_fields = (
        "dynamics_bce_delta",
        "dynamics_bce_relative_improvement",
        "dynamics_accuracy_delta",
        "dynamics_f1_delta",
        "dynamics_average_precision_delta",
        "dynamics_roc_auc_delta",
    )
    return {
        "sample_count": len(records),
        **{
            field: float(np.mean([record[field] for record in records]))
            for field in scalar_fields
        },
        "initial_dynamics": {
            field: _mean_optional(
                [record["initial_dynamics"][field] for record in records]
            )
            for field in dynamics_fields
        },
        "refined_dynamics": {
            field: _mean_optional(
                [record["refined_dynamics"][field] for record in records]
            )
            for field in dynamics_fields
        },
        **{
            field: _mean_optional([record[field] for record in records])
            for field in dynamics_delta_fields
        },
        "initial": {
            field: _mean_optional(
                [record["initial"][field] for record in records]
            )
            for field in structural_fields
        },
        "refined": {
            field: _mean_optional(
                [record["refined"][field] for record in records]
            )
            for field in structural_fields
        },
    }


def validate(
    refiner: SharedLargeGraphRefiner,
    temporal_encoder: torch.nn.Module,
    gcn: SharedOneLayerGCN,
    dataset: LargeDiscreteDynamicsDataset,
    device: torch.device,
) -> dict[str, Any]:
    refiner.eval()
    temporal_encoder.eval()
    gcn.eval()
    records: list[dict[str, Any]] = []
    initial_graph_scores: list[tuple[np.ndarray, np.ndarray]] = []
    refined_graph_scores: list[tuple[np.ndarray, np.ndarray]] = []

    for sample_index in range(len(dataset)):
        metadata = dataset.sample_metadata(sample_index)
        values = _load_initialization(dataset, sample_index, device)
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
            refined_output = _refine(refiner, values)
            temporal_hidden = temporal_encoder(query_x)
            initial_prediction_logits = gcn(
                temporal_hidden,
                initial_adjacency,
            )
            refined_prediction_logits = gcn(
                temporal_hidden,
                refined_output["adjacency"],
            )
            initial_dynamics_metrics = _discrete_dynamics_metrics(
                initial_prediction_logits, query_x
            )
            refined_dynamics_metrics = _discrete_dynamics_metrics(
                refined_prediction_logits, query_x
            )

        labels, initial_scores = _edge_arrays(adjacency, initial_adjacency)
        _, refined_scores = _edge_arrays(
            adjacency,
            refined_output["adjacency"],
        )
        initial_graph_scores.append((labels, initial_scores))
        refined_graph_scores.append((labels, refined_scores))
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
        records.append(
            {
                **metadata,
                "dynamics_bce": refined_dynamics_metrics["bce"],
                "next_step_accuracy": refined_dynamics_metrics["accuracy"],
                "initial_dynamics": initial_dynamics_metrics,
                "refined_dynamics": refined_dynamics_metrics,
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
                "initial": {
                    **_ranking_metrics(labels, initial_scores),
                    **_top_e_metrics(labels, initial_scores),
                },
                "refined": {
                    **_ranking_metrics(labels, refined_scores),
                    **_top_e_metrics(labels, refined_scores),
                },
            }
        )

    validation_threshold = _select_global_threshold(refined_graph_scores)
    for record, (labels, initial_scores), (_, refined_scores) in zip(
        records,
        initial_graph_scores,
        refined_graph_scores,
    ):
        record["initial"].update(
            _threshold_metrics(
                labels,
                initial_scores,
                validation_threshold,
            )
        )
        record["refined"].update(
            _threshold_metrics(
                labels,
                refined_scores,
                validation_threshold,
            )
        )

    by_dynamics = {
        dynamics: _aggregate(
            [record for record in records if record["dynamics"] == dynamics]
        )
        for dynamics in DYNAMICS_FIELDS
    }
    graph_families = sorted({str(record["graph_family"]) for record in records})
    by_graph_family = {
        family: _aggregate(
            [record for record in records if record["graph_family"] == family]
        )
        for family in graph_families
    }
    macro_dynamics_bce = float(
        np.mean([values["dynamics_bce"] for values in by_dynamics.values()])
    )
    return {
        "validation_threshold": validation_threshold,
        "macro_dynamics_bce": macro_dynamics_bce,
        "overall": _aggregate(records),
        "by_dynamics": by_dynamics,
        "by_graph_family": by_graph_family,
    }


def _checkpoint(
    epoch: int,
    refiner: SharedLargeGraphRefiner,
    temporal_encoder: torch.nn.Module,
    gcn: SharedOneLayerGCN,
    optimizer_refiner: torch.optim.Optimizer,
    optimizer_dynamics: torch.optim.Optimizer,
    configuration: dict[str, Any],
    validation: dict[str, Any],
    warmup_dynamics_loss: float,
    dynamics_loss: float,
    refiner_loss: float,
) -> dict[str, Any]:
    return {
        "model_version": MODEL_VERSION,
        "epoch": epoch,
        "shared_refiner_state_dict": refiner.state_dict(),
        "temporal_encoder_state_dict": temporal_encoder.state_dict(),
        "one_layer_gcn_state_dict": gcn.state_dict(),
        "optimizer_refiner_state_dict": optimizer_refiner.state_dict(),
        "optimizer_dynamics_state_dict": optimizer_dynamics.state_dict(),
        "configuration": configuration,
        "validation": validation,
        "warmup_dynamics_loss": warmup_dynamics_loss,
        "dynamics_loss": dynamics_loss,
        "refiner_loss": refiner_loss,
    }


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone",
        choices=["tcn", "cfc"],
        default=TEMPORAL_BACKBONE,
    )
    parser.add_argument("--refiner-steps", type=int, default=REFINER_STEPS)
    parser.add_argument("--dynamics-steps", type=int, default=DYNAMICS_STEPS)
    parser.add_argument("--cycles", type=int, default=CYCLES)
    parser.add_argument("--device", default=DEVICE)
    args = parser.parse_args()

    _set_seed(SEED)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    refiner = SharedLargeGraphRefiner(**REFINER_CONFIG).to(device)
    if args.backbone == "tcn":
        temporal_encoder = SharedDynamicsTCN(**TCN_CONFIG).to(device)
        temporal_encoder_config = dict(TCN_CONFIG)
    else:
        temporal_encoder = SharedDynamicsCfC(**CFC_CONFIG).to(device)
        temporal_encoder_config = dict(CFC_CONFIG)
    output_dir = PROJECT_ROOT / "runs" / (
        f"large_{args.backbone}_r{args.refiner_steps}_"
        f"d{args.dynamics_steps}_c{args.cycles}"
    )
    one_layer_gcn = SharedOneLayerGCN(**GCN_CONFIG).to(device)

    print(f"backbone: {args.backbone}")
    print(f"refiner_steps: {args.refiner_steps}")
    print(f"dynamics_steps: {args.dynamics_steps}")
    print(f"cycles: {args.cycles}")
    print(f"device: {args.device}")
    print(f"output_dir: {output_dir}")

    train_dataset = LargeDiscreteDynamicsDataset(
        split="train",
        data_root=DATA_ROOT,
        support_observation_budget=INITIALIZER_OBSERVATION_BUDGET,
        query_observation_budget=DYNAMICS_OBSERVATION_BUDGET,
        source_num_nodes_filter=SOURCE_NUM_NODES_FILTER,
    )
    validation_dataset = LargeDiscreteDynamicsDataset(
        split="validation",
        data_root=DATA_ROOT,
        support_observation_budget=INITIALIZER_OBSERVATION_BUDGET,
        query_observation_budget=DYNAMICS_OBSERVATION_BUDGET,
        source_num_nodes_filter=SOURCE_NUM_NODES_FILTER,
    )
    for dataset in (train_dataset, validation_dataset):
        if dataset.num_steps_per_rollout != NUM_STEPS_PER_ROLLOUT:
            raise ValueError("large training requires 10 transitions per rollout")
        if dataset.selected_support_rollouts != SELECTED_SUPPORT_ROLLOUTS:
            raise ValueError("large training requires 100 support rollouts")
        if dataset.selected_query_rollouts != SELECTED_QUERY_ROLLOUTS:
            raise ValueError("large training requires 100 query rollouts")
    if train_dataset.graph_count != 108 or len(train_dataset) != 432:
        raise ValueError(
            "source500 training requires 108 graphs x 4 dynamics = 432 samples"
        )
    if validation_dataset.graph_count != 36 or len(validation_dataset) != 144:
        raise ValueError(
            "source500 validation requires 36 graphs x 4 dynamics = 144 samples"
        )

    train_indices = list(range(len(train_dataset)))
    output_dir.mkdir(parents=True, exist_ok=True)
    optimizer_refiner = torch.optim.AdamW(
        refiner.parameters(),
        lr=LR_REFINER,
        weight_decay=WEIGHT_DECAY,
    )
    optimizer_dynamics = torch.optim.AdamW(
        list(temporal_encoder.parameters()) + list(one_layer_gcn.parameters()),
        lr=LR_DYNAMICS,
        weight_decay=WEIGHT_DECAY,
    )
    configuration: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "seed": SEED,
        "device": args.device,
        "dataset_version": DATASET_VERSION,
        "temporal_backbone": args.backbone,
        "temporal_encoder_config": temporal_encoder_config,
        "gcn_config": dict(GCN_CONFIG),
        "refiner_config": dict(REFINER_CONFIG),
        "data_root": str(DATA_ROOT.resolve()),
        "source_num_nodes_filter": SOURCE_NUM_NODES_FILTER,
        "train_graph_count": train_dataset.graph_count,
        "validation_graph_count": validation_dataset.graph_count,
        "train_sample_count": len(train_dataset),
        "validation_sample_count": len(validation_dataset),
        "kernel_checkpoint": str(KERNEL_CHECKPOINT.resolve()),
        "kernel_model_version": KERNEL_MODEL_VERSION,
        "kernel_scales": list(KERNEL_SCALES),
        "initializer_observation_budget": INITIALIZER_OBSERVATION_BUDGET,
        "dynamics_observation_budget": DYNAMICS_OBSERVATION_BUDGET,
        "selected_support_rollouts": SELECTED_SUPPORT_ROLLOUTS,
        "selected_query_rollouts": SELECTED_QUERY_ROLLOUTS,
        "num_steps_per_rollout": NUM_STEPS_PER_ROLLOUT,
        "support_query_disjoint": True,
        "training_objective": "dynamics_bce_only",
        "legacy_dynamics_bce_field": "refined_dynamics_bce",
        "legacy_next_step_accuracy_field": "refined_dynamics_accuracy",
        "dynamics_labels_used_for_training": False,
        "training_dynamics_mode": "mixed_blind",
        "warmup_steps": WARMUP_STEPS,
        "cycles": args.cycles,
        "refiner_steps": args.refiner_steps,
        "dynamics_steps": args.dynamics_steps,
        "lr_refiner": LR_REFINER,
        "lr_dynamics": LR_DYNAMICS,
        "weight_decay": WEIGHT_DECAY,
        "calibration_steps": SharedLargeGraphRefiner.CALIBRATION_STEPS,
        "calibration_step_size": SharedLargeGraphRefiner.CALIBRATION_STEP_SIZE,
        "validation_threshold": None,
    }

    warmup_loss = warmup_dynamics_predictor(
        refiner,
        temporal_encoder,
        one_layer_gcn,
        train_dataset,
        train_indices,
        optimizer_dynamics,
        device,
        WARMUP_STEPS,
    )
    history: list[dict[str, Any]] = []
    best_validation_dynamics_bce = float("inf")
    for epoch in range(1, args.cycles + 1):
        refiner_loss = train_refiner_phase(
            refiner,
            temporal_encoder,
            one_layer_gcn,
            train_dataset,
            train_indices,
            optimizer_refiner,
            device,
            args.refiner_steps,
        )
        dynamics_loss = train_dynamics_phase(
            refiner,
            temporal_encoder,
            one_layer_gcn,
            train_dataset,
            train_indices,
            optimizer_dynamics,
            device,
            args.dynamics_steps,
        )
        validation = validate(
            refiner,
            temporal_encoder,
            one_layer_gcn,
            validation_dataset,
            device,
        )
        configuration["validation_threshold"] = validation[
            "validation_threshold"
        ]
        _write_json(output_dir / "config.json", configuration)
        overall = validation["overall"]
        initial_metrics = overall["initial"]
        refined_metrics = overall["refined"]
        initial_dynamics_metrics = overall["initial_dynamics"]
        refined_dynamics_metrics = overall["refined_dynamics"]
        history.append(
            {
                "epoch": epoch,
                "refiner_loss": refiner_loss,
                "dynamics_loss": dynamics_loss,
                "validation_macro_dynamics_bce": validation[
                    "macro_dynamics_bce"
                ],
                "validation_next_step_accuracy": validation["overall"][
                    "next_step_accuracy"
                ],
                "validation_threshold": validation["validation_threshold"],
                **{
                    f"validation_initial_dynamics_{field}": value
                    for field, value in initial_dynamics_metrics.items()
                },
                **{
                    f"validation_refined_dynamics_{field}": value
                    for field, value in refined_dynamics_metrics.items()
                },
                "validation_dynamics_bce_delta": overall[
                    "dynamics_bce_delta"
                ],
                "validation_dynamics_bce_relative_improvement": overall[
                    "dynamics_bce_relative_improvement"
                ],
                "validation_initial_average_precision": initial_metrics[
                    "average_precision"
                ],
                "validation_initial_pr_auc": initial_metrics["pr_auc"],
                "validation_initial_roc_auc": initial_metrics["roc_auc"],
                "validation_initial_f1": initial_metrics["f1"],
                "validation_initial_jaccard": initial_metrics["jaccard"],
                "validation_initial_true_density": initial_metrics[
                    "true_density"
                ],
                "validation_initial_predicted_density": initial_metrics[
                    "predicted_density"
                ],
                "validation_refined_average_precision": refined_metrics[
                    "average_precision"
                ],
                "validation_refined_pr_auc": refined_metrics["pr_auc"],
                "validation_refined_roc_auc": refined_metrics["roc_auc"],
                "validation_refined_f1": refined_metrics["f1"],
                "validation_refined_jaccard": refined_metrics["jaccard"],
                "validation_refined_true_density": refined_metrics[
                    "true_density"
                ],
                "validation_refined_predicted_density": refined_metrics[
                    "predicted_density"
                ],
                "validation_alpha": overall["alpha"],
                "validation_delta_log_degree": overall["delta_log_degree"],
                "validation_degree_scale": overall["degree_scale"],
                "validation_initial_mean_soft_degree": overall[
                    "initial_mean_soft_degree"
                ],
                "validation_target_mean_soft_degree": overall[
                    "target_mean_soft_degree"
                ],
                "validation_refined_mean_soft_degree": overall[
                    "refined_mean_soft_degree"
                ],
                "validation_calibration_bias": overall["calibration_bias"],
            }
        )
        _write_history(output_dir / "history.csv", history)
        checkpoint = _checkpoint(
            epoch,
            refiner,
            temporal_encoder,
            one_layer_gcn,
            optimizer_refiner,
            optimizer_dynamics,
            dict(configuration),
            validation,
            warmup_loss,
            dynamics_loss,
            refiner_loss,
        )
        torch.save(checkpoint, output_dir / "last.pt")
        validation_score = validation["macro_dynamics_bce"]
        if validation_score < best_validation_dynamics_bce:
            best_validation_dynamics_bce = validation_score
            torch.save(checkpoint, output_dir / "best.pt")
        print(
            f"Cycle {epoch:03d}/{args.cycles:03d} | "
            f"refiner={refiner_loss:.6f} | dynamics={dynamics_loss:.6f} | "
            f"validation macro dynamics BCE={validation_score:.6f} | "
            f"threshold={validation['validation_threshold']:.2f}"
        )


if __name__ == "__main__":
    main()
