"""Train discrete large-graph refinement with shared Markov GCN dynamics."""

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
from torch.nn import functional as F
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
from modeling.dynamics_discrete_markov import (  # noqa: E402
    SharedDiscreteMarkovGCN,
    discrete_markov_dynamics_loss,
    discrete_markov_next_step_accuracy,
)
from modeling.large_refiner import SharedLargeGraphRefiner  # noqa: E402


SEED = 42
DATA_ROOT = PROJECT_ROOT / "data_generation" / "data" / "large_discrete"
DEFAULT_RUN_DIR = PROJECT_ROOT / "runs" / "large_discrete_prior"
PRETRAINED_DYNAMICS_DIR = (
    PROJECT_ROOT / "runs" / "large_discrete_dynamics"
)
PRETRAINED_DYNAMICS_CHECKPOINT = PRETRAINED_DYNAMICS_DIR / "best.pt"
KERNEL_CHECKPOINT = (
    PROJECT_ROOT / "runs" / "small_structural_obs1000" / "best.pt"
)
INITIALIZATION_CACHE_ROOT = (
    PROJECT_ROOT / "runs" / "large_alternating_refinement" / "initialization_cache"
)
DEVICE = "cuda:3"
SOURCE_NUM_NODES_FILTER = 500
INITIALIZER_OBSERVATION_BUDGET = 1000
DYNAMICS_OBSERVATION_BUDGET = 1000
SELECTED_SUPPORT_ROLLOUTS = 100
SELECTED_QUERY_ROLLOUTS = 100
NUM_STEPS_PER_ROLLOUT = 10
PRETRAIN_STEPS = 2000
PRETRAIN_VALIDATION_INTERVAL = 100
CYCLES = 40
REFINER_STEPS = 50
DYNAMICS_STEPS = 50
LR_REFINER = 1.0e-3
LR_DYNAMICS = 1.0e-3
WEIGHT_DECAY = 1.0e-4
PRIOR_LAMBDA = 0.01
THRESHOLD_CANDIDATES = tuple(np.linspace(0.05, 0.95, 19).tolist())
DYNAMICS_MODEL_CONFIG = {"input_dim": 1, "hidden_dim": 128}
REFINER_CONFIG = {
    "pair_hidden_dim": 64,
    "head_hidden_dim": 128,
    "dropout": 0.0,
    "alpha_max": 4.0,
}
PRETRAINED_DYNAMICS_MODEL_VERSION = (
    "large_discrete_markov_dynamics_pretrained_v1"
)
MODEL_VERSION = (
    "large_discrete_markov_gcn_pretrained_bounded_alpha_prior_v4"
)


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


def _load_initialization(
    dataset: LargeDiscreteDynamicsDataset,
    sample_index: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {
        field: value.to(device)
        for field, value in load_initialization_cache(
            INITIALIZATION_CACHE_ROOT,
            dataset,
            sample_index,
            KERNEL_CHECKPOINT,
        ).items()
    }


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


def _transition_batch(query_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if query_x.ndim != 4 or query_x.shape[-1] != 1:
        raise ValueError("query_x must have shape [R, N, T+1, 1]")
    current_state = query_x[:, :, :-1, :].permute(0, 2, 1, 3).contiguous()
    next_state = query_x[:, :, 1:, :].permute(0, 2, 1, 3).contiguous()
    return current_state, next_state


def _initial_adjacency(
    initial_logits: torch.Tensor,
) -> torch.Tensor:
    num_nodes = int(initial_logits.shape[0])
    diagonal = torch.eye(num_nodes, dtype=torch.bool, device=initial_logits.device)
    return torch.sigmoid(initial_logits).masked_fill(diagonal, 0.0)


def _initializer_prior_loss(
    initial_logits: torch.Tensor,
    refined_logits: torch.Tensor,
) -> torch.Tensor:
    num_nodes = int(refined_logits.shape[0])
    upper = torch.triu_indices(
        num_nodes,
        num_nodes,
        offset=1,
        device=refined_logits.device,
    )
    initial_probs = torch.sigmoid(initial_logits).detach()
    return F.binary_cross_entropy_with_logits(
        refined_logits[upper[0], upper[1]],
        initial_probs[upper[0], upper[1]],
    )


def _validate_pretrained_dynamics(
    dynamics_model: SharedDiscreteMarkovGCN,
    dataset: LargeDiscreteDynamicsDataset,
    device: torch.device,
) -> float:
    dynamics_model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for sample_index in range(len(dataset)):
            values = _load_initialization(dataset, sample_index, device)
            current_state, next_state = _transition_batch(
                dataset.load_query_x(sample_index).to(device)
            )
            logits = dynamics_model(
                current_state,
                _initial_adjacency(values["initial_logits"]),
            )
            loss = discrete_markov_dynamics_loss(logits, next_state)
            losses.append(float(loss.item()))
    return float(np.mean(losses))


def pretrain_dynamics_predictor(
    dynamics_model: SharedDiscreteMarkovGCN,
    train_dataset: LargeDiscreteDynamicsDataset,
    validation_dataset: LargeDiscreteDynamicsDataset,
    device: torch.device,
    steps: int,
    validation_interval: int,
) -> None:
    PRETRAINED_DYNAMICS_DIR.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(
        dynamics_model.parameters(),
        lr=LR_DYNAMICS,
        weight_decay=WEIGHT_DECAY,
    )
    configuration: dict[str, Any] = {
        "model_version": PRETRAINED_DYNAMICS_MODEL_VERSION,
        "seed": SEED,
        "device": str(device),
        "dataset_version": DATASET_VERSION,
        "dynamics_model": "markov_gcn_adjacency_gated",
        "dynamics_model_config": dict(DYNAMICS_MODEL_CONFIG),
        "dynamics_input_representation": "current_binary_state",
        "dynamics_target": "next_binary_state",
        "dynamics_graph_aggregation": "raw_soft_adjacency_weighted_sum",
        "dynamics_degree_feature": True,
        "dynamics_self_loop": False,
        "dynamics_temporal_history": False,
        "training_dynamics_mode": "mixed_blind",
        "dynamics_labels_used_for_training": False,
        "structural_labels_used_for_training": False,
        "train_sample_count": len(train_dataset),
        "validation_sample_count": len(validation_dataset),
        "selected_query_rollouts": SELECTED_QUERY_ROLLOUTS,
        "num_steps_per_rollout": NUM_STEPS_PER_ROLLOUT,
        "pretrain_steps": steps,
        "pretrain_validation_interval": validation_interval,
        "lr_dynamics": LR_DYNAMICS,
        "weight_decay": WEIGHT_DECAY,
        "initialization_cache_root": str(INITIALIZATION_CACHE_ROOT.resolve()),
    }
    _write_json(PRETRAINED_DYNAMICS_DIR / "config.json", configuration)

    history: list[dict[str, Any]] = []
    best_validation_dynamics_bce = float("inf")
    train_losses_since_validation: list[float] = []
    progress = tqdm(
        range(1, steps + 1),
        desc="Dynamics pretrain",
        ncols=120,
        ascii=True,
    )
    for step in progress:
        dynamics_model.train()
        sample_index = random.choice(range(len(train_dataset)))
        values = _load_initialization(train_dataset, sample_index, device)
        current_state, next_state = _transition_batch(
            train_dataset.load_query_x(sample_index).to(device)
        )
        optimizer.zero_grad(set_to_none=True)
        logits = dynamics_model(
            current_state,
            _initial_adjacency(values["initial_logits"]),
        )
        loss = discrete_markov_dynamics_loss(logits, next_state)
        loss.backward()
        optimizer.step()
        train_losses_since_validation.append(float(loss.item()))
        progress.set_postfix(loss=f"{loss.item():.4f}")

        should_validate = (
            step % validation_interval == 0 or step == steps
        )
        if should_validate:
            mean_train_dynamics_bce = float(
                np.mean(train_losses_since_validation)
            )
            validation_dynamics_bce = _validate_pretrained_dynamics(
                dynamics_model,
                validation_dataset,
                device,
            )
            history.append(
                {
                    "step": step,
                    "mean_train_dynamics_bce_since_last_validation": (
                        mean_train_dynamics_bce
                    ),
                    "validation_dynamics_bce": validation_dynamics_bce,
                }
            )
            _write_history(
                PRETRAINED_DYNAMICS_DIR / "history.csv",
                history,
            )
            checkpoint = {
                "model_version": PRETRAINED_DYNAMICS_MODEL_VERSION,
                "step": step,
                "dynamics_model_state_dict": dynamics_model.state_dict(),
                "optimizer_dynamics_state_dict": optimizer.state_dict(),
                "configuration": dict(configuration),
                "train_dynamics_bce": mean_train_dynamics_bce,
                "validation_dynamics_bce": validation_dynamics_bce,
            }
            torch.save(checkpoint, PRETRAINED_DYNAMICS_DIR / "last.pt")
            if validation_dynamics_bce < best_validation_dynamics_bce:
                best_validation_dynamics_bce = validation_dynamics_bce
                torch.save(checkpoint, PRETRAINED_DYNAMICS_CHECKPOINT)
            print(
                f"[PRETRAIN] Step {step:04d}/{steps:04d} | "
                f"mean train BCE={mean_train_dynamics_bce:.6f} | "
                f"validation BCE={validation_dynamics_bce:.6f}"
            )
            train_losses_since_validation = []


def _load_pretrained_dynamics(
    dynamics_model: SharedDiscreteMarkovGCN,
) -> dict[str, Any]:
    checkpoint = torch.load(
        PRETRAINED_DYNAMICS_CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )
    for field in (
        "model_version",
        "step",
        "dynamics_model_state_dict",
        "optimizer_dynamics_state_dict",
        "configuration",
        "train_dynamics_bce",
        "validation_dynamics_bce",
    ):
        if field not in checkpoint:
            raise KeyError(
                f"pretrained dynamics checkpoint is missing required key: {field}"
            )
    if checkpoint["model_version"] != PRETRAINED_DYNAMICS_MODEL_VERSION:
        raise ValueError("pretrained dynamics checkpoint has incompatible version")
    configuration = checkpoint["configuration"]
    if not isinstance(configuration, dict):
        raise TypeError("pretrained dynamics configuration must be a dictionary")
    expected_configuration = {
        "dynamics_model_config": DYNAMICS_MODEL_CONFIG,
        "dynamics_input_representation": "current_binary_state",
        "dynamics_target": "next_binary_state",
        "dynamics_graph_aggregation": "raw_soft_adjacency_weighted_sum",
        "dynamics_degree_feature": True,
        "dynamics_self_loop": False,
        "dynamics_temporal_history": False,
    }
    for field, expected in expected_configuration.items():
        if configuration.get(field) != expected:
            raise ValueError(
                f"pretrained dynamics checkpoint has incompatible {field}"
            )
    dynamics_model.load_state_dict(
        checkpoint["dynamics_model_state_dict"],
        strict=True,
    )
    return checkpoint


def train_refiner_phase(
    refiner: SharedLargeGraphRefiner,
    dynamics_model: SharedDiscreteMarkovGCN,
    dataset: LargeDiscreteDynamicsDataset,
    sample_indices: list[int],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    steps: int,
    prior_lambda: float,
) -> dict[str, float]:
    _set_trainable(refiner, True)
    _set_trainable(dynamics_model, False)
    refiner.train()
    dynamics_model.eval()
    collected = {key: [] for key in ("dynamics_loss", "prior_loss", "weighted_prior_loss", "total_loss")}
    progress = tqdm(range(steps), desc="Refiner phase", ncols=120, ascii=True)
    for _ in progress:
        sample_index = random.choice(sample_indices)
        values = _load_initialization(dataset, sample_index, device)
        current_state, next_state = _transition_batch(
            dataset.load_query_x(sample_index).to(device)
        )
        optimizer.zero_grad(set_to_none=True)
        refined_output = _refine(refiner, values)
        logits = dynamics_model(current_state, refined_output["adjacency"])
        dynamics_loss = discrete_markov_dynamics_loss(logits, next_state)
        prior_loss = _initializer_prior_loss(
            values["initial_logits"], refined_output["logits"]
        )
        weighted_prior_loss = prior_lambda * prior_loss
        total_loss = dynamics_loss + weighted_prior_loss
        total_loss.backward()
        optimizer.step()
        for key, value in (
            ("dynamics_loss", dynamics_loss),
            ("prior_loss", prior_loss),
            ("weighted_prior_loss", weighted_prior_loss),
            ("total_loss", total_loss),
        ):
            collected[key].append(float(value.item()))
        progress.set_postfix(
            dyn=f"{dynamics_loss.item():.4f}",
            prior=f"{prior_loss.item():.4f}",
            total=f"{total_loss.item():.4f}",
        )
    return {key: float(np.mean(values)) for key, values in collected.items()}


def train_dynamics_phase(
    refiner: SharedLargeGraphRefiner,
    dynamics_model: SharedDiscreteMarkovGCN,
    dataset: LargeDiscreteDynamicsDataset,
    sample_indices: list[int],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    steps: int,
) -> float:
    _set_trainable(refiner, False)
    _set_trainable(dynamics_model, True)
    refiner.eval()
    dynamics_model.train()
    losses: list[float] = []
    progress = tqdm(range(steps), desc="Dynamics phase", ncols=120, ascii=True)
    for _ in progress:
        sample_index = random.choice(sample_indices)
        values = _load_initialization(dataset, sample_index, device)
        current_state, next_state = _transition_batch(
            dataset.load_query_x(sample_index).to(device)
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            refined_adjacency = _refine(refiner, values)["adjacency"]
        logits = dynamics_model(current_state, refined_adjacency)
        loss = discrete_markov_dynamics_loss(logits, next_state)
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


def _ranking_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "pr_auc": float(auc(recall[::-1], precision[::-1])),
        "roc_auc": float(roc_auc_score(labels, scores)) if np.unique(labels).size == 2 else None,
    }


def _top_e_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    num_true_edges = int(labels.sum())
    if num_true_edges == 0:
        return {"f1_at_true_edges": None, "jaccard_at_true_edges": None, "top_e_overlap": None}
    top_k = np.argsort(-scores, kind="stable")[:num_true_edges]
    predictions = np.zeros(labels.shape, dtype=bool)
    predictions[top_k] = True
    overlap = int(np.count_nonzero(labels[predictions]))
    return {
        "f1_at_true_edges": float(overlap / num_true_edges),
        "jaccard_at_true_edges": float(overlap / (2 * num_true_edges - overlap)),
        "top_e_overlap": float(overlap / num_true_edges),
    }


def _threshold_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = scores >= threshold
    return {
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "jaccard": float(jaccard_score(labels, predictions, zero_division=0)),
        "true_density": float(labels.mean()),
        "predicted_density": float(predictions.mean()),
    }


def _dynamics_metrics(
    prediction_logits: torch.Tensor,
    next_state: torch.Tensor,
) -> dict[str, float | None]:
    bce = discrete_markov_dynamics_loss(prediction_logits, next_state)
    accuracy = discrete_markov_next_step_accuracy(prediction_logits, next_state)
    target = next_state[..., 0]
    probabilities = torch.sigmoid(prediction_logits)
    target_flat = target.detach().cpu().numpy().reshape(-1)
    probability_flat = probabilities.detach().cpu().numpy().reshape(-1)
    prediction_flat = (probability_flat >= 0.5)
    return {
        "bce": float(bce.item()),
        "accuracy": float(accuracy.item()),
        "f1": float(f1_score(target_flat, prediction_flat, zero_division=0)),
        "average_precision": float(average_precision_score(target_flat, probability_flat)),
        "roc_auc": float(roc_auc_score(target_flat, probability_flat)) if np.unique(target_flat).size == 2 else None,
    }


def _select_global_threshold(graph_scores: list[tuple[np.ndarray, np.ndarray]]) -> float:
    results = []
    for threshold in THRESHOLD_CANDIDATES:
        metrics = [_threshold_metrics(labels, scores, threshold) for labels, scores in graph_scores]
        results.append((threshold, float(np.mean([x["f1"] for x in metrics])), float(np.mean([x["jaccard"] for x in metrics]))))
    return float(max(results, key=lambda value: (value[1], value[2], -value[0]))[0])


def _mean_optional(values: list[float | None]) -> float | None:
    retained = [value for value in values if value is not None]
    return float(np.mean(retained)) if retained else None


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    dynamics_fields = ("bce", "accuracy", "f1", "average_precision", "roc_auc")
    structural_fields = (
        "average_precision", "pr_auc", "roc_auc", "f1", "jaccard",
        "f1_at_true_edges", "jaccard_at_true_edges", "top_e_overlap",
        "true_density", "predicted_density",
    )
    refiner_fields = (
        "alpha", "delta_log_degree", "degree_scale", "initial_mean_soft_degree",
        "target_mean_soft_degree", "refined_mean_soft_degree", "calibration_bias",
    )
    delta_fields = (
        "dynamics_bce_delta", "dynamics_bce_relative_improvement",
        "dynamics_accuracy_delta", "dynamics_f1_delta",
        "dynamics_average_precision_delta", "dynamics_roc_auc_delta",
    )
    return {
        "sample_count": len(records),
        "dynamics_bce": float(np.mean([r["dynamics_bce"] for r in records])),
        "prior_loss": float(np.mean([r["prior_loss"] for r in records])),
        "weighted_prior_loss": float(np.mean([r["weighted_prior_loss"] for r in records])),
        "total_objective": float(np.mean([r["total_objective"] for r in records])),
        "initial_dynamics": {field: _mean_optional([r["initial_dynamics"][field] for r in records]) for field in dynamics_fields},
        "refined_dynamics": {field: _mean_optional([r["refined_dynamics"][field] for r in records]) for field in dynamics_fields},
        **{field: _mean_optional([r[field] for r in records]) for field in delta_fields},
        **{field: float(np.mean([r[field] for r in records])) for field in refiner_fields},
        "initial": {field: _mean_optional([r["initial"][field] for r in records]) for field in structural_fields},
        "refined": {field: _mean_optional([r["refined"][field] for r in records]) for field in structural_fields},
    }


def validate(
    refiner: SharedLargeGraphRefiner,
    dynamics_model: SharedDiscreteMarkovGCN,
    dataset: LargeDiscreteDynamicsDataset,
    device: torch.device,
    prior_lambda: float,
) -> dict[str, Any]:
    refiner.eval()
    dynamics_model.eval()
    records: list[dict[str, Any]] = []
    initial_graph_scores: list[tuple[np.ndarray, np.ndarray]] = []
    refined_graph_scores: list[tuple[np.ndarray, np.ndarray]] = []
    for sample_index in range(len(dataset)):
        metadata = dataset.sample_metadata(sample_index)
        values = _load_initialization(dataset, sample_index, device)
        current_state, next_state = _transition_batch(dataset.load_query_x(sample_index).to(device))
        with torch.no_grad():
            initial_adjacency = _initial_adjacency(values["initial_logits"])
            refined_output = _refine(refiner, values)
            initial_logits = dynamics_model(current_state, initial_adjacency)
            refined_logits = dynamics_model(current_state, refined_output["adjacency"])
            initial_dynamics = _dynamics_metrics(initial_logits, next_state)
            refined_dynamics = _dynamics_metrics(refined_logits, next_state)
            dynamics_bce = discrete_markov_dynamics_loss(refined_logits, next_state)
            prior_loss = _initializer_prior_loss(values["initial_logits"], refined_output["logits"])
            weighted_prior_loss = prior_lambda * prior_loss
            total_objective = dynamics_bce + weighted_prior_loss

        adjacency = dataset.load_adjacency(sample_index).to(device)
        labels, initial_scores = _edge_arrays(adjacency, initial_adjacency)
        _, refined_scores = _edge_arrays(adjacency, refined_output["adjacency"])
        initial_graph_scores.append((labels, initial_scores))
        refined_graph_scores.append((labels, refined_scores))
        initial_bce = initial_dynamics["bce"]
        refined_bce = refined_dynamics["bce"]
        records.append({
            **metadata,
            "dynamics_bce": float(dynamics_bce.item()),
            "prior_loss": float(prior_loss.item()),
            "weighted_prior_loss": float(weighted_prior_loss.item()),
            "total_objective": float(total_objective.item()),
            "initial_dynamics": initial_dynamics,
            "refined_dynamics": refined_dynamics,
            "dynamics_bce_delta": refined_bce - initial_bce,
            "dynamics_bce_relative_improvement": (initial_bce - refined_bce) / initial_bce if initial_bce > 1.0e-12 else None,
            "dynamics_accuracy_delta": refined_dynamics["accuracy"] - initial_dynamics["accuracy"],
            "dynamics_f1_delta": refined_dynamics["f1"] - initial_dynamics["f1"],
            "dynamics_average_precision_delta": refined_dynamics["average_precision"] - initial_dynamics["average_precision"],
            "dynamics_roc_auc_delta": refined_dynamics["roc_auc"] - initial_dynamics["roc_auc"] if refined_dynamics["roc_auc"] is not None and initial_dynamics["roc_auc"] is not None else None,
            **{field: float(refined_output[field].item()) for field in (
                "alpha", "delta_log_degree", "degree_scale", "initial_mean_soft_degree",
                "target_mean_soft_degree", "refined_mean_soft_degree", "calibration_bias",
            )},
            "initial": {**_ranking_metrics(labels, initial_scores), **_top_e_metrics(labels, initial_scores)},
            "refined": {**_ranking_metrics(labels, refined_scores), **_top_e_metrics(labels, refined_scores)},
        })

    initial_threshold = _select_global_threshold(initial_graph_scores)
    refined_threshold = _select_global_threshold(refined_graph_scores)
    for record, (labels, initial_scores), (_, refined_scores) in zip(records, initial_graph_scores, refined_graph_scores):
        record["initial"].update(_threshold_metrics(labels, initial_scores, initial_threshold))
        record["refined"].update(_threshold_metrics(labels, refined_scores, refined_threshold))
    by_dynamics = {
        dynamics: _aggregate([record for record in records if record["dynamics"] == dynamics])
        for dynamics in DYNAMICS_FIELDS
    }
    graph_families = sorted({str(record["graph_family"]) for record in records})
    return {
        "validation_initial_threshold": initial_threshold,
        "validation_refined_threshold": refined_threshold,
        "macro_dynamics_bce": float(np.mean([group["dynamics_bce"] for group in by_dynamics.values()])),
        "macro_prior_loss": float(np.mean([group["prior_loss"] for group in by_dynamics.values()])),
        "macro_weighted_prior_loss": float(np.mean([group["weighted_prior_loss"] for group in by_dynamics.values()])),
        "macro_total_objective": float(np.mean([group["total_objective"] for group in by_dynamics.values()])),
        "overall": _aggregate(records),
        "by_dynamics": by_dynamics,
        "by_graph_family": {family: _aggregate([record for record in records if record["graph_family"] == family]) for family in graph_families},
    }


def _checkpoint(
    epoch: int,
    refiner: SharedLargeGraphRefiner,
    dynamics_model: SharedDiscreteMarkovGCN,
    optimizer_refiner: torch.optim.Optimizer,
    optimizer_dynamics: torch.optim.Optimizer,
    configuration: dict[str, Any],
    validation: dict[str, Any],
    dynamics_loss: float,
    refiner_metrics: dict[str, float],
) -> dict[str, Any]:
    return {
        "model_version": MODEL_VERSION,
        "epoch": epoch,
        "shared_refiner_state_dict": refiner.state_dict(),
        "dynamics_model_state_dict": dynamics_model.state_dict(),
        "optimizer_refiner_state_dict": optimizer_refiner.state_dict(),
        "optimizer_dynamics_state_dict": optimizer_dynamics.state_dict(),
        "configuration": configuration,
        "validation": validation,
        "validation_macro_dynamics_bce": validation["macro_dynamics_bce"],
        "validation_macro_prior_loss": validation["macro_prior_loss"],
        "validation_macro_weighted_prior_loss": validation["macro_weighted_prior_loss"],
        "validation_macro_total_objective": validation["macro_total_objective"],
        "warmup_dynamics_loss": None,
        "dynamics_loss": dynamics_loss,
        "refiner_dynamics_loss": refiner_metrics["dynamics_loss"],
        "prior_loss": refiner_metrics["prior_loss"],
        "weighted_prior_loss": refiner_metrics["weighted_prior_loss"],
        "refiner_total_loss": refiner_metrics["total_loss"],
        "refiner_loss": refiner_metrics["total_loss"],
        "prior_lambda": configuration["prior_lambda"],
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
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--prior-lambda", type=float, default=PRIOR_LAMBDA)
    parser.add_argument("--refiner-steps", type=int, default=REFINER_STEPS)
    parser.add_argument("--dynamics-steps", type=int, default=DYNAMICS_STEPS)
    parser.add_argument("--cycles", type=int, default=CYCLES)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--force-pretrain", action="store_true")
    args = parser.parse_args()
    if args.prior_lambda < 0.0:
        raise ValueError("prior_lambda must be non-negative")
    run_dir = args.run_dir.resolve()
    existing_artifacts = [path for path in (run_dir / "best.pt", run_dir / "last.pt", run_dir / "history.csv") if path.exists()]
    if existing_artifacts:
        raise RuntimeError("run directory already contains training artifacts; use an empty directory or remove them manually")

    _set_seed(SEED)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    dynamics_model = SharedDiscreteMarkovGCN(**DYNAMICS_MODEL_CONFIG).to(device)
    train_dataset = LargeDiscreteDynamicsDataset(
        split="train", data_root=DATA_ROOT,
        support_observation_budget=INITIALIZER_OBSERVATION_BUDGET,
        query_observation_budget=DYNAMICS_OBSERVATION_BUDGET,
        source_num_nodes_filter=SOURCE_NUM_NODES_FILTER,
    )
    validation_dataset = LargeDiscreteDynamicsDataset(
        split="validation", data_root=DATA_ROOT,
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
        raise ValueError("training requires 108 graphs x 4 dynamics")
    if validation_dataset.graph_count != 36 or len(validation_dataset) != 144:
        raise ValueError("validation requires 36 graphs x 4 dynamics")

    if args.force_pretrain or not PRETRAINED_DYNAMICS_CHECKPOINT.exists():
        print(
            "[PRETRAIN] Training discrete Markov dynamics and saving to: "
            f"{PRETRAINED_DYNAMICS_CHECKPOINT}"
        )
        pretrain_dynamics_predictor(
            dynamics_model,
            train_dataset,
            validation_dataset,
            device,
            PRETRAIN_STEPS,
            PRETRAIN_VALIDATION_INTERVAL,
        )
    else:
        print(
            "[PRETRAIN] Reusing pretrained dynamics checkpoint: "
            f"{PRETRAINED_DYNAMICS_CHECKPOINT}"
        )
    pretrained_checkpoint = _load_pretrained_dynamics(dynamics_model)

    _set_seed(SEED)
    refiner = SharedLargeGraphRefiner(**REFINER_CONFIG).to(device)
    run_dir.mkdir(parents=True, exist_ok=True)
    optimizer_refiner = torch.optim.AdamW(refiner.parameters(), lr=LR_REFINER, weight_decay=WEIGHT_DECAY)
    optimizer_dynamics = torch.optim.AdamW(dynamics_model.parameters(), lr=LR_DYNAMICS, weight_decay=WEIGHT_DECAY)
    configuration: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "seed": SEED,
        "device": args.device,
        "dataset_version": DATASET_VERSION,
        "dynamics_model": "markov_gcn_adjacency_gated",
        "dynamics_model_config": dict(DYNAMICS_MODEL_CONFIG),
        "dynamics_input_representation": "current_binary_state",
        "dynamics_target": "next_binary_state",
        "dynamics_temporal_history": False,
        "dynamics_self_loop": False,
        "dynamics_graph_aggregation": "raw_soft_adjacency_weighted_sum",
        "dynamics_degree_feature": True,
        "dynamics_self_neighbor_fusion": "concatenate_then_mlp",
        "dynamics_initialization": "pretrained_discrete_markov_dynamics",
        "pretrained_dynamics_checkpoint": str(
            PRETRAINED_DYNAMICS_CHECKPOINT.resolve()
        ),
        "pretrained_dynamics_step": int(pretrained_checkpoint["step"]),
        "pretrain_steps": int(
            pretrained_checkpoint["configuration"]["pretrain_steps"]
        ),
        "pretrain_validation_interval": int(
            pretrained_checkpoint["configuration"][
                "pretrain_validation_interval"
            ]
        ),
        "training_dynamics_mode": "mixed_blind",
        "dynamics_labels_used_for_training": False,
        "structural_labels_used_for_training": False,
        "training_objective": "discrete_dynamics_bce_plus_initializer_prior",
        "prior_lambda": args.prior_lambda,
        "checkpoint_selection": "validation_macro_total_objective",
        "alpha_parameterization": "bounded_sigmoid",
        "alpha_max": REFINER_CONFIG["alpha_max"],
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
        "one_step_transition_count_per_sample": SELECTED_QUERY_ROLLOUTS * NUM_STEPS_PER_ROLLOUT,
        "support_query_disjoint": True,
        "warmup_steps": 0,
        "cycles": args.cycles,
        "refiner_steps": args.refiner_steps,
        "dynamics_steps": args.dynamics_steps,
        "lr_refiner": LR_REFINER,
        "lr_dynamics": LR_DYNAMICS,
        "weight_decay": WEIGHT_DECAY,
        "validation_initial_threshold": None,
        "validation_refined_threshold": None,
    }

    train_indices = list(range(len(train_dataset)))
    history: list[dict[str, Any]] = []
    best_validation_objective = float("inf")
    for epoch in range(1, args.cycles + 1):
        refiner_metrics = train_refiner_phase(refiner, dynamics_model, train_dataset, train_indices, optimizer_refiner, device, args.refiner_steps, args.prior_lambda)
        dynamics_loss = train_dynamics_phase(refiner, dynamics_model, train_dataset, train_indices, optimizer_dynamics, device, args.dynamics_steps)
        validation = validate(refiner, dynamics_model, validation_dataset, device, args.prior_lambda)
        configuration["validation_initial_threshold"] = validation["validation_initial_threshold"]
        configuration["validation_refined_threshold"] = validation["validation_refined_threshold"]
        _write_json(run_dir / "config.json", configuration)
        overall = validation["overall"]
        history.append({
            "epoch": epoch,
            "refiner_dynamics_loss": refiner_metrics["dynamics_loss"],
            "prior_loss": refiner_metrics["prior_loss"],
            "weighted_prior_loss": refiner_metrics["weighted_prior_loss"],
            "refiner_total_loss": refiner_metrics["total_loss"],
            "dynamics_loss": dynamics_loss,
            "validation_macro_dynamics_bce": validation["macro_dynamics_bce"],
            "validation_macro_prior_loss": validation["macro_prior_loss"],
            "validation_macro_weighted_prior_loss": validation["macro_weighted_prior_loss"],
            "validation_macro_total_objective": validation["macro_total_objective"],
            "validation_initial_threshold": validation["validation_initial_threshold"],
            "validation_refined_threshold": validation["validation_refined_threshold"],
            **{f"validation_initial_dynamics_{field}": value for field, value in overall["initial_dynamics"].items()},
            **{f"validation_refined_dynamics_{field}": value for field, value in overall["refined_dynamics"].items()},
            **{f"validation_{field}": overall[field] for field in (
                "dynamics_bce_delta", "dynamics_bce_relative_improvement",
                "dynamics_accuracy_delta", "dynamics_f1_delta",
                "dynamics_average_precision_delta", "dynamics_roc_auc_delta",
            )},
            **{f"validation_initial_{field}": value for field, value in overall["initial"].items()},
            **{f"validation_refined_{field}": value for field, value in overall["refined"].items()},
        })
        _write_history(run_dir / "history.csv", history)
        checkpoint = _checkpoint(
            epoch,
            refiner,
            dynamics_model,
            optimizer_refiner,
            optimizer_dynamics,
            dict(configuration),
            validation,
            dynamics_loss,
            refiner_metrics,
        )
        torch.save(checkpoint, run_dir / "last.pt")
        validation_score = validation["macro_total_objective"]
        if validation_score < best_validation_objective:
            best_validation_objective = validation_score
            torch.save(checkpoint, run_dir / "best.pt")
        print(
            f"Cycle {epoch:03d}/{args.cycles:03d} | refiner dynamics={refiner_metrics['dynamics_loss']:.6f} | "
            f"prior={refiner_metrics['prior_loss']:.6f} | total={refiner_metrics['total_loss']:.6f} | "
            f"dynamics phase={dynamics_loss:.6f} | validation macro BCE={validation['macro_dynamics_bce']:.6f} | "
            f"validation macro total={validation_score:.6f}"
        )


if __name__ == "__main__":
    main()
