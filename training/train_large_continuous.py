"""Train the continuous large refiner using only next-delta MSE."""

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
from torch.nn import functional as F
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

from data_loading.initialization_cache_continuous import (  # noqa: E402
    INPUT_REPRESENTATION,
    KERNEL_MODEL_VERSION,
    KERNEL_SCALES,
    NORMALIZATION,
    load_initialization_cache,
)
from data_loading.large_graph_continuous import (  # noqa: E402
    DATASET_VERSION,
    LargeGraphContinuousDataset,
)
from data_loading.structural_continuous import DYNAMICS_FIELDS  # noqa: E402
from modeling.dynamics_continuous import (  # noqa: E402
    SharedContinuousPairwiseDynamics,
    continuous_dynamics_prediction_loss,
)
from modeling.large_refiner import SharedLargeGraphRefiner  # noqa: E402


SEED = 42
DATA_ROOT = PROJECT_ROOT / "data_generation" / "data" / "large_continuous"
DEFAULT_RUN_DIR = PROJECT_ROOT / "runs" / "large_continuous_prior"
PRETRAINED_DYNAMICS_CHECKPOINT = (
    PROJECT_ROOT / "runs" / "large_continuous" / "best.pt"
)
KERNEL_CHECKPOINT = (
    PROJECT_ROOT
    / "runs"
    / "small_structural_continuous_obs1000"
    / "best.pt"
)
INITIALIZATION_CACHE_ROOT = (
    PROJECT_ROOT / "runs" / "large_continuous" / "initialization_cache"
)
DEVICE = "cuda"
SOURCE_NUM_NODES_FILTER = 500
INITIALIZER_OBSERVATION_BUDGET = 1000
DYNAMICS_OBSERVATION_BUDGET = 1000
SELECTED_SUPPORT_ROLLOUTS = 100
SELECTED_QUERY_ROLLOUTS = 100
NUM_STEPS_PER_ROLLOUT = 10
WARMUP_STEPS = 0
CYCLES = 40
REFINER_STEPS = 50
DYNAMICS_STEPS = 50
LR_REFINER = 1.0e-3
LR_DYNAMICS = 1.0e-3
WEIGHT_DECAY = 1.0e-4
PRIOR_LAMBDA = 1.0e-3
THRESHOLD_CANDIDATES = tuple(np.linspace(0.05, 0.95, 19).tolist())
DYNAMICS_MODEL_CONFIG = {
    "hidden_dim": 128,
    "output_dim": 4,
    "pair_chunk_size": 64,
}
REFINER_CONFIG = {
    "pair_hidden_dim": 64,
    "head_hidden_dim": 128,
    "dropout": 0.0,
}
MODEL_VERSION = "large_continuous_pairwise_markov_delta_prior_v4"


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


def _load_pretrained_dynamics(
    dynamics_model: SharedContinuousPairwiseDynamics,
) -> dict[str, Any]:
    checkpoint = torch.load(
        PRETRAINED_DYNAMICS_CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )
    for field in ("dynamics_model_state_dict", "configuration", "epoch"):
        if field not in checkpoint:
            raise KeyError(
                f"pretrained dynamics checkpoint is missing required key: {field}"
            )
    configuration = checkpoint["configuration"]
    if not isinstance(configuration, dict):
        raise TypeError("pretrained dynamics configuration must be a dictionary")
    expected_configuration = {
        "dynamics_model": "pairwise_markov_adjacency_gated",
        "dynamics_input_representation": (
            "support_normalized_current_state_4d"
        ),
        "dynamics_target": "support_normalized_next_delta_4d",
        "dynamics_normalization_source": "support",
        "dynamics_pair_aggregation": "adjacency_weighted_sum",
        "dynamics_self_loop": False,
        "dynamics_temporal_history": False,
    }
    for field, expected in expected_configuration.items():
        if configuration.get(field) != expected:
            raise ValueError(
                f"pretrained dynamics checkpoint has incompatible {field}"
            )
    pretrained_model_config = configuration.get("dynamics_model_config")
    if (
        pretrained_model_config is not None
        and pretrained_model_config != DYNAMICS_MODEL_CONFIG
    ):
        raise ValueError(
            "pretrained dynamics checkpoint has incompatible model config"
        )
    dynamics_model.load_state_dict(
        checkpoint["dynamics_model_state_dict"],
        strict=True,
    )
    return checkpoint


def _load_initialization(
    dataset: LargeGraphContinuousDataset,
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
    initial_targets = initial_probs[upper[0], upper[1]]
    refined_edge_logits = refined_logits[upper[0], upper[1]]
    return F.binary_cross_entropy_with_logits(
        refined_edge_logits,
        initial_targets,
    )


def warmup_dynamics_predictor(
    refiner: SharedLargeGraphRefiner,
    dynamics_model: SharedContinuousPairwiseDynamics,
    dataset: LargeGraphContinuousDataset,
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
    progress = tqdm(
        range(steps),
        desc="Continuous dynamics warm-up",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    for _ in progress:
        sample_index = random.choice(sample_indices)
        metadata = dataset.sample_metadata(sample_index)
        values = _load_initialization(dataset, sample_index, device)
        dynamics_batch = dataset.load_query_dynamics(sample_index)
        dynamics_state = dynamics_batch["state"].to(device)
        dynamics_target = dynamics_batch["target"].to(device)
        optimizer.zero_grad(set_to_none=True)
        adjacency = torch.sigmoid(values["initial_logits"])
        diagonal = torch.eye(
            int(adjacency.shape[0]), dtype=torch.bool, device=device
        )
        adjacency = adjacency.masked_fill(diagonal, 0.0)
        prediction = dynamics_model(dynamics_state, adjacency)
        loss = continuous_dynamics_prediction_loss(
            prediction, dynamics_target, int(metadata["num_channels"])
        )
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        progress.set_postfix(loss=f"{loss.item():.4f}")
    return float(np.mean(losses))


def train_refiner_phase(
    refiner: SharedLargeGraphRefiner,
    dynamics_model: SharedContinuousPairwiseDynamics,
    dataset: LargeGraphContinuousDataset,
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
    dynamics_losses: list[float] = []
    prior_losses: list[float] = []
    weighted_prior_losses: list[float] = []
    total_losses: list[float] = []
    progress = tqdm(
        range(steps),
        desc="Continuous refiner phase",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    for _ in progress:
        sample_index = random.choice(sample_indices)
        metadata = dataset.sample_metadata(sample_index)
        values = _load_initialization(dataset, sample_index, device)
        dynamics_batch = dataset.load_query_dynamics(sample_index)
        dynamics_state = dynamics_batch["state"].to(device)
        dynamics_target = dynamics_batch["target"].to(device)
        optimizer.zero_grad(set_to_none=True)
        refined_output = _refine(refiner, values)
        prediction = dynamics_model(
            dynamics_state, refined_output["adjacency"]
        )
        dynamics_loss = continuous_dynamics_prediction_loss(
            prediction, dynamics_target, int(metadata["num_channels"])
        )
        prior_loss = _initializer_prior_loss(
            values["initial_logits"], refined_output["logits"]
        )
        weighted_prior_loss = prior_lambda * prior_loss
        total_loss = dynamics_loss + weighted_prior_loss
        total_loss.backward()
        optimizer.step()
        dynamics_losses.append(float(dynamics_loss.item()))
        prior_losses.append(float(prior_loss.item()))
        weighted_prior_losses.append(float(weighted_prior_loss.item()))
        total_losses.append(float(total_loss.item()))
        progress.set_postfix(
            dyn=f"{dynamics_loss.item():.4f}",
            prior=f"{prior_loss.item():.4f}",
            weighted_prior=f"{weighted_prior_loss.item():.4f}",
            total=f"{total_loss.item():.4f}",
        )
    return {
        "dynamics_loss": float(np.mean(dynamics_losses)),
        "prior_loss": float(np.mean(prior_losses)),
        "weighted_prior_loss": float(np.mean(weighted_prior_losses)),
        "total_loss": float(np.mean(total_losses)),
    }


def train_dynamics_phase(
    refiner: SharedLargeGraphRefiner,
    dynamics_model: SharedContinuousPairwiseDynamics,
    dataset: LargeGraphContinuousDataset,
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
    progress = tqdm(
        range(steps),
        desc="Continuous dynamics phase",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    for _ in progress:
        sample_index = random.choice(sample_indices)
        metadata = dataset.sample_metadata(sample_index)
        values = _load_initialization(dataset, sample_index, device)
        dynamics_batch = dataset.load_query_dynamics(sample_index)
        dynamics_state = dynamics_batch["state"].to(device)
        dynamics_target = dynamics_batch["target"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            refined_adjacency = _refine(refiner, values)["adjacency"]
        prediction = dynamics_model(dynamics_state, refined_adjacency)
        loss = continuous_dynamics_prediction_loss(
            prediction, dynamics_target, int(metadata["num_channels"])
        )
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
    labels: np.ndarray, scores: np.ndarray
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
    labels: np.ndarray, scores: np.ndarray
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
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, float]:
    predictions = scores >= threshold
    return {
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "jaccard": float(jaccard_score(labels, predictions, zero_division=0)),
        "true_density": float(labels.mean()),
        "predicted_density": float(predictions.mean()),
    }


def _dynamics_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    num_channels: int,
) -> dict[str, float | None]:
    pred = prediction[..., :num_channels].reshape(-1)
    true = target[..., :num_channels].reshape(-1)
    residual = pred - true
    mse = torch.mean(residual.square())
    pred_centered = pred - torch.mean(pred)
    true_centered = true - torch.mean(true)
    target_variance = torch.sum(true_centered.square())
    pred_variance = torch.sum(pred_centered.square())
    r2 = (
        float((1.0 - torch.sum(residual.square()) / target_variance).item())
        if float(target_variance.item()) > 1.0e-12
        else None
    )
    pearson_r = (
        float(
            (
                torch.sum(pred_centered * true_centered)
                / torch.sqrt(pred_variance * target_variance)
            ).item()
        )
        if (
            float(pred_variance.item()) > 1.0e-12
            and float(target_variance.item()) > 1.0e-12
        )
        else None
    )
    return {
        "mse": float(mse.item()),
        "rmse": float(torch.sqrt(mse).item()),
        "mae": float(torch.mean(torch.abs(residual)).item()),
        "r2": r2,
        "pearson_r": pearson_r,
    }


def _select_global_threshold(
    graph_scores: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    results = []
    for threshold in THRESHOLD_CANDIDATES:
        metrics = [
            _threshold_metrics(labels, scores, threshold)
            for labels, scores in graph_scores
        ]
        results.append(
            (
                threshold,
                float(np.mean([value["f1"] for value in metrics])),
                float(np.mean([value["jaccard"] for value in metrics])),
            )
        )
    return float(max(results, key=lambda value: (value[1], value[2], -value[0]))[0])


def _mean_optional(values: list[float | None]) -> float | None:
    retained = [value for value in values if value is not None]
    return float(np.mean(retained)) if retained else None


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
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
    refiner_fields = (
        "alpha",
        "delta_log_degree",
        "degree_scale",
        "initial_mean_soft_degree",
        "target_mean_soft_degree",
        "refined_mean_soft_degree",
        "calibration_bias",
    )
    dynamics_fields = ("mse", "rmse", "mae", "r2", "pearson_r")
    return {
        "sample_count": len(records),
        "dynamics_mse": float(
            np.mean([record["dynamics_mse"] for record in records])
        ),
        "prior_loss": float(
            np.mean([record["prior_loss"] for record in records])
        ),
        "weighted_prior_loss": float(
            np.mean([record["weighted_prior_loss"] for record in records])
        ),
        "total_objective": float(
            np.mean([record["total_objective"] for record in records])
        ),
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
        "dynamics_mse_delta": _mean_optional(
            [record["dynamics_mse_delta"] for record in records]
        ),
        "dynamics_mse_relative_improvement": _mean_optional(
            [
                record["dynamics_mse_relative_improvement"]
                for record in records
            ]
        ),
        **{
            field: float(np.mean([record[field] for record in records]))
            for field in refiner_fields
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
    dynamics_model: SharedContinuousPairwiseDynamics,
    dataset: LargeGraphContinuousDataset,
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
        dynamics_batch = dataset.load_query_dynamics(sample_index)
        dynamics_state = dynamics_batch["state"].to(device)
        dynamics_target = dynamics_batch["target"].to(device)
        with torch.no_grad():
            initial_adjacency = torch.sigmoid(values["initial_logits"])
            diagonal = torch.eye(
                int(initial_adjacency.shape[0]), dtype=torch.bool, device=device
            )
            initial_adjacency = initial_adjacency.masked_fill(diagonal, 0.0)
            refined_output = _refine(refiner, values)
            initial_dynamics_prediction = dynamics_model(
                dynamics_state, initial_adjacency
            )
            refined_dynamics_prediction = dynamics_model(
                dynamics_state, refined_output["adjacency"]
            )
            num_channels = int(metadata["num_channels"])
            initial_dynamics_metrics = _dynamics_metrics(
                initial_dynamics_prediction, dynamics_target, num_channels
            )
            refined_dynamics_metrics = _dynamics_metrics(
                refined_dynamics_prediction, dynamics_target, num_channels
            )
            dynamics_mse = continuous_dynamics_prediction_loss(
                refined_dynamics_prediction, dynamics_target, num_channels
            )
            prior_loss = _initializer_prior_loss(
                values["initial_logits"], refined_output["logits"]
            )
            weighted_prior_loss = prior_lambda * prior_loss
            total_objective = dynamics_mse + weighted_prior_loss

        adjacency = dataset.load_adjacency(sample_index).to(device)
        labels, initial_scores = _edge_arrays(adjacency, initial_adjacency)
        _, refined_scores = _edge_arrays(
            adjacency, refined_output["adjacency"]
        )
        initial_graph_scores.append((labels, initial_scores))
        refined_graph_scores.append((labels, refined_scores))
        dynamics_mse_delta = (
            refined_dynamics_metrics["mse"]
            - initial_dynamics_metrics["mse"]
        )
        dynamics_mse_relative_improvement = (
            (
                initial_dynamics_metrics["mse"]
                - refined_dynamics_metrics["mse"]
            )
            / initial_dynamics_metrics["mse"]
            if initial_dynamics_metrics["mse"] > 1.0e-12
            else None
        )
        records.append(
            {
                **metadata,
                "dynamics_mse": float(dynamics_mse.item()),
                "initial_dynamics": initial_dynamics_metrics,
                "refined_dynamics": refined_dynamics_metrics,
                "dynamics_mse_delta": dynamics_mse_delta,
                "dynamics_mse_relative_improvement": (
                    dynamics_mse_relative_improvement
                ),
                "prior_loss": float(prior_loss.item()),
                "weighted_prior_loss": float(weighted_prior_loss.item()),
                "total_objective": float(total_objective.item()),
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

    initial_threshold = _select_global_threshold(initial_graph_scores)
    refined_threshold = _select_global_threshold(refined_graph_scores)
    for record, (labels, initial_scores), (_, refined_scores) in zip(
        records, initial_graph_scores, refined_graph_scores
    ):
        record["initial"].update(
            _threshold_metrics(labels, initial_scores, initial_threshold)
        )
        record["refined"].update(
            _threshold_metrics(labels, refined_scores, refined_threshold)
        )
    by_dynamics = {
        dynamics: _aggregate(
            [record for record in records if record["dynamics"] == dynamics]
        )
        for dynamics in DYNAMICS_FIELDS
    }
    graph_families = sorted({str(record["graph_family"]) for record in records})
    return {
        "validation_initial_threshold": initial_threshold,
        "validation_refined_threshold": refined_threshold,
        "macro_dynamics_mse": float(
            np.mean([group["dynamics_mse"] for group in by_dynamics.values()])
        ),
        "macro_prior_loss": float(
            np.mean([group["prior_loss"] for group in by_dynamics.values()])
        ),
        "macro_weighted_prior_loss": float(
            np.mean(
                [
                    group["weighted_prior_loss"]
                    for group in by_dynamics.values()
                ]
            )
        ),
        "macro_total_objective": float(
            np.mean(
                [group["total_objective"] for group in by_dynamics.values()]
            )
        ),
        "overall": _aggregate(records),
        "by_dynamics": by_dynamics,
        "by_graph_family": {
            family: _aggregate(
                [record for record in records if record["graph_family"] == family]
            )
            for family in graph_families
        },
    }


def _checkpoint(
    epoch: int,
    refiner: SharedLargeGraphRefiner,
    dynamics_model: SharedContinuousPairwiseDynamics,
    optimizer_refiner: torch.optim.Optimizer,
    optimizer_dynamics: torch.optim.Optimizer,
    configuration: dict[str, Any],
    validation: dict[str, Any],
    warmup_loss: float | None,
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
        "validation_initial_threshold": validation[
            "validation_initial_threshold"
        ],
        "validation_refined_threshold": validation[
            "validation_refined_threshold"
        ],
        "validation_macro_dynamics_mse": validation["macro_dynamics_mse"],
        "validation_macro_prior_loss": validation["macro_prior_loss"],
        "validation_macro_weighted_prior_loss": validation[
            "macro_weighted_prior_loss"
        ],
        "validation_macro_total_objective": validation[
            "macro_total_objective"
        ],
        "warmup_dynamics_loss": warmup_loss,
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
    parser.add_argument("--refiner-steps", type=int, default=REFINER_STEPS)
    parser.add_argument("--dynamics-steps", type=int, default=DYNAMICS_STEPS)
    parser.add_argument("--cycles", type=int, default=CYCLES)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--prior-lambda", type=float, default=PRIOR_LAMBDA)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = parser.parse_args()
    if args.prior_lambda < 0.0:
        raise ValueError("prior_lambda must be non-negative")
    run_dir = args.run_dir.resolve()
    existing_artifacts = [
        path
        for path in (
            run_dir / "best.pt",
            run_dir / "last.pt",
            run_dir / "history.csv",
        )
        if path.exists()
    ]
    if existing_artifacts:
        raise RuntimeError(
            "run directory already contains training artifacts; use an empty "
            "directory or remove them manually"
        )

    _set_seed(SEED)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    refiner = SharedLargeGraphRefiner(**REFINER_CONFIG).to(device)
    dynamics_model = SharedContinuousPairwiseDynamics(
        **DYNAMICS_MODEL_CONFIG
    ).to(device)
    pretrained_checkpoint = _load_pretrained_dynamics(dynamics_model)

    train_dataset = LargeGraphContinuousDataset(
        split="train",
        data_root=DATA_ROOT,
        support_observation_budget=INITIALIZER_OBSERVATION_BUDGET,
        query_observation_budget=DYNAMICS_OBSERVATION_BUDGET,
        source_num_nodes_filter=SOURCE_NUM_NODES_FILTER,
    )
    validation_dataset = LargeGraphContinuousDataset(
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
        raise ValueError("training requires 108 graphs x 4 dynamics")
    if validation_dataset.graph_count != 36 or len(validation_dataset) != 144:
        raise ValueError("validation requires 36 graphs x 4 dynamics")

    run_dir.mkdir(parents=True, exist_ok=True)
    optimizer_refiner = torch.optim.AdamW(
        refiner.parameters(), lr=LR_REFINER, weight_decay=WEIGHT_DECAY
    )
    optimizer_dynamics = torch.optim.AdamW(
        dynamics_model.parameters(),
        lr=LR_DYNAMICS,
        weight_decay=WEIGHT_DECAY,
    )
    configuration: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "seed": SEED,
        "device": args.device,
        "dataset_version": DATASET_VERSION,
        "input_representation": INPUT_REPRESENTATION,
        "normalization": NORMALIZATION,
        "dynamics_input_representation": "support_normalized_current_state_4d",
        "dynamics_target": "support_normalized_next_delta_4d",
        "dynamics_normalization_source": "support",
        "dynamics_metric_space": "support_normalized_next_delta",
        "legacy_dynamics_mse_field": "refined_dynamics_mse",
        "dynamics_model": "pairwise_markov_adjacency_gated",
        "dynamics_pair_message": "phi_concat_target_source",
        "dynamics_pair_aggregation": "adjacency_weighted_sum",
        "dynamics_self_loop": False,
        "dynamics_temporal_history": False,
        "pair_chunk_size": DYNAMICS_MODEL_CONFIG["pair_chunk_size"],
        "dynamics_model_config": dict(DYNAMICS_MODEL_CONFIG),
        "dynamics_initialization": (
            "pretrained_from_pure_dynamics_baseline"
        ),
        "pretrained_dynamics_checkpoint": str(
            PRETRAINED_DYNAMICS_CHECKPOINT.resolve()
        ),
        "pretrained_dynamics_epoch": int(pretrained_checkpoint["epoch"]),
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
        "training_objective": (
            "continuous_dynamics_mse_plus_initializer_prior"
        ),
        "prior_lambda": args.prior_lambda,
        "checkpoint_selection": "validation_macro_total_objective",
        "structural_labels_used_for_training": False,
        "training_dynamics_mode": "mixed_blind",
        "dynamics_specific_loss_weights": False,
        "warmup_steps": WARMUP_STEPS,
        "cycles": args.cycles,
        "refiner_steps": args.refiner_steps,
        "dynamics_steps": args.dynamics_steps,
        "lr_refiner": LR_REFINER,
        "lr_dynamics": LR_DYNAMICS,
        "weight_decay": WEIGHT_DECAY,
        "validation_initial_threshold": None,
        "validation_refined_threshold": None,
    }
    if "model_version" in pretrained_checkpoint:
        configuration["pretrained_dynamics_model_version"] = (
            pretrained_checkpoint["model_version"]
        )

    train_indices = list(range(len(train_dataset)))
    warmup_loss = None
    history: list[dict[str, Any]] = []
    best_validation_objective = float("inf")
    for epoch in range(1, args.cycles + 1):
        refiner_metrics = train_refiner_phase(
            refiner,
            dynamics_model,
            train_dataset,
            train_indices,
            optimizer_refiner,
            device,
            args.refiner_steps,
            args.prior_lambda,
        )
        dynamics_loss = train_dynamics_phase(
            refiner,
            dynamics_model,
            train_dataset,
            train_indices,
            optimizer_dynamics,
            device,
            args.dynamics_steps,
        )
        validation = validate(
            refiner,
            dynamics_model,
            validation_dataset,
            device,
            args.prior_lambda,
        )
        configuration["validation_initial_threshold"] = validation[
            "validation_initial_threshold"
        ]
        configuration["validation_refined_threshold"] = validation[
            "validation_refined_threshold"
        ]
        _write_json(run_dir / "config.json", configuration)
        overall = validation["overall"]
        history.append(
            {
                "epoch": epoch,
                "refiner_dynamics_loss": refiner_metrics["dynamics_loss"],
                "prior_loss": refiner_metrics["prior_loss"],
                "weighted_prior_loss": refiner_metrics[
                    "weighted_prior_loss"
                ],
                "refiner_total_loss": refiner_metrics["total_loss"],
                "refiner_loss": refiner_metrics["total_loss"],
                "dynamics_loss": dynamics_loss,
                "validation_macro_dynamics_mse": validation[
                    "macro_dynamics_mse"
                ],
                "validation_macro_prior_loss": validation[
                    "macro_prior_loss"
                ],
                "validation_macro_weighted_prior_loss": validation[
                    "macro_weighted_prior_loss"
                ],
                "validation_macro_total_objective": validation[
                    "macro_total_objective"
                ],
                "validation_initial_threshold": validation[
                    "validation_initial_threshold"
                ],
                "validation_refined_threshold": validation[
                    "validation_refined_threshold"
                ],
                **{
                    f"validation_initial_dynamics_{field}": value
                    for field, value in overall["initial_dynamics"].items()
                },
                **{
                    f"validation_refined_dynamics_{field}": value
                    for field, value in overall["refined_dynamics"].items()
                },
                "validation_dynamics_mse_delta": overall[
                    "dynamics_mse_delta"
                ],
                "validation_dynamics_mse_relative_improvement": overall[
                    "dynamics_mse_relative_improvement"
                ],
                **{
                    f"validation_initial_{field}": value
                    for field, value in overall["initial"].items()
                },
                **{
                    f"validation_refined_{field}": value
                    for field, value in overall["refined"].items()
                },
            }
        )
        _write_history(run_dir / "history.csv", history)
        checkpoint = _checkpoint(
            epoch,
            refiner,
            dynamics_model,
            optimizer_refiner,
            optimizer_dynamics,
            dict(configuration),
            validation,
            warmup_loss,
            dynamics_loss,
            refiner_metrics,
        )
        torch.save(checkpoint, run_dir / "last.pt")
        validation_score = validation["macro_total_objective"]
        if validation_score < best_validation_objective:
            best_validation_objective = validation_score
            torch.save(checkpoint, run_dir / "best.pt")
        print(
            f"Cycle {epoch:03d}/{args.cycles:03d} | "
            f"dyn={refiner_metrics['dynamics_loss']:.6f} | "
            f"prior={refiner_metrics['prior_loss']:.6f} | "
            "weighted prior="
            f"{refiner_metrics['weighted_prior_loss']:.6f} | "
            f"total={refiner_metrics['total_loss']:.6f} | "
            f"dynamics phase={dynamics_loss:.6f} | "
            "validation macro dynamics MSE="
            f"{validation['macro_dynamics_mse']:.6f} | "
            "validation macro prior="
            f"{validation['macro_prior_loss']:.6f} | "
            "validation macro weighted prior="
            f"{validation['macro_weighted_prior_loss']:.6f} | "
            "validation macro total="
            f"{validation['macro_total_objective']:.6f} | "
            "initial threshold="
            f"{validation['validation_initial_threshold']:.3f} | "
            "refined threshold="
            f"{validation['validation_refined_threshold']:.3f}"
        )


if __name__ == "__main__":
    main()
