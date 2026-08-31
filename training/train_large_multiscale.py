"""Alternating dynamics-only post-training for large multiscale structure inference."""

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
import wandb
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    jaccard_score,
    precision_recall_curve,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loading.large_graph_structural import (  # noqa: E402
    LargeGraphDynamicsDataset,
    collate_large_graph_sample,
)
from modeling.dense_gin_dynamics import (  # noqa: E402
    SharedDenseGIN,
    SharedDynamicsTCN,
    dynamics_prediction_loss,
)
from modeling.large_multiscale_structural import (  # noqa: E402
    DEFAULT_SCALES,
    LargeMultiscaleStructuralModel,
    SCALE_FUSION_CONFIG,
    coverage_statistics,
)


SEED = 42
NUM_WORKERS = 0
DYNAMICS_LEARNING_RATE = 1.0e-3
FUSION_LEARNING_RATE = 1.0e-3
WEIGHT_DECAY = 1.0e-4
THRESHOLD_CANDIDATES = tuple(np.linspace(0.05, 0.95, 19).tolist())
DYNAMICS_TCN_CONFIG = {
    "input_dim": 1,
    "hidden_dim": 128,
    "tcn_layers": 2,
    "dropout": 0.1,
}
DENSE_GIN_CONFIG = {"hidden_dim": 128, "num_layers": 2}
HISTORY_FIELDS = [
    "cycle",
    "train_dynamics_phase_loss",
    "train_fusion_phase_loss",
    "validation_dynamics_loss",
    "validation_dynamics_loss_zero_A",
    "validation_dynamics_loss_shuffled_A",
    "validation_zero_graph_penalty",
    "validation_shuffled_graph_penalty",
    "validation_macro_average_precision",
    "validation_macro_roc_auc",
    "validation_macro_pr_auc",
    "validation_macro_f1",
    "validation_macro_jaccard",
    "validation_selected_threshold",
]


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


def _ranking_metrics(
    soft_adjacency: torch.Tensor,
    adjacency: torch.Tensor,
) -> tuple[dict[str, float | None], np.ndarray, np.ndarray]:
    num_nodes = int(adjacency.shape[0])
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    labels = adjacency[upper[0], upper[1]].detach().cpu().numpy()
    scores = soft_adjacency[upper[0], upper[1]].detach().cpu().numpy()
    precision, recall, _ = precision_recall_curve(labels, scores)
    roc_auc = None
    if np.unique(labels).size == 2:
        roc_auc = float(roc_auc_score(labels, scores))
    return {
        "roc_auc": roc_auc,
        "pr_auc": float(auc(recall[::-1], precision[::-1])),
        "average_precision": float(average_precision_score(labels, scores)),
        "true_density": float(labels.mean()),
    }, labels, scores


def _select_validation_threshold(
    rows: list[dict[str, Any]],
    label_score_pairs: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    threshold_results = []
    for threshold in THRESHOLD_CANDIDATES:
        f1_values = []
        jaccard_values = []
        for labels, scores in label_score_pairs:
            predictions = (scores >= threshold).astype(np.float32)
            f1_values.append(f1_score(labels, predictions, zero_division=0))
            jaccard_values.append(
                jaccard_score(labels, predictions, zero_division=0)
            )
        threshold_results.append(
            (threshold, float(np.mean(f1_values)), float(np.mean(jaccard_values)))
        )
    selected_threshold, _, _ = max(
        threshold_results,
        key=lambda item: (item[1], item[0]),
    )
    for row, (labels, scores) in zip(rows, label_score_pairs):
        predictions = (scores >= selected_threshold).astype(np.float32)
        row["f1"] = float(f1_score(labels, predictions, zero_division=0))
        row["jaccard"] = float(
            jaccard_score(labels, predictions, zero_division=0)
        )
        row["predicted_density"] = float(predictions.mean())
    return float(selected_threshold)


def _deterministic_node_permutation(
    num_nodes: int,
    sample_index: int,
    device: torch.device,
) -> torch.Tensor:
    if num_nodes <= 1:
        raise ValueError("graph-dependence permutation requires N > 1")
    rng = np.random.default_rng(
        np.random.SeedSequence([SEED, sample_index, 2])
    )
    permutation = rng.permutation(num_nodes)
    identity = np.arange(num_nodes)
    if np.array_equal(permutation, identity):
        permutation = np.roll(permutation, 1)
    if np.array_equal(permutation, identity):
        raise RuntimeError("shuffled graph permutation is identity")
    return torch.as_tensor(permutation.copy(), dtype=torch.long, device=device)


def _macro_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    roc_auc_values = [
        float(row["roc_auc"])
        for row in rows
        if row["roc_auc"] is not None
    ]
    return {
        "sample_count": len(rows),
        "macro_dynamics_loss_predicted_A": float(
            np.mean([row["dynamics_loss_predicted_A"] for row in rows])
        ),
        "macro_dynamics_loss_zero_A": float(
            np.mean([row["dynamics_loss_zero_A"] for row in rows])
        ),
        "macro_dynamics_loss_shuffled_A": float(
            np.mean([row["dynamics_loss_shuffled_A"] for row in rows])
        ),
        "macro_zero_graph_penalty": float(
            np.mean([row["zero_graph_penalty"] for row in rows])
        ),
        "macro_shuffled_graph_penalty": float(
            np.mean([row["shuffled_graph_penalty"] for row in rows])
        ),
        "macro_average_precision": float(
            np.mean([row["average_precision"] for row in rows])
        ),
        "macro_roc_auc": (
            float(np.mean(roc_auc_values)) if roc_auc_values else None
        ),
        "roc_auc_sample_count": len(roc_auc_values),
        "single_class_samples_excluded_from_roc_auc": (
            len(rows) - len(roc_auc_values)
        ),
        "macro_pr_auc": float(np.mean([row["pr_auc"] for row in rows])),
        "macro_f1": float(np.mean([row["f1"] for row in rows])),
        "macro_jaccard": float(np.mean([row["jaccard"] for row in rows])),
        "mean_true_density": float(
            np.mean([row["true_density"] for row in rows])
        ),
        "mean_predicted_density": float(
            np.mean([row["predicted_density"] for row in rows])
        ),
    }


def _group_summary(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row[field]), []).append(row)
    return {key: _macro_summary(group) for key, group in groups.items()}


def _coverage_summary(
    structural_output: dict[str, Any],
) -> dict[int, dict[str, float]]:
    return {
        scale: {
            **coverage_statistics(structural_output["coverage"][scale]),
            "windows": float(len(structural_output["windows"][scale])),
        }
        for scale in DEFAULT_SCALES
    }


def train_dynamics_phase(
    structural_model: LargeMultiscaleStructuralModel,
    dynamics_tcn: SharedDynamicsTCN,
    dense_gin: SharedDenseGIN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    window_batch_size: int,
) -> float:
    _set_trainable(structural_model, False)
    _set_trainable(dynamics_tcn, True)
    _set_trainable(dense_gin, True)
    structural_model.eval()
    dynamics_tcn.train()
    dense_gin.train()
    loss_sum = 0.0
    sample_count = 0
    progress = tqdm(
        loader,
        desc="Dynamics phase",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=False,
    )
    for sample in progress:
        support_x = sample["support_x"].to(device)
        query_x = sample["query_x"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            soft_adjacency = structural_model(
                support_x,
                window_batch_size,
            )["soft_adjacency"]
        temporal_hidden = dynamics_tcn(query_x)
        next_state_logits = dense_gin(temporal_hidden, soft_adjacency)
        loss = dynamics_prediction_loss(next_state_logits, query_x)
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.item())
        sample_count += 1
        progress.set_postfix(loss=f"{loss.item():.4f}")
    return loss_sum / sample_count


def train_fusion_phase(
    structural_model: LargeMultiscaleStructuralModel,
    dynamics_tcn: SharedDynamicsTCN,
    dense_gin: SharedDenseGIN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    window_batch_size: int,
) -> float:
    _set_trainable(structural_model.scale_fusion, True)
    for kernel in structural_model.kernels.values():
        kernel.requires_grad_(False)
        kernel.eval()
    _set_trainable(dynamics_tcn, False)
    _set_trainable(dense_gin, False)
    structural_model.train()
    dynamics_tcn.eval()
    dense_gin.eval()
    loss_sum = 0.0
    sample_count = 0
    progress = tqdm(
        loader,
        desc="Fusion phase",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=False,
    )
    for sample in progress:
        support_x = sample["support_x"].to(device)
        query_x = sample["query_x"].to(device)
        optimizer.zero_grad(set_to_none=True)
        structural_output = structural_model(
            support_x,
            window_batch_size,
        )
        temporal_hidden = dynamics_tcn(query_x)
        next_state_logits = dense_gin(
            temporal_hidden,
            structural_output["soft_adjacency"],
        )
        loss = dynamics_prediction_loss(next_state_logits, query_x)
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.item())
        sample_count += 1
        progress.set_postfix(loss=f"{loss.item():.4f}")
    _set_trainable(dynamics_tcn, True)
    _set_trainable(dense_gin, True)
    return loss_sum / sample_count


def validate(
    structural_model: LargeMultiscaleStructuralModel,
    dynamics_tcn: SharedDynamicsTCN,
    dense_gin: SharedDenseGIN,
    loader: DataLoader,
    device: torch.device,
    window_batch_size: int,
) -> dict[str, Any]:
    structural_model.eval()
    dynamics_tcn.eval()
    dense_gin.eval()
    rows: list[dict[str, Any]] = []
    label_score_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    coverage_values: dict[int, list[dict[str, float]]] = {
        scale: [] for scale in DEFAULT_SCALES
    }
    delta_abs_means: list[float] = []
    delta_abs_maxes: list[float] = []
    base_abs_means: list[float] = []
    fused_abs_means: list[float] = []
    progress = tqdm(
        loader,
        desc="Large validation",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=False,
    )
    with torch.no_grad():
        for sample in progress:
            support_x = sample["support_x"].to(device)
            query_x = sample["query_x"].to(device)
            structural_output = structural_model(
                support_x,
                window_batch_size,
            )
            temporal_hidden = dynamics_tcn(query_x)
            predicted_logits = dense_gin(
                temporal_hidden,
                structural_output["soft_adjacency"],
            )
            predicted_loss = dynamics_prediction_loss(
                predicted_logits,
                query_x,
            )
            zero_adjacency = torch.zeros_like(
                structural_output["soft_adjacency"]
            )
            zero_logits = dense_gin(temporal_hidden, zero_adjacency)
            zero_loss = dynamics_prediction_loss(zero_logits, query_x)
            permutation = _deterministic_node_permutation(
                sample["num_nodes"],
                sample["sample_index"],
                device,
            )
            shuffled_adjacency = structural_output["soft_adjacency"][
                permutation
            ][:, permutation]
            shuffled_logits = dense_gin(temporal_hidden, shuffled_adjacency)
            shuffled_loss = dynamics_prediction_loss(shuffled_logits, query_x)
            metrics, labels, scores = _ranking_metrics(
                structural_output["soft_adjacency"],
                sample["adjacency"].to(device),
            )
            predicted_loss_value = float(predicted_loss.item())
            zero_loss_value = float(zero_loss.item())
            shuffled_loss_value = float(shuffled_loss.item())
            rows.append(
                {
                    "relative_path": sample["relative_path"],
                    "dynamics": sample["dynamics"],
                    "source_num_nodes": sample["source_num_nodes"],
                    "num_nodes": sample["num_nodes"],
                    "graph_family": sample["graph_family"],
                    "dynamics_loss_predicted_A": predicted_loss_value,
                    "dynamics_loss_zero_A": zero_loss_value,
                    "dynamics_loss_shuffled_A": shuffled_loss_value,
                    "zero_graph_penalty": (
                        zero_loss_value - predicted_loss_value
                    ),
                    "shuffled_graph_penalty": (
                        shuffled_loss_value - predicted_loss_value
                    ),
                    **metrics,
                }
            )
            label_score_pairs.append((labels, scores))
            delta_abs_means.append(
                float(structural_output["delta_logits"].abs().mean())
            )
            delta_abs_maxes.append(
                float(structural_output["delta_logits"].abs().max())
            )
            base_abs_means.append(
                float(structural_output["base_logits"].abs().mean())
            )
            fused_abs_means.append(
                float(structural_output["fused_logits"].abs().mean())
            )
            sample_coverage = _coverage_summary(structural_output)
            for scale in DEFAULT_SCALES:
                coverage_values[scale].append(sample_coverage[scale])

    selected_threshold = _select_validation_threshold(rows, label_score_pairs)
    summary = {
        "dynamics_loss": float(
            np.mean([row["dynamics_loss_predicted_A"] for row in rows])
        ),
        "selected_threshold": selected_threshold,
        **_macro_summary(rows),
        "by_dynamics": _group_summary(rows, "dynamics"),
        "by_num_nodes": _group_summary(rows, "num_nodes"),
        "by_source_num_nodes": _group_summary(rows, "source_num_nodes"),
        "by_graph_family": _group_summary(rows, "graph_family"),
        "fusion_diagnostics": {
            "delta_abs_mean": float(np.mean(delta_abs_means)),
            "delta_abs_max": float(np.max(delta_abs_maxes)),
            "base_logit_abs_mean": float(np.mean(base_abs_means)),
            "fused_logit_abs_mean": float(np.mean(fused_abs_means)),
        },
        "coverage": {
            str(scale): {
                field: float(
                    np.mean([value[field] for value in coverage_values[scale]])
                )
                for field in ("min", "mean", "max", "windows")
            }
            for scale in DEFAULT_SCALES
        },
    }
    return summary


def _validation_wandb_payload(
    cycle: int,
    validation: dict[str, Any],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "cycle": cycle,
        "validation/dynamics_loss": validation["dynamics_loss"],
        "validation/Dynamics_BCE_predicted_A": validation[
            "macro_dynamics_loss_predicted_A"
        ],
        "validation/Dynamics_BCE_zero_A": validation[
            "macro_dynamics_loss_zero_A"
        ],
        "validation/Dynamics_BCE_shuffled_A": validation[
            "macro_dynamics_loss_shuffled_A"
        ],
        "validation/ZeroGraph_Penalty": validation[
            "macro_zero_graph_penalty"
        ],
        "validation/ShuffledGraph_Penalty": validation[
            "macro_shuffled_graph_penalty"
        ],
        "validation/Macro_AP": validation["macro_average_precision"],
        "validation/Macro_PR_AUC": validation["macro_pr_auc"],
        "validation/F1": validation["macro_f1"],
        "validation/Jaccard": validation["macro_jaccard"],
        "validation/selected_threshold": validation["selected_threshold"],
        "density/true": validation["mean_true_density"],
        "density/predicted": validation["mean_predicted_density"],
        "fusion/delta_abs_mean": validation["fusion_diagnostics"][
            "delta_abs_mean"
        ],
        "fusion/delta_abs_max": validation["fusion_diagnostics"][
            "delta_abs_max"
        ],
        "fusion/base_logit_abs_mean": validation["fusion_diagnostics"][
            "base_logit_abs_mean"
        ],
        "fusion/fused_logit_abs_mean": validation["fusion_diagnostics"][
            "fused_logit_abs_mean"
        ],
    }
    if validation["macro_roc_auc"] is not None:
        payload["validation/Macro_ROC_AUC"] = validation["macro_roc_auc"]
    for scale in DEFAULT_SCALES:
        payload[f"coverage/K{scale}_mean"] = validation["coverage"][
            str(scale)
        ]["mean"]
        payload[f"coverage/K{scale}_min"] = validation["coverage"][
            str(scale)
        ]["min"]
        payload[f"windows/K{scale}"] = validation["coverage"][str(scale)][
            "windows"
        ]
    return payload


def _history_row(
    cycle: int,
    dynamics_phase_loss: float | None,
    fusion_phase_loss: float | None,
    validation: dict[str, Any],
) -> dict[str, Any]:
    return {
        "cycle": cycle,
        "train_dynamics_phase_loss": dynamics_phase_loss,
        "train_fusion_phase_loss": fusion_phase_loss,
        "validation_dynamics_loss": validation["dynamics_loss"],
        "validation_dynamics_loss_zero_A": validation[
            "macro_dynamics_loss_zero_A"
        ],
        "validation_dynamics_loss_shuffled_A": validation[
            "macro_dynamics_loss_shuffled_A"
        ],
        "validation_zero_graph_penalty": validation[
            "macro_zero_graph_penalty"
        ],
        "validation_shuffled_graph_penalty": validation[
            "macro_shuffled_graph_penalty"
        ],
        "validation_macro_average_precision": validation[
            "macro_average_precision"
        ],
        "validation_macro_roc_auc": validation["macro_roc_auc"],
        "validation_macro_pr_auc": validation["macro_pr_auc"],
        "validation_macro_f1": validation["macro_f1"],
        "validation_macro_jaccard": validation["macro_jaccard"],
        "validation_selected_threshold": validation["selected_threshold"],
    }


def _checkpoint(
    cycle: int,
    structural_model: LargeMultiscaleStructuralModel,
    dynamics_tcn: SharedDynamicsTCN,
    dense_gin: SharedDenseGIN,
    dynamics_optimizer: torch.optim.Optimizer,
    fusion_optimizer: torch.optim.Optimizer,
    configuration: dict[str, Any],
    validation: dict[str, Any],
    selected_threshold: float,
) -> dict[str, Any]:
    return {
        "cycle": cycle,
        "structural_kernel_state_dicts": {
            str(scale): structural_model.kernels[str(scale)].state_dict()
            for scale in DEFAULT_SCALES
        },
        "scale_fusion_state_dict": structural_model.scale_fusion.state_dict(),
        "dynamics_tcn_state_dict": dynamics_tcn.state_dict(),
        "dense_gin_state_dict": dense_gin.state_dict(),
        "dynamics_optimizer_state_dict": dynamics_optimizer.state_dict(),
        "fusion_optimizer_state_dict": fusion_optimizer.state_dict(),
        "configuration": configuration,
        "validation_dynamics_loss": validation["dynamics_loss"],
        "validation_structural_metrics": validation,
        "selected_threshold": selected_threshold,
    }


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Large-graph multiscale dynamics-only post-training."
    )
    parser.add_argument(
        "--train-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation/data/v2_expanded_5k_obs1000",
    )
    parser.add_argument(
        "--validation-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation/data/v2_obs1000",
    )
    parser.add_argument(
        "--small-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "runs/v3_supervised_structural/best.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs/large_multiscale_transformer",
    )
    parser.add_argument("--min-nodes", type=int, default=50)
    parser.add_argument("--max-nodes", type=int, default=100)
    parser.add_argument("--observation-budget", type=int, default=100)
    parser.add_argument("--query-observation-budget", type=int, default=100)
    parser.add_argument("--window-batch-size", type=int, default=16)
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--dynamics-epochs-per-cycle", type=int, default=1)
    parser.add_argument("--fusion-epochs-per-cycle", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    _set_seed(SEED)
    if args.cycles <= 0:
        raise ValueError("cycles must be positive")
    if args.dynamics_epochs_per_cycle <= 0:
        raise ValueError("dynamics epochs per cycle must be positive")
    if args.fusion_epochs_per_cycle <= 0:
        raise ValueError("fusion epochs per cycle must be positive")
    if args.window_batch_size <= 0:
        raise ValueError("window_batch_size must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    train_dataset = LargeGraphDynamicsDataset(
        "train",
        args.train_root,
        observation_budget=args.observation_budget,
        query_observation_budget=args.query_observation_budget,
        min_nodes=args.min_nodes,
        max_nodes=args.max_nodes,
        randomize_rollouts=True,
        sampling_seed=SEED,
        include_adjacency=False,
    )
    validation_dataset = LargeGraphDynamicsDataset(
        "validation",
        args.validation_root,
        observation_budget=args.observation_budget,
        query_observation_budget=args.query_observation_budget,
        min_nodes=args.min_nodes,
        max_nodes=args.max_nodes,
        randomize_rollouts=False,
        sampling_seed=SEED,
        include_adjacency=True,
    )
    if train_dataset.num_steps_per_rollout != validation_dataset.num_steps_per_rollout:
        raise ValueError("train and validation num_steps must match")
    print(
        "Support observation budget: "
        f"{train_dataset.observation_budget} transitions "
        f"({train_dataset.selected_support_rollouts} rollouts)"
    )
    print(
        "Query observation budget: "
        f"{train_dataset.query_observation_budget} transitions "
        f"({train_dataset.selected_query_rollouts} rollouts)"
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_large_graph_sample,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_large_graph_sample,
    )

    small_checkpoint = torch.load(
        args.small_checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    for required_key in ("model_config", "model_state_dict"):
        if required_key not in small_checkpoint:
            raise KeyError(
                f"small checkpoint is missing required key: {required_key}"
            )
    small_model_config = dict(small_checkpoint["model_config"])
    structural_model = LargeMultiscaleStructuralModel(
        small_model_config,
        small_checkpoint["model_state_dict"],
    ).to(device)
    dynamics_tcn = SharedDynamicsTCN(**DYNAMICS_TCN_CONFIG).to(device)
    dense_gin = SharedDenseGIN(**DENSE_GIN_CONFIG).to(device)

    structural_parameter_ids = {id(p) for p in structural_model.parameters()}
    kernel_parameter_ids = {
        scale: {
            id(parameter)
            for parameter in structural_model.kernels[str(scale)].parameters()
        }
        for scale in DEFAULT_SCALES
    }
    for index, first_scale in enumerate(DEFAULT_SCALES):
        for second_scale in DEFAULT_SCALES[index + 1 :]:
            if kernel_parameter_ids[first_scale] & kernel_parameter_ids[second_scale]:
                raise RuntimeError(
                    f"K{first_scale} and K{second_scale} share parameter objects"
                )
    dynamics_parameter_ids = {
        id(p) for p in [*dynamics_tcn.parameters(), *dense_gin.parameters()]
    }
    if structural_parameter_ids & dynamics_parameter_ids:
        raise RuntimeError("structural and dynamics modules share parameter objects")

    dynamics_optimizer = torch.optim.AdamW(
        [*dynamics_tcn.parameters(), *dense_gin.parameters()],
        lr=DYNAMICS_LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    fusion_optimizer = torch.optim.AdamW(
        structural_model.scale_fusion.parameters(),
        lr=FUSION_LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    configuration = {
        "train_root": str(args.train_root.resolve()),
        "validation_root": str(args.validation_root.resolve()),
        "train_split": "train",
        "validation_split": "validation",
        "small_checkpoint": str(args.small_checkpoint.resolve()),
        "small_model_config": small_model_config,
        "support_observation_budget": args.observation_budget,
        "query_observation_budget": args.query_observation_budget,
        "num_steps_per_rollout": train_dataset.num_steps_per_rollout,
        "selected_support_rollouts": train_dataset.selected_support_rollouts,
        "selected_query_rollouts": train_dataset.selected_query_rollouts,
        "train_rollout_sampling": "epoch_random_condition_balanced",
        "validation_rollout_sampling": "deterministic_condition_balanced",
        "rollout_sampling_seed": SEED,
        "lagged_correlation": (
            "absolute_one_step_pearson_within_rollout_then_pooled"
        ),
        "min_nodes": args.min_nodes,
        "max_nodes": args.max_nodes,
        "train_actual_node_counts": train_dataset.node_counts,
        "validation_actual_node_counts": validation_dataset.node_counts,
        "train_available_actual_node_counts": train_dataset.available_node_counts,
        "validation_available_actual_node_counts": (
            validation_dataset.available_node_counts
        ),
        "train_retained_graph_count": train_dataset.retained_graph_count,
        "validation_retained_graph_count": (
            validation_dataset.retained_graph_count
        ),
        "train_sample_count": len(train_dataset),
        "validation_sample_count": len(validation_dataset),
        "scales": list(DEFAULT_SCALES),
        "structural_kernels_frozen": True,
        "structural_kernels_mode": "eval",
        "window_batch_size": args.window_batch_size,
        "dynamics_tcn_config": DYNAMICS_TCN_CONFIG,
        "dense_gin_config": DENSE_GIN_CONFIG,
        "dynamics_learning_rate": DYNAMICS_LEARNING_RATE,
        "fusion_learning_rate": FUSION_LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "cycles": args.cycles,
        "dynamics_epochs_per_cycle": args.dynamics_epochs_per_cycle,
        "fusion_epochs_per_cycle": args.fusion_epochs_per_cycle,
        "scale_fusion_type": "transformer",
        "scale_fusion_config": SCALE_FUSION_CONFIG,
        "threshold_candidates": list(THRESHOLD_CANDIDATES),
        "threshold_source": "large_validation_macro_f1",
        "training_objective": "dynamics_bce_only",
        "training_adjacency_loaded": False,
        "graph_batch_size": 1,
        "seed": SEED,
        "device": str(device),
    }
    _write_json(output_dir / "config.json", configuration)
    wandb.init(
        project="RESCENE",
        job_type="large_multiscale_transformer_posttrain",
        config=configuration,
    )

    baseline_validation = validate(
        structural_model,
        dynamics_tcn,
        dense_gin,
        validation_loader,
        device,
        args.window_batch_size,
    )
    history: list[dict[str, Any]] = [
        _history_row(0, None, None, baseline_validation)
    ]
    _write_history(output_dir / "history.csv", history)
    wandb.log(
        {
            "phase": "cycle_0_baseline",
            **_validation_wandb_payload(
                0,
                baseline_validation,
            ),
        }
    )
    print(
        "Cycle 000 baseline | "
        f"val dynamics={baseline_validation['dynamics_loss']:.6f} | "
        f"val AP={baseline_validation['macro_average_precision']:.6f} | "
        f"threshold={baseline_validation['selected_threshold']:.2f}"
    )
    best_validation_loss = float("inf")
    sampling_epoch = 0
    for cycle in range(1, args.cycles + 1):
        dynamics_phase_losses = []
        for _ in range(args.dynamics_epochs_per_cycle):
            sampling_epoch += 1
            train_dataset.set_epoch(sampling_epoch)
            dynamics_phase_losses.append(
                train_dynamics_phase(
                    structural_model,
                    dynamics_tcn,
                    dense_gin,
                    train_loader,
                    dynamics_optimizer,
                    device,
                    args.window_batch_size,
                )
            )
        dynamics_phase_loss = float(np.mean(dynamics_phase_losses))
        wandb.log(
            {
                "cycle": cycle,
                "phase": "dynamics",
                "train/dynamics_loss": dynamics_phase_loss,
            }
        )

        fusion_phase_losses = []
        for _ in range(args.fusion_epochs_per_cycle):
            sampling_epoch += 1
            train_dataset.set_epoch(sampling_epoch)
            fusion_phase_losses.append(
                train_fusion_phase(
                    structural_model,
                    dynamics_tcn,
                    dense_gin,
                    train_loader,
                    fusion_optimizer,
                    device,
                    args.window_batch_size,
                )
            )
        fusion_phase_loss = float(np.mean(fusion_phase_losses))
        wandb.log(
            {
                "cycle": cycle,
                "phase": "fusion",
                "train/fusion_phase_loss": fusion_phase_loss,
            }
        )

        validation = validate(
            structural_model,
            dynamics_tcn,
            dense_gin,
            validation_loader,
            device,
            args.window_batch_size,
        )
        wandb.log(_validation_wandb_payload(cycle, validation))

        row = _history_row(
            cycle,
            dynamics_phase_loss,
            fusion_phase_loss,
            validation,
        )
        history.append(row)
        _write_history(output_dir / "history.csv", history)
        checkpoint = _checkpoint(
            cycle,
            structural_model,
            dynamics_tcn,
            dense_gin,
            dynamics_optimizer,
            fusion_optimizer,
            configuration,
            validation,
            validation["selected_threshold"],
        )
        torch.save(checkpoint, output_dir / "last.pt")
        if validation["dynamics_loss"] < best_validation_loss:
            best_validation_loss = validation["dynamics_loss"]
            torch.save(checkpoint, output_dir / "best_dynamics.pt")
            wandb.run.summary["best_cycle"] = cycle
            wandb.run.summary["best_validation_dynamics_loss"] = (
                best_validation_loss
            )
        print(
            f"Cycle {cycle:03d}/{args.cycles:03d} | "
            f"dynamics={dynamics_phase_loss:.6f} | "
            f"fusion={fusion_phase_loss:.6f} | "
            f"val dynamics={validation['dynamics_loss']:.6f} | "
            f"val AP={validation['macro_average_precision']:.6f}"
        )

    wandb.save(str(output_dir / "config.json"))
    wandb.save(str(output_dir / "history.csv"))
    wandb.save(str(output_dir / "best_dynamics.pt"))
    wandb.save(str(output_dir / "last.pt"))
    wandb.finish()


if __name__ == "__main__":
    main()
