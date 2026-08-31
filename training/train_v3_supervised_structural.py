"""Train the supervised RESCENE local structural inference baseline."""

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
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modeling.v3_supervised_structural import (  # noqa: E402
    RESCENESupervisedStructuralModel,
)
from data_loading.structural import (  # noqa: E402
    MAX_NUM_NODES,
    StructuralTrainingDataset,
    TrainingSameNodeCountBatchSampler,
    _scalar_int,
    collate_structural_training_batch,
)


EPOCHS = 50
BATCH_SIZE = 4
NUM_WORKERS = 0
LEARNING_RATE = 1.0e-3
WEIGHT_DECAY = 1.0e-4
SEED = 42
THRESHOLD_CANDIDATES = tuple(np.linspace(0.05, 0.95, 19).tolist())

MODEL_CONFIG = {
    "input_dim": 1,
    "d_model": 128,
    "n_heads": 4,
    "tcn_layers": 2,
    "temporal_layers": 2,
    "node_layers": 2,
    "dropout": 0.1,
}

HISTORY_FIELDS = [
    "epoch",
    "train_loss",
    "validation_loss",
    "validation_average_precision",
    "validation_roc_auc",
    "validation_pr_auc",
    "validation_selected_threshold",
    "validation_f1",
    "validation_jaccard",
]


def _upper_triangle(values: torch.Tensor) -> torch.Tensor:
    num_nodes = values.shape[-1]
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1, device=values.device)
    return values[:, upper[0], upper[1]]


def _graph_balanced_bce(
    logits: torch.Tensor,
    adjacency: torch.Tensor,
) -> torch.Tensor:
    if logits.ndim != 3 or logits.shape != adjacency.shape:
        raise ValueError("logits and adjacency must have matching [B, N, N] shapes")
    upper_logits = _upper_triangle(logits)
    upper_targets = _upper_triangle(adjacency)
    if not torch.all((upper_targets == 0) | (upper_targets == 1)):
        raise ValueError("adjacency targets must be binary")
    pair_losses = F.binary_cross_entropy_with_logits(
        upper_logits,
        upper_targets,
        reduction="none",
    )
    graph_losses = []
    for graph_index in range(int(logits.shape[0])):
        positive_mask = upper_targets[graph_index] == 1
        negative_mask = upper_targets[graph_index] == 0
        has_positive = bool(positive_mask.any())
        has_negative = bool(negative_mask.any())
        if has_positive and has_negative:
            graph_loss = (
                0.5 * pair_losses[graph_index][positive_mask].mean()
                + 0.5 * pair_losses[graph_index][negative_mask].mean()
            )
        elif has_positive:
            graph_loss = pair_losses[graph_index][positive_mask].mean()
        elif has_negative:
            graph_loss = pair_losses[graph_index][negative_mask].mean()
        else:
            raise ValueError("graph has no upper-triangle node pairs")
        graph_losses.append(graph_loss)
    return torch.stack(graph_losses).mean()


def _count_single_class_graph_samples(dataset: StructuralTrainingDataset) -> int:
    single_class_graphs = 0
    for sample_index in range(len(dataset)):
        labels = _upper_triangle(dataset.load_adjacency(sample_index).unsqueeze(0))
        if torch.unique(labels).numel() < 2:
            single_class_graphs += 1
    return single_class_graphs


def _ranking_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float, float | None]:
    precision, recall, _ = precision_recall_curve(labels, scores)
    roc_auc = None
    if np.unique(labels).size == 2:
        roc_auc = float(roc_auc_score(labels, scores))
    return (
        float(average_precision_score(labels, scores)),
        float(auc(recall[::-1], precision[::-1])),
        roc_auc,
    )


def _threshold_metrics(
    graph_labels: list[np.ndarray],
    graph_scores: list[np.ndarray],
    threshold: float,
) -> tuple[float, float]:
    f1_values = []
    jaccard_values = []
    for labels, scores in zip(graph_labels, graph_scores):
        predictions = (scores >= threshold).astype(np.float32)
        f1_values.append(f1_score(labels, predictions, zero_division=0))
        jaccard_values.append(
            jaccard_score(labels, predictions, zero_division=0)
        )
    return float(np.mean(f1_values)), float(np.mean(jaccard_values))


def train_one_epoch(
    model: RESCENESupervisedStructuralModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    loss_sum = 0.0
    sample_count = 0
    progress = tqdm(
        loader,
        desc="Training",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=False,
    )
    for batch in progress:
        x = batch["x"].to(device)
        adjacency = batch["adjacency"].to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = _graph_balanced_bce(logits, adjacency)
        loss.backward()
        optimizer.step()
        batch_size = int(x.shape[0])
        loss_sum += float(loss.item()) * batch_size
        sample_count += batch_size
        progress.set_postfix(loss=f"{loss.item():.4f}")
    return loss_sum / sample_count


def validate(
    model: RESCENESupervisedStructuralModel,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    graph_labels: list[np.ndarray] = []
    graph_scores: list[np.ndarray] = []
    average_precision_values = []
    pr_auc_values = []
    roc_auc_values = []
    single_class_graphs = 0
    progress = tqdm(
        loader,
        desc="Validation",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=False,
    )
    with torch.no_grad():
        for batch in progress:
            x = batch["x"].to(device)
            adjacency = batch["adjacency"].to(device)
            logits = model(x)
            loss = _graph_balanced_bce(logits, adjacency)
            labels = _upper_triangle(adjacency).cpu().numpy()
            scores = torch.sigmoid(_upper_triangle(logits)).cpu().numpy()
            for graph_index in range(int(x.shape[0])):
                graph_labels.append(labels[graph_index])
                graph_scores.append(scores[graph_index])
                average_precision, pr_auc, roc_auc = _ranking_metrics(
                    labels[graph_index],
                    scores[graph_index],
                )
                average_precision_values.append(average_precision)
                pr_auc_values.append(pr_auc)
                if roc_auc is None:
                    single_class_graphs += 1
                else:
                    roc_auc_values.append(roc_auc)
            batch_size = int(x.shape[0])
            loss_sum += float(loss.item()) * batch_size
            sample_count += batch_size

    print(
        "Validation graphs excluded from ROC-AUC only: "
        f"{single_class_graphs}"
    )
    if not roc_auc_values:
        raise ValueError("validation contains no graph with defined ROC-AUC")

    threshold_results = [
        (threshold, *_threshold_metrics(graph_labels, graph_scores, threshold))
        for threshold in THRESHOLD_CANDIDATES
    ]
    selected_threshold, selected_f1, selected_jaccard = max(
        threshold_results,
        key=lambda item: (item[1], item[2], -item[0]),
    )
    return {
        "loss": loss_sum / sample_count,
        "average_precision": float(np.mean(average_precision_values)),
        "roc_auc": float(np.mean(roc_auc_values)),
        "pr_auc": float(np.mean(pr_auc_values)),
        "selected_threshold": float(selected_threshold),
        "f1": selected_f1,
        "jaccard": selected_jaccard,
    }


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def _write_history(path: Path, rows: list[dict[str, float | int]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _manifest_node_filter_statistics(
    data_root: Path,
    split: str,
) -> dict[str, int]:
    resolved_root = data_root.resolve()
    manifest_path = resolved_root / "manifests" / "iid_all_families.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if split not in manifest or not isinstance(manifest[split], list):
        raise KeyError(f"manifest does not contain list split {split!r}")

    retained_graphs = 0
    excluded_graphs = 0
    for relative_path in manifest[split]:
        if not isinstance(relative_path, str):
            raise TypeError("manifest graph paths must be strings")
        with np.load(resolved_root / relative_path, allow_pickle=False) as data:
            num_nodes = _scalar_int(data["num_nodes"], "num_nodes")
        if num_nodes <= 0:
            raise ValueError(f"graph has no nodes: {relative_path}")
        if num_nodes <= MAX_NUM_NODES:
            retained_graphs += 1
        else:
            excluded_graphs += 1

    statistics = {
        "total_manifest_graphs": len(manifest[split]),
        "retained_graphs": retained_graphs,
        "excluded_graphs_over_max_nodes": excluded_graphs,
        "max_num_nodes": MAX_NUM_NODES,
    }
    print(
        f"{split}: total graphs={statistics['total_manifest_graphs']}, "
        f"retained graphs={retained_graphs}, excluded N>{MAX_NUM_NODES} "
        f"graphs={excluded_graphs}, MAX_NUM_NODES={MAX_NUM_NODES}"
    )
    return statistics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train supervised RESCENE v3 baseline.")
    parser.add_argument(
        "--train-root",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data_generation"
            / "data"
            / "v2_expanded_5k_obs1000"
        ),
    )
    parser.add_argument(
        "--validation-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation" / "data" / "v2_obs1000",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "v3_supervised_structural",
    )
    parser.add_argument(
        "--observation-budget",
        type=int,
        default=100,
        help="Number of dynamics transitions used per graph/dynamics sample.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    _set_seed(SEED)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {args.device!r} was requested, but CUDA is unavailable"
        )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_filter_statistics = _manifest_node_filter_statistics(
        args.train_root, "train"
    )
    validation_filter_statistics = _manifest_node_filter_statistics(
        args.validation_root, "validation"
    )
    train_dataset = StructuralTrainingDataset(
        "train",
        args.train_root,
        observation_budget=args.observation_budget,
        trajectory_pool="support",
        randomize_rollouts=True,
        sampling_seed=SEED,
    )
    validation_dataset = StructuralTrainingDataset(
        "validation",
        args.validation_root,
        observation_budget=args.observation_budget,
        trajectory_pool="support",
        randomize_rollouts=False,
        sampling_seed=SEED,
    )
    if (
        train_dataset.num_steps_per_rollout
        != validation_dataset.num_steps_per_rollout
    ):
        raise ValueError("train and validation num_steps_per_rollout must match")
    if (
        train_dataset.selected_rollouts
        != validation_dataset.selected_rollouts
    ):
        raise ValueError("train and validation selected support rollouts must match")
    validation_single_class_samples = _count_single_class_graph_samples(
        validation_dataset
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=TrainingSameNodeCountBatchSampler(
            train_dataset, BATCH_SIZE, shuffle=True
        ),
        num_workers=NUM_WORKERS,
        collate_fn=collate_structural_training_batch,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_sampler=TrainingSameNodeCountBatchSampler(
            validation_dataset, BATCH_SIZE, shuffle=False
        ),
        num_workers=NUM_WORKERS,
        collate_fn=collate_structural_training_batch,
        pin_memory=device.type == "cuda",
    )
    model = RESCENESupervisedStructuralModel(**MODEL_CONFIG).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    configuration = {
        "train_root": str(args.train_root.resolve()),
        "train_manifest": str(
            args.train_root.resolve() / "manifests" / "iid_all_families.json"
        ),
        "validation_root": str(args.validation_root.resolve()),
        "validation_manifest": str(
            args.validation_root.resolve()
            / "manifests"
            / "iid_all_families.json"
        ),
        "train_split": "train",
        "validation_split": "validation",
        "train_node_counts": train_dataset.node_counts,
        "validation_node_counts": validation_dataset.node_counts,
        "train_sample_count": len(train_dataset),
        "validation_sample_count": len(validation_dataset),
        "train_manifest_filter_statistics": train_filter_statistics,
        "validation_manifest_filter_statistics": validation_filter_statistics,
        "validation_single_class_samples_excluded_from_roc_auc": (
            validation_single_class_samples
        ),
        "observation_budget": train_dataset.observation_budget,
        "num_steps_per_rollout": train_dataset.num_steps_per_rollout,
        "selected_support_rollouts": train_dataset.selected_rollouts,
        "train_rollout_sampling": "epoch_random_condition_balanced",
        "validation_rollout_sampling": "deterministic_condition_balanced",
        "rollout_sampling_seed": SEED,
        "output_dir": str(output_dir),
        "model_config": MODEL_CONFIG,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "seed": SEED,
        "loss": "graph_balanced_bce",
        "graph_loss_positive_weight": 0.5,
        "graph_loss_negative_weight": 0.5,
        "threshold_candidates": list(THRESHOLD_CANDIDATES),
        "device": str(device),
    }
    _write_json(output_dir / "config.json", configuration)
    wandb.init(project="RESCENE", job_type="training", config=configuration)
    wandb.run.name = f"train_v3_supervised_{args.train_root.resolve().name}_seed{SEED}"
    wandb.define_metric("epoch")
    wandb.define_metric("train/*", step_metric="epoch")
    wandb.define_metric("validation/*", step_metric="epoch")
    wandb.define_metric("learning_rate", step_metric="epoch")

    history: list[dict[str, float | int]] = []
    best_average_precision = -float("inf")
    best_epoch = 0
    best_threshold = 0.5
    for epoch in range(1, EPOCHS + 1):
        train_dataset.set_epoch(epoch)
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device
        )
        validation = validate(model, validation_loader, device)
        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"validation_{key}": value for key, value in validation.items()},
        }
        history.append(row)
        _write_history(output_dir / "history.csv", history)
        wandb.log(
            {
                "epoch": epoch,
                "train/loss": float(train_loss),
                "validation/loss": float(validation["loss"]),
                "validation/average_precision": float(
                    validation["average_precision"]
                ),
                "validation/roc_auc": float(validation["roc_auc"]),
                "validation/pr_auc": float(validation["pr_auc"]),
                "validation/f1": float(validation["f1"]),
                "validation/jaccard": float(validation["jaccard"]),
                "validation/selected_threshold": float(
                    validation["selected_threshold"]
                ),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "model_config": MODEL_CONFIG,
            "training_configuration": configuration,
            "validation_selected_threshold": validation["selected_threshold"],
            "validation_average_precision": validation["average_precision"],
        }
        torch.save(checkpoint, output_dir / "last.pt")
        if validation["average_precision"] > best_average_precision:
            best_average_precision = validation["average_precision"]
            best_epoch = epoch
            best_threshold = validation["selected_threshold"]
            torch.save(checkpoint, output_dir / "best.pt")
            wandb.run.summary["best_epoch"] = int(best_epoch)
            wandb.run.summary["best_validation_average_precision"] = float(
                best_average_precision
            )
            wandb.run.summary["validation_selected_threshold"] = float(
                best_threshold
            )
        print(
            f"Epoch {epoch:03d}/{EPOCHS:03d} | loss={train_loss:.6f} | "
            f"val AP={validation['average_precision']:.6f} | "
            f"val F1={validation['f1']:.6f} | threshold={validation['selected_threshold']:.2f}"
        )

    wandb.save(str(output_dir / "config.json"))
    wandb.save(str(output_dir / "history.csv"))
    wandb.save(str(output_dir / "best.pt"))
    wandb.save(str(output_dir / "last.pt"))
    wandb.finish()


if __name__ == "__main__":
    main()
