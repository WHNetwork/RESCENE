"""Alternating training for RESCENE v5 multiscale structural refinement."""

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
import torch.nn.functional as F
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.infer_v3_langevin_ebm import evaluate_sample  # noqa: E402
from modeling.v3_supervised_structural import (  # noqa: E402
    RESCENESupervisedStructuralModel,
)
from modeling.v5_multiscale_dynamics import (  # noqa: E402
    DEFAULT_SCALES,
    RESCENEDenseGINDynamicsPredictor,
    RESCENEMultiscaleStructuralRefiner,
)
from training.train_v4_graph_ebm import (  # noqa: E402
    SameNodeCountBatchSampler,
    V4GraphEBMDataset,
    _collate_same_node_count,
)


EPOCHS = 60
BATCH_SIZE = 4
NUM_WORKERS = 0
LEARNING_RATE = 1.0e-3
WEIGHT_DECAY = 1.0e-4
SEED = 42

REFINER_CONFIG = {
    "scales": DEFAULT_SCALES,
    "candidate_per_node": 30,
    "fusion_hidden": 16,
    "local_group_batch_size": 64,
}
DENSEGIN_CONFIG = {
    "input_dim": 1,
    "d_model": 64,
    "tcn_layers": 2,
    "dropout": 0.1,
}

QUALITY_METRICS = (
    "average_precision",
    "roc_auc",
    "pr_auc",
    "f1_at_0_1",
    "jaccard_at_0_1",
    "f1_at_0_5",
    "jaccard_at_0_5",
    "f1_top_true_edges",
    "jaccard_top_true_edges",
)
QUALITY_LABELS = {
    "average_precision": "AP",
    "roc_auc": "ROC_AUC",
    "pr_auc": "PR_AUC",
    "f1_at_0_1": "F1_0.1",
    "jaccard_at_0_1": "Jaccard_0.1",
    "f1_at_0_5": "F1_0.5",
    "jaccard_at_0_5": "Jaccard_0.5",
    "f1_top_true_edges": "F1_topE",
    "jaccard_top_true_edges": "Jaccard_topE",
}

TRAIN_FIELDS = [
    "densegin_loss",
    "densegin_accuracy",
    "refiner_total_loss",
    "refiner_struct_loss",
    "refiner_dyn_loss",
    "initial_dynamics_BCE",
    "refined_dynamics_BCE",
    "initial_mean_probability",
    "refined_mean_probability",
    "mean_abs_delta_logit",
    "refiner_grad_abs_mean_total",
    "correction_grad_abs_mean",
    "dynamics_to_adjacency_grad_abs_mean",
]
VALIDATION_FIELDS = [
    "densegin_BCE",
    "densegin_accuracy",
    "candidate_recall",
    "initial_dynamics_BCE",
    "refined_dynamics_BCE",
    "dynamics_BCE_delta",
    *[
        f"{section}_{QUALITY_LABELS[name]}"
        for section in ("before", "after", "delta")
        for name in QUALITY_METRICS
    ],
]
HISTORY_FIELDS = [
    "epoch",
    *[f"train_{name}" for name in TRAIN_FIELDS],
    *[f"validation_{name}" for name in VALIDATION_FIELDS],
]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _set_trainable(module: torch.nn.Module, trainable: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(trainable)


def _next_state_targets(x: torch.Tensor) -> torch.Tensor:
    return x[:, :, :, 1:, 0]


def _binary_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    predictions = torch.sigmoid(logits) >= 0.5
    return (predictions == targets.to(torch.bool)).float().mean()


def _mean_parameter_gradient(parameters: list[torch.nn.Parameter]) -> float:
    gradients = [
        parameter.grad.detach().abs().mean()
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not gradients:
        raise RuntimeError("expected trainable parameters to receive gradients")
    return float(torch.stack(gradients).mean().item())


def _candidate_edge_mask(candidate_mask: torch.Tensor) -> torch.Tensor:
    num_nodes = candidate_mask.shape[-1]
    upper = torch.triu(
        torch.ones(
            num_nodes,
            num_nodes,
            dtype=torch.bool,
            device=candidate_mask.device,
        ),
        diagonal=1,
    )
    return candidate_mask & upper


def _candidate_recall(
    candidate_mask: torch.Tensor,
    true_adjacency: torch.Tensor,
) -> list[float]:
    upper_mask = _candidate_edge_mask(candidate_mask)
    recalls = []
    for index in range(true_adjacency.shape[0]):
        true_edges = (true_adjacency[index] == 1) & torch.triu(
            torch.ones_like(true_adjacency[index], dtype=torch.bool), diagonal=1
        )
        true_count = int(true_edges.sum().item())
        if true_count > 0:
            recalls.append(
                float((upper_mask[index] & true_edges).sum().item() / true_count)
            )
    return recalls


def train_one_epoch(
    refiner: RESCENEMultiscaleStructuralRefiner,
    densegin: RESCENEDenseGINDynamicsPredictor,
    loader: DataLoader,
    refiner_optimizer: torch.optim.Optimizer,
    densegin_optimizer: torch.optim.Optimizer,
    device: torch.device,
    lambda_dyn: float,
    densegin_updates_per_batch: int,
    refiner_updates_per_batch: int,
) -> dict[str, float]:
    totals = {name: 0.0 for name in TRAIN_FIELDS}
    sample_count = 0
    correction_parameters = list(refiner.correction_parameters())
    progress = tqdm(
        loader,
        desc="V5 alternating training",
        ncols=140,
        dynamic_ncols=False,
        ascii=True,
        leave=False,
    )
    for batch in progress:
        x = batch["x"].to(device)
        true_adjacency = batch["adjacency"].to(device)
        targets = _next_state_targets(x)
        batch_size = int(x.shape[0])

        _set_trainable(refiner.correction_head, False)
        _set_trainable(densegin, True)
        densegin.train()
        refiner.eval()
        densegin_loss_total = 0.0
        densegin_accuracy_total = 0.0
        for _ in range(densegin_updates_per_batch):
            densegin_optimizer.zero_grad(set_to_none=True)
            prediction_true = densegin(x, true_adjacency)
            densegin_loss = F.binary_cross_entropy_with_logits(
                prediction_true, targets
            )
            densegin_loss.backward()
            densegin_optimizer.step()
            densegin_loss_total += float(densegin_loss.detach().item())
            densegin_accuracy_total += float(
                _binary_accuracy(prediction_true.detach(), targets).item()
            )

        _set_trainable(densegin, False)
        _set_trainable(refiner.correction_head, True)
        densegin.eval()
        refiner.train()
        phase_b_totals = {
            name: 0.0
            for name in (
                "refiner_total_loss",
                "refiner_struct_loss",
                "refiner_dyn_loss",
                "initial_dynamics_BCE",
                "refined_dynamics_BCE",
                "initial_mean_probability",
                "refined_mean_probability",
                "mean_abs_delta_logit",
                "refiner_grad_abs_mean_total",
                "correction_grad_abs_mean",
                "dynamics_to_adjacency_grad_abs_mean",
            )
        }
        for _ in range(refiner_updates_per_batch):
            refiner_optimizer.zero_grad(set_to_none=True)
            refined = refiner(x)
            refined_logits = refined["refined_logits"]
            refined_adjacency = refined["refined_adjacency"]
            prediction_refined = densegin(x, refined_adjacency)
            dynamics_loss = F.binary_cross_entropy_with_logits(
                prediction_refined, targets
            )
            candidate_edges = _candidate_edge_mask(refined["candidate_mask"])
            if not bool(candidate_edges.any().item()):
                raise RuntimeError("batch contains no candidate edge for structural BCE")
            structural_loss = F.binary_cross_entropy_with_logits(
                refined_logits[candidate_edges],
                true_adjacency[candidate_edges],
            )
            refiner_loss = structural_loss + lambda_dyn * dynamics_loss
            adjacency_gradient = torch.autograd.grad(
                dynamics_loss,
                refined_logits,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if adjacency_gradient is None:
                raise RuntimeError("dynamics loss has no gradient to refined logits")
            dynamics_to_adjacency_gradient = float(
                adjacency_gradient[candidate_edges].detach().abs().mean().item()
            )
            refiner_loss.backward()
            total_refiner_gradient = _mean_parameter_gradient(correction_parameters)
            correction_gradient = _mean_parameter_gradient(correction_parameters)
            refiner_optimizer.step()
            with torch.no_grad():
                prediction_initial = densegin(x, refined["initial_adjacency"])
                initial_dynamics_loss = F.binary_cross_entropy_with_logits(
                    prediction_initial, targets
                )
                initial_probability = refined["initial_adjacency"][candidate_edges]
                refined_probability = refined_adjacency[candidate_edges]
                mean_abs_delta = refined["delta_logits"][candidate_edges].abs().mean()
            values = {
                "refiner_total_loss": float(refiner_loss.detach().item()),
                "refiner_struct_loss": float(structural_loss.detach().item()),
                "refiner_dyn_loss": float(dynamics_loss.detach().item()),
                "initial_dynamics_BCE": float(initial_dynamics_loss.item()),
                "refined_dynamics_BCE": float(dynamics_loss.detach().item()),
                "initial_mean_probability": float(initial_probability.mean().item()),
                "refined_mean_probability": float(refined_probability.mean().item()),
                "mean_abs_delta_logit": float(mean_abs_delta.item()),
                "refiner_grad_abs_mean_total": total_refiner_gradient,
                "correction_grad_abs_mean": correction_gradient,
                "dynamics_to_adjacency_grad_abs_mean": (
                    dynamics_to_adjacency_gradient
                ),
            }
            for name, value in values.items():
                phase_b_totals[name] += value

        batch_metrics = {
            "densegin_loss": densegin_loss_total / densegin_updates_per_batch,
            "densegin_accuracy": (
                densegin_accuracy_total / densegin_updates_per_batch
            ),
            **{
                name: value / refiner_updates_per_batch
                for name, value in phase_b_totals.items()
            },
        }
        for name, value in batch_metrics.items():
            totals[name] += value * batch_size
        sample_count += batch_size
        progress.set_postfix(
            dense=f"{batch_metrics['densegin_loss']:.4f}",
            refiner=f"{batch_metrics['refiner_total_loss']:.4f}",
            dyn_grad=f"{batch_metrics['dynamics_to_adjacency_grad_abs_mean']:.2e}",
        )
    if sample_count == 0:
        raise RuntimeError("training loader produced no samples")
    return {name: value / sample_count for name, value in totals.items()}


def _quality_summary(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        raise RuntimeError("validation has no quality-evaluable graph")
    return {
        name: float(np.mean([row[name] for row in rows]))
        for name in QUALITY_METRICS
    }


def validate(
    refiner: RESCENEMultiscaleStructuralRefiner,
    densegin: RESCENEDenseGINDynamicsPredictor,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    refiner.eval()
    densegin.eval()
    before_rows: list[dict[str, float]] = []
    after_rows: list[dict[str, float]] = []
    candidate_recalls: list[float] = []
    totals = {
        "densegin_BCE": 0.0,
        "densegin_accuracy": 0.0,
        "initial_dynamics_BCE": 0.0,
        "refined_dynamics_BCE": 0.0,
    }
    sample_count = 0
    progress = tqdm(
        loader,
        desc="V5 validation",
        ncols=130,
        dynamic_ncols=False,
        ascii=True,
        leave=False,
    )
    with torch.no_grad():
        for batch in progress:
            x = batch["x"].to(device)
            true_adjacency = batch["adjacency"].to(device)
            targets = _next_state_targets(x)
            densegin_logits = densegin(x, true_adjacency)
            densegin_loss = F.binary_cross_entropy_with_logits(
                densegin_logits, targets
            )
            refined = refiner(x)
            initial_prediction = densegin(x, refined["initial_adjacency"])
            refined_prediction = densegin(x, refined["refined_adjacency"])
            initial_dynamics_loss = F.binary_cross_entropy_with_logits(
                initial_prediction, targets
            )
            refined_dynamics_loss = F.binary_cross_entropy_with_logits(
                refined_prediction, targets
            )
            candidate_recalls.extend(
                _candidate_recall(refined["candidate_mask"], true_adjacency)
            )
            true_cpu = true_adjacency.cpu()
            initial_cpu = refined["initial_adjacency"].cpu()
            refined_cpu = refined["refined_adjacency"].cpu()
            for index in range(int(x.shape[0])):
                num_nodes = int(true_cpu.shape[-1])
                upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
                labels = true_cpu[index, upper[0], upper[1]]
                positive_count = int(labels.sum().item())
                if positive_count == 0 or positive_count == labels.numel():
                    continue
                before_metrics, _ = evaluate_sample(
                    initial_cpu[index], true_cpu[index]
                )
                after_metrics, _ = evaluate_sample(
                    refined_cpu[index], true_cpu[index]
                )
                before_rows.append(before_metrics)
                after_rows.append(after_metrics)
            batch_size = int(x.shape[0])
            totals["densegin_BCE"] += float(densegin_loss.item()) * batch_size
            totals["densegin_accuracy"] += float(
                _binary_accuracy(densegin_logits, targets).item()
            ) * batch_size
            totals["initial_dynamics_BCE"] += float(
                initial_dynamics_loss.item()
            ) * batch_size
            totals["refined_dynamics_BCE"] += float(
                refined_dynamics_loss.item()
            ) * batch_size
            sample_count += batch_size
    if sample_count == 0 or not candidate_recalls:
        raise RuntimeError("validation lacks samples or candidate-recall targets")
    before = _quality_summary(before_rows)
    after = _quality_summary(after_rows)
    result = {
        name: value / sample_count for name, value in totals.items()
    }
    result["candidate_recall"] = float(np.mean(candidate_recalls))
    result["dynamics_BCE_delta"] = (
        result["refined_dynamics_BCE"] - result["initial_dynamics_BCE"]
    )
    for name in QUALITY_METRICS:
        label = QUALITY_LABELS[name]
        result[f"before_{label}"] = before[name]
        result[f"after_{label}"] = after[name]
        result[f"delta_{label}"] = after[name] - before[name]
    return result


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def _write_history(
    path: Path,
    rows: list[dict[str, float | int]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train RESCENE v5 multiscale dynamics-guided refinement."
    )
    parser.add_argument(
        "--train-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation" / "data" / "v2_expanded_5k",
    )
    parser.add_argument(
        "--validation-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation" / "data" / "v2",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "v5_multiscale_dynamics",
    )
    parser.add_argument(
        "--supervised-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "runs" / "v3_supervised_structural" / "best.pt",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lambda-dyn", type=float, default=1.0)
    parser.add_argument("--densegin-updates-per-batch", type=int, default=1)
    parser.add_argument("--refiner-updates-per-batch", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.lambda_dyn < 0:
        raise ValueError("epochs/batch-size must be positive and lambda-dyn nonnegative")
    if args.densegin_updates_per_batch <= 0 or args.refiner_updates_per_batch <= 0:
        raise ValueError("alternating update counts must be positive integers")
    _set_seed(SEED)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {args.device!r} requested but unavailable")
    supervised_path = args.supervised_checkpoint.resolve()
    if not supervised_path.is_file():
        raise FileNotFoundError(f"v3 checkpoint not found: {supervised_path}")
    supervised_checkpoint = torch.load(
        supervised_path, map_location=device, weights_only=False
    )
    structural_model = RESCENESupervisedStructuralModel(
        **supervised_checkpoint["model_config"]
    ).to(device)
    structural_model.load_state_dict(
        supervised_checkpoint["model_state_dict"], strict=True
    )
    structural_model.eval()
    _set_trainable(structural_model, False)
    refiner = RESCENEMultiscaleStructuralRefiner(
        structural_model=structural_model, **REFINER_CONFIG
    ).to(device)
    densegin = RESCENEDenseGINDynamicsPredictor(**DENSEGIN_CONFIG).to(device)
    correction_parameters = list(refiner.correction_parameters())
    densegin_parameters = list(densegin.parameters())
    pretrained_parameters = list(refiner.structural_model.parameters())
    if set(map(id, correction_parameters)) & set(map(id, densegin_parameters)):
        raise RuntimeError("refiner and DenseGIN optimizer parameters overlap")
    optimizer_parameter_ids = set(map(id, correction_parameters + densegin_parameters))
    if optimizer_parameter_ids & set(map(id, pretrained_parameters)):
        raise RuntimeError("frozen v3 structural parameters belong to an optimizer")
    refiner_optimizer = torch.optim.AdamW(
        correction_parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    densegin_optimizer = torch.optim.AdamW(
        densegin_parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    train_dataset = V4GraphEBMDataset("train", args.train_root)
    validation_dataset = V4GraphEBMDataset("validation", args.validation_root)
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=SameNodeCountBatchSampler(
            train_dataset, args.batch_size, shuffle=True
        ),
        num_workers=NUM_WORKERS,
        collate_fn=_collate_same_node_count,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_sampler=SameNodeCountBatchSampler(
            validation_dataset, args.batch_size, shuffle=False
        ),
        num_workers=NUM_WORKERS,
        collate_fn=_collate_same_node_count,
        pin_memory=device.type == "cuda",
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    configuration = {
        "method": "lagged_correlation_multiscale_residual_densegin_alternating",
        "train_root": str(args.train_root.resolve()),
        "validation_root": str(args.validation_root.resolve()),
        "output_dir": str(output_dir),
        "supervised_checkpoint": str(supervised_path),
        "supervised_checkpoint_epoch": int(supervised_checkpoint["epoch"]),
        "pretrained_model_config": supervised_checkpoint["model_config"],
        "refiner_config": {**REFINER_CONFIG, "scales": list(DEFAULT_SCALES)},
        "densegin_config": DENSEGIN_CONFIG,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lambda_dyn": args.lambda_dyn,
        "densegin_updates_per_batch": args.densegin_updates_per_batch,
        "refiner_updates_per_batch": args.refiner_updates_per_batch,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "seed": SEED,
        "train_sample_count": len(train_dataset),
        "validation_sample_count": len(validation_dataset),
        "train_node_counts": train_dataset.node_counts,
        "validation_node_counts": validation_dataset.node_counts,
        "device": str(device),
    }
    _write_json(output_dir / "config.json", configuration)
    wandb.init(project="RESCENE", job_type="training", config=configuration)
    wandb.run.name = f"train_v5_multiscale_seed{SEED}"
    wandb.define_metric("epoch")
    wandb.define_metric("train/*", step_metric="epoch")
    wandb.define_metric("val/*", step_metric="epoch")
    history: list[dict[str, float | int]] = []
    best_key = (-float("inf"),) * 4
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            refiner,
            densegin,
            train_loader,
            refiner_optimizer,
            densegin_optimizer,
            device,
            args.lambda_dyn,
            args.densegin_updates_per_batch,
            args.refiner_updates_per_batch,
        )
        validation_metrics = validate(refiner, densegin, validation_loader, device)
        row: dict[str, float | int] = {
            "epoch": epoch,
            **{f"train_{name}": value for name, value in train_metrics.items()},
            **{
                f"validation_{name}": value
                for name, value in validation_metrics.items()
            },
        }
        history.append(row)
        _write_history(output_dir / "history.csv", history)
        wandb.log(
            {
                "epoch": epoch,
                **{f"train/{name}": value for name, value in train_metrics.items()},
                **{f"val/{name}": value for name, value in validation_metrics.items()},
            }
        )
        checkpoint = {
            "epoch": epoch,
            "refiner_state_dict": refiner.state_dict(),
            "densegin_state_dict": densegin.state_dict(),
            "refiner_optimizer_state_dict": refiner_optimizer.state_dict(),
            "densegin_optimizer_state_dict": densegin_optimizer.state_dict(),
            "pretrained_model_config": supervised_checkpoint["model_config"],
            "supervised_checkpoint": str(supervised_path),
            "refiner_config": configuration["refiner_config"],
            "densegin_config": DENSEGIN_CONFIG,
            "training_configuration": configuration,
            "validation_metrics": validation_metrics,
        }
        torch.save(checkpoint, output_dir / "last.pt")
        selection_key = (
            validation_metrics["after_AP"],
            validation_metrics["after_PR_AUC"],
            validation_metrics["after_F1_topE"],
            -validation_metrics["refined_dynamics_BCE"],
        )
        if selection_key > best_key:
            best_key = selection_key
            torch.save(checkpoint, output_dir / "best.pt")
            wandb.run.summary["best_epoch"] = epoch
            wandb.run.summary["best_validation_after_AP"] = selection_key[0]
            wandb.run.summary["best_validation_after_PR_AUC"] = selection_key[1]
            wandb.run.summary["best_validation_after_F1_topE"] = selection_key[2]
            wandb.run.summary["best_validation_refined_dynamics_BCE"] = (
                -selection_key[3]
            )
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"dense={train_metrics['densegin_loss']:.6f} | "
            f"refiner={train_metrics['refiner_total_loss']:.6f} | "
            f"val AP={validation_metrics['after_AP']:.6f}"
        )
    for filename in ("config.json", "history.csv", "best.pt", "last.pt"):
        wandb.save(str(output_dir / filename))
    wandb.finish()


if __name__ == "__main__":
    main()
