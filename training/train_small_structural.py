"""Train the Stage 1 binary small structural predictor with randomized (R, T) sampling."""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.binary_dynamics import BINARY_DYNAMICS  # noqa: E402
from data_loading.binary import (  # noqa: E402
    BinarySameNodeCountBatchSampler,
    BinaryStructuralDataset,
    EVAL_ROLLOUTS,
    EVAL_STEPS,
    TRAIN_R_MAX,
    TRAIN_R_MIN,
    TRAIN_T_MAX,
    TRAIN_T_MIN,
    collate_binary_structural_batch,
)
from evaluation.evaluate_small_structural import (  # noqa: E402
    SCALAR_METRIC_KEYS,
    THRESHOLD_CANDIDATES,
    evaluate_binary_structural_model,
    upper_triangle,
    write_csv,
    write_json,
)
from modeling.small_structural import (  # noqa: E402
    RESCENESmallStructuralModel,
)


MODEL_VERSION = "stage1_binary_structural_v1"
DATASET_VERSION = "small_binary_v1"
DATA_ROOT = PROJECT_ROOT / "data_generation" / "data" / "small_binary"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "stage1_binary"

EPOCHS = 50
BATCH_SIZE = 4
NUM_WORKERS = 0
LEARNING_RATE = 1.0e-3
WEIGHT_DECAY = 1.0e-4
SEED = 42

MODEL_CONFIG: dict[str, Any] = {
    "input_dim": 1,
    "d_model": 128,
    "n_heads": 4,
    "tcn_layers": 2,
    "temporal_layers": 2,
    "node_layers": 2,
    "dropout": 0.1,
}

VALIDATION_SCALAR_FIELDS: tuple[str, ...] = (
    "loss",
    "average_precision",
    "roc_auc",
    "pr_auc",
    "selected_threshold",
    "f1",
    "jaccard",
    "precision",
    "recall",
    "true_density",
    "predicted_density",
    "sample_count",
    "roc_auc_defined_sample_count",
)

HISTORY_FIELDS: list[str] = [
    "epoch",
    "train_loss",
    *[f"validation_{key}" for key in VALIDATION_SCALAR_FIELDS],
    *[f"validation_ap_{dynamics}" for dynamics in BINARY_DYNAMICS],
    "learning_rate",
    "train_seconds",
    "validation_seconds",
    "best_epoch",
    "best_validation_average_precision",
    "best_threshold",
]

METRIC_LOG_NAMES: dict[str, str] = {
    "loss": "loss",
    "average_precision": "ap_macro",
    "roc_auc": "roc_auc_macro",
    "pr_auc": "pr_auc_macro",
    "selected_threshold": "threshold",
    "f1": "f1_macro",
    "jaccard": "jaccard_macro",
    "precision": "precision_macro",
    "recall": "recall_macro",
    "true_density": "true_density_macro",
    "predicted_density": "predicted_density_macro",
    "sample_count": "sample_count",
    "roc_auc_defined_sample_count": "roc_auc_defined_sample_count",
}


def graph_balanced_bce(
    logits: torch.Tensor,
    adjacency: torch.Tensor,
) -> torch.Tensor:
    """Graph-level class-balanced BCEWithLogits over strict upper-triangle pairs."""
    if logits.ndim != 3 or logits.shape != adjacency.shape:
        raise ValueError("logits and adjacency must have matching [B, N, N] shapes")
    upper_logits = upper_triangle(logits)
    upper_targets = upper_triangle(adjacency)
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


def train_one_epoch(
    model: RESCENESmallStructuralModel,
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
        leave=True,
    )
    for batch in progress:
        x = batch["x"].to(device, non_blocking=device.type == "cuda")
        adjacency = batch["adjacency"].to(device, non_blocking=device.type == "cuda")
        optimizer.zero_grad()
        logits = model(x)
        loss = graph_balanced_bce(logits, adjacency)
        loss.backward()
        optimizer.step()
        batch_size = int(x.shape[0])
        loss_sum += float(loss.item()) * batch_size
        sample_count += batch_size
        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            R=int(x.shape[1]),
            T=int(x.shape[3]) - 1,
        )
    return loss_sum / sample_count


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _runtime_info(model: torch.nn.Module, device: torch.device) -> dict[str, Any]:
    return {
        "run_command": [sys.executable, *sys.argv],
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        ),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }


def _metric_log_values(
    prefix: str,
    results: dict[str, Any],
    groups: tuple[str, ...] = ("by_dynamics",),
) -> dict[str, float | int]:
    overall = results["overall"]
    values = {
        f"{prefix}/{name}": overall[key]
        for key, name in METRIC_LOG_NAMES.items()
        if key in overall and overall[key] is not None
    }
    for group in groups:
        for group_name, group_metrics in results[group].items():
            for key in SCALAR_METRIC_KEYS:
                if group_metrics.get(key) is not None:
                    values[f"{prefix}_{group}/{group_name}/{METRIC_LOG_NAMES[key]}"] = (
                        group_metrics[key]
                    )
    return values


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Stage 1 binary small structural predictor."
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--train-r-min", type=int, default=TRAIN_R_MIN)
    parser.add_argument("--train-r-max", type=int, default=TRAIN_R_MAX)
    parser.add_argument("--train-t-min", type=int, default=TRAIN_T_MIN)
    parser.add_argument("--train-t-max", type=int, default=TRAIN_T_MAX)
    parser.add_argument("--eval-rollouts", type=int, default=EVAL_ROLLOUTS)
    parser.add_argument("--eval-steps", type=int, default=EVAL_STEPS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument(
        "--swanlab-mode",
        choices=("disabled", "online", "offline", "local"),
        default="disabled",
    )
    parser.add_argument("--swanlab-project", type=str, default="RESCENE")
    parser.add_argument("--experiment-name", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if args.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if args.weight_decay < 0:
        raise ValueError("weight_decay must be non-negative")
    if args.seed < 0:
        raise ValueError("seed must be non-negative")
    if args.num_workers < 0:
        raise ValueError("num_workers must be non-negative")

    _set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {args.device!r} was requested, but CUDA is unavailable"
        )

    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = BinaryStructuralDataset(
        split="train",
        data_root=data_root,
        default_rollouts=args.eval_rollouts,
        default_steps=args.eval_steps,
        sampling_seed=args.seed,
    )
    validation_dataset = BinaryStructuralDataset(
        split="validation",
        data_root=data_root,
        default_rollouts=args.eval_rollouts,
        default_steps=args.eval_steps,
        sampling_seed=args.seed,
    )

    # Keep sampler RNG streams independent from model training RNG.
    train_sampler = BinarySameNodeCountBatchSampler(
        train_dataset,
        args.batch_size,
        shuffle=True,
        r_min=args.train_r_min,
        r_max=args.train_r_max,
        t_min=args.train_t_min,
        t_max=args.train_t_max,
        sampling_seed=args.seed + 10_000,
        fixed_sample_seeds=False,
    )
    validation_sampler = BinarySameNodeCountBatchSampler(
        validation_dataset,
        args.batch_size,
        shuffle=False,
        r_min=args.eval_rollouts,
        r_max=args.eval_rollouts,
        t_min=args.eval_steps,
        t_max=args.eval_steps,
        sampling_seed=args.seed,
        fixed_sample_seeds=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_binary_structural_batch,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_sampler=validation_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_binary_structural_batch,
        pin_memory=device.type == "cuda",
    )

    model = RESCENESmallStructuralModel(**MODEL_CONFIG).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    experiment_name = args.experiment_name or output_dir.name
    configuration: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "model_class": "RESCENESmallStructuralModel",
        "dataset_version": DATASET_VERSION,
        "data_root": str(data_root),
        "output_dir": str(output_dir),
        "dynamics": list(BINARY_DYNAMICS),
        "num_dynamics": len(BINARY_DYNAMICS),
        "train_graph_count": len(train_dataset.graph_records),
        "validation_graph_count": len(validation_dataset.graph_records),
        "train_sample_count": len(train_dataset),
        "validation_sample_count": len(validation_dataset),
        "train_node_counts": train_dataset.node_counts,
        "validation_node_counts": validation_dataset.node_counts,
        "train_actual_node_count_distribution": train_dataset.node_count_distribution,
        "validation_actual_node_count_distribution": validation_dataset.node_count_distribution,
        "train_sampling": {
            "r_min": args.train_r_min,
            "r_max": args.train_r_max,
            "t_min": args.train_t_min,
            "t_max": args.train_t_max,
            "independent_r_t": True,
            "sampler_seed": args.seed + 10_000,
        },
        "eval_sampling": {
            "rollouts": args.eval_rollouts,
            "steps": args.eval_steps,
            "sampling_seed": args.seed,
            "fixed_per_sample": True,
        },
        "model_config": dict(MODEL_CONFIG),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "optimizer": "AdamW",
        "seed": args.seed,
        "loss": "graph_balanced_bce",
        "graph_loss_positive_weight": 0.5,
        "graph_loss_negative_weight": 0.5,
        "selection_metric": "validation_average_precision",
        "threshold_selection": "validation_macro_f1_then_jaccard_then_smaller_threshold",
        "threshold_candidates": list(THRESHOLD_CANDIDATES),
        "device": str(device),
        "swanlab": {
            "mode": args.swanlab_mode,
            "project": args.swanlab_project,
            "experiment_name": experiment_name,
        },
        **_runtime_info(model, device),
    }

    swanlab_module = None
    if args.swanlab_mode != "disabled":
        import swanlab as swanlab_module

        run = swanlab_module.init(
            project=args.swanlab_project,
            group="stage1-binary",
            experiment_name=experiment_name,
            tags=["binary", "stage1", "small-structural"],
            config=configuration,
            logdir=str(output_dir / "swanlog"),
            mode=args.swanlab_mode,
        )
        configuration["swanlab"]["version"] = getattr(swanlab_module, "__version__", None)
        configuration["swanlab"]["run_id"] = getattr(run, "id", None)

    write_json(output_dir / "config.json", configuration)
    print(
        f"Stage 1 binary training | output={output_dir} | "
        f"train={len(train_dataset)} samples ({len(train_dataset.graph_records)} graphs) | "
        f"val={len(validation_dataset)} samples | "
        f"R in [{args.train_r_min}, {args.train_r_max}], T in [{args.train_t_min}, {args.train_t_max}]"
    )

    history: list[dict[str, Any]] = []
    best_average_precision = -float("inf")
    best_epoch = 0
    best_threshold = 0.0

    try:
        for epoch in range(1, args.epochs + 1):
            train_sampler.set_epoch(epoch)
            started = time.perf_counter()
            train_loss = train_one_epoch(model, train_loader, optimizer, device)
            train_seconds = time.perf_counter() - started

            started = time.perf_counter()
            validation = evaluate_binary_structural_model(
                model,
                validation_loader,
                device,
                selected_threshold=None,
                threshold_candidates=THRESHOLD_CANDIDATES,
                loss_fn=graph_balanced_bce,
                description="Validation",
            )
            validation_seconds = time.perf_counter() - started

            val_overall = validation["overall"]
            validation_summary = {
                "overall": val_overall,
                "by_dynamics": validation["by_dynamics"],
                "by_graph_family": validation["by_graph_family"],
                "by_num_nodes": validation["by_num_nodes"],
                "selected_threshold": validation["selected_threshold"],
                "loss": validation["loss"],
            }
            checkpoint = {
                "model_version": MODEL_VERSION,
                "model_class": "RESCENESmallStructuralModel",
                "model_config": dict(MODEL_CONFIG),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "training_configuration": configuration,
                "validation_average_precision": float(val_overall["average_precision"]),
                "validation_selected_threshold": float(validation["selected_threshold"]),
                "validation_metrics": validation_summary,
            }
            torch.save(checkpoint, output_dir / "last.pt")

            if float(val_overall["average_precision"]) > best_average_precision:
                best_average_precision = float(val_overall["average_precision"])
                best_epoch = epoch
                best_threshold = float(validation["selected_threshold"])
                torch.save(checkpoint, output_dir / "best.pt")
                write_json(
                    output_dir / "best_summary.json",
                    {
                        "checkpoint": str(output_dir / "best.pt"),
                        "model_version": MODEL_VERSION,
                        "epoch": best_epoch,
                        "selection_metric": "validation_average_precision",
                        "validation": validation_summary,
                    },
                )

            row: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": train_loss,
                **{
                    f"validation_{key}": val_overall.get(key)
                    for key in VALIDATION_SCALAR_FIELDS
                },
                **{
                    f"validation_ap_{dyn}": validation["by_dynamics"][dyn]["average_precision"]
                    for dyn in BINARY_DYNAMICS
                },
                "learning_rate": optimizer.param_groups[0]["lr"],
                "train_seconds": train_seconds,
                "validation_seconds": validation_seconds,
                "best_epoch": best_epoch,
                "best_validation_average_precision": best_average_precision,
                "best_threshold": best_threshold,
            }
            history.append(row)
            _write_history(output_dir / "history.csv", history)

            if swanlab_module is not None:
                swanlab_module.log(
                    {
                        "epoch": epoch,
                        "train/loss_epoch": train_loss,
                        "train/lr": optimizer.param_groups[0]["lr"],
                        "time/train_seconds": train_seconds,
                        "time/validation_seconds": validation_seconds,
                        **_metric_log_values("val", validation),
                        "best/epoch": best_epoch,
                        "best/val_ap_macro": best_average_precision,
                        "best/threshold": best_threshold,
                    },
                    step=epoch,
                )

            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | loss={train_loss:.6f} | "
                f"val AP={val_overall['average_precision']:.6f} | "
                f"val F1={val_overall['f1']:.6f} | "
                f"threshold={validation['selected_threshold']:.2f} | "
                f"best epoch={best_epoch} | "
                f"time={train_seconds:.1f}s+{validation_seconds:.1f}s"
            )

        if not args.skip_test:
            best_checkpoint = torch.load(
                output_dir / "best.pt",
                map_location="cpu",
                weights_only=False,
            )
            model.load_state_dict(best_checkpoint["model_state_dict"], strict=True)
            best_val_threshold = float(best_checkpoint["validation_selected_threshold"])

            test_dataset = BinaryStructuralDataset(
                split="test",
                data_root=data_root,
                default_rollouts=args.eval_rollouts,
                default_steps=args.eval_steps,
                sampling_seed=args.seed,
            )
            test_sampler = BinarySameNodeCountBatchSampler(
                test_dataset,
                args.batch_size,
                shuffle=False,
                r_min=args.eval_rollouts,
                r_max=args.eval_rollouts,
                t_min=args.eval_steps,
                t_max=args.eval_steps,
                sampling_seed=args.seed,
                fixed_sample_seeds=True,
            )
            test_loader = DataLoader(
                test_dataset,
                batch_sampler=test_sampler,
                num_workers=args.num_workers,
                collate_fn=collate_binary_structural_batch,
                pin_memory=device.type == "cuda",
            )
            started = time.perf_counter()
            test = evaluate_binary_structural_model(
                model,
                test_loader,
                device,
                selected_threshold=best_val_threshold,
                loss_fn=graph_balanced_bce,
                description="Test",
            )
            test_seconds = time.perf_counter() - started

            eval_dir = output_dir / "evaluation"
            eval_dir.mkdir(parents=True, exist_ok=True)
            test_summary = {
                "checkpoint": str(output_dir / "best.pt"),
                "model_version": MODEL_VERSION,
                "checkpoint_epoch": best_epoch,
                "data_root": str(data_root),
                "split": "test",
                "eval_rollouts": args.eval_rollouts,
                "eval_steps": args.eval_steps,
                "selected_threshold": best_val_threshold,
                "threshold_source": "checkpoint_validation_selected_threshold",
                "evaluation_seconds": test_seconds,
                "overall": test["overall"],
                "by_dynamics": test["by_dynamics"],
                "by_graph_family": test["by_graph_family"],
                "by_num_nodes": test["by_num_nodes"],
            }
            write_csv(eval_dir / "per_sample.csv", test["per_sample"])
            write_json(eval_dir / "summary.json", test_summary)
            write_json(
                eval_dir / "config.json",
                {
                    "checkpoint": str(output_dir / "best.pt"),
                    "model_version": MODEL_VERSION,
                    "checkpoint_epoch": best_epoch,
                    "data_root": str(data_root),
                    "split": "test",
                    "batch_size": args.batch_size,
                    "num_workers": args.num_workers,
                    "eval_rollouts": args.eval_rollouts,
                    "eval_steps": args.eval_steps,
                    "seed": args.seed,
                    "validation_selected_threshold": best_val_threshold,
                    "sample_count": len(test["per_sample"]),
                },
            )
            if swanlab_module is not None:
                swanlab_module.log(
                    {
                        **_metric_log_values(
                            "test",
                            test,
                            ("by_dynamics", "by_graph_family", "by_num_nodes"),
                        ),
                        "time/test_seconds": test_seconds,
                    },
                    step=args.epochs + 1,
                )
            print(
                f"Best epoch={best_epoch} | "
                f"test AP={test['overall']['average_precision']:.6f} | "
                f"test F1={test['overall']['f1']:.6f} | "
                f"threshold={best_val_threshold:.2f}"
            )
    finally:
        if swanlab_module is not None:
            swanlab_module.finish()


if __name__ == "__main__":
    main()
