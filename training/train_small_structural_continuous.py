"""Train the small structural predictor on the small_continuous dataset."""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    jaccard_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loading.structural_continuous import (  # noqa: E402
    DYNAMICS_FIELDS,
    MAX_NUM_NODES,
    StructuralTrainingDataset,
    TrainingSameNodeCountBatchSampler,
    _scalar_int,
    collate_structural_training_batch,
)
from modeling.small_structural_continuous import (  # noqa: E402
    RESCENEContinuousSmallStructuralModel,
)


EPOCHS = 50
BATCH_SIZE = 4
NUM_WORKERS = 0
LEARNING_RATE = 1.0e-3
WEIGHT_DECAY = 1.0e-4
SEED = 42
THRESHOLD_CANDIDATES = tuple(np.linspace(0.05, 0.95, 19).tolist())
DATASET_VERSION = "small_continuous_v1"
DATA_ROOT = PROJECT_ROOT / "data_generation" / "data" / "small_continuous"

MODEL_CONFIG = {
    "input_dim": 4,
    "d_model": 128,
    "n_heads": 4,
    "tcn_layers": 2,
    "temporal_layers": 2,
    "node_layers": 2,
    "dropout": 0.1,
}

VALIDATION_SCALAR_FIELDS = [
    "loss", "average_precision", "roc_auc", "pr_auc", "selected_threshold",
    "f1", "jaccard", "precision", "recall", "true_density",
    "predicted_density", "sample_count", "roc_auc_defined_sample_count",
]

HISTORY_FIELDS = [
    "epoch", "train_loss",
    *[f"validation_{key}" for key in VALIDATION_SCALAR_FIELDS],
    *[f"validation_ap_{dynamics}" for dynamics in DYNAMICS_FIELDS],
    "learning_rate", "train_seconds", "validation_seconds",
    "best_epoch", "best_validation_average_precision", "best_threshold",
]

METRIC_NAMES = {
    "loss": "loss", "average_precision": "ap_macro",
    "roc_auc": "roc_auc_macro", "pr_auc": "pr_auc_macro",
    "selected_threshold": "threshold", "f1": "f1_macro",
    "jaccard": "jaccard_macro", "precision": "precision_macro",
    "recall": "recall_macro", "true_density": "true_density_macro",
    "predicted_density": "predicted_density_macro",
    "sample_count": "sample_count",
    "roc_auc_defined_sample_count": "roc_auc_defined_sample_count",
}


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


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "sample_count": len(records),
        "roc_auc_defined_sample_count": sum(
            record["roc_auc"] is not None for record in records
        ),
    }
    for key in METRIC_NAMES:
        if key in {"loss", "selected_threshold", "sample_count",
                   "roc_auc_defined_sample_count"}:
            continue
        values = [record[key] for record in records if record[key] is not None]
        result[key] = float(np.mean(values)) if values else None
    return result


def train_one_epoch(
    model: RESCENEContinuousSmallStructuralModel,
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
    model: RESCENEContinuousSmallStructuralModel,
    loader: DataLoader,
    device: torch.device,
    *,
    graph_metadata: dict[str, dict[str, Any]],
    selected_threshold: float | None = None,
    description: str = "Validation",
) -> dict[str, Any]:
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    graph_labels: list[np.ndarray] = []
    graph_scores: list[np.ndarray] = []
    sample_indices: list[int] = []
    ranking_records: list[dict[str, Any]] = []
    roc_auc_values = []
    single_class_graphs = 0
    progress = tqdm(
        loader, desc=description, ncols=120, dynamic_ncols=False,
        ascii=True, leave=True,
    )
    with torch.no_grad():
        for batch in progress:
            x = batch["x"].to(device)
            adjacency = batch["adjacency"].to(device)
            logits = model(x)
            loss = _graph_balanced_bce(logits, adjacency)
            labels = _upper_triangle(adjacency).cpu().numpy()
            scores = torch.sigmoid(_upper_triangle(logits)).cpu().numpy()
            sample_indices.extend(batch["sample_index"].tolist())
            for graph_index in range(int(x.shape[0])):
                graph_labels.append(labels[graph_index])
                graph_scores.append(scores[graph_index])
                average_precision, pr_auc, roc_auc = _ranking_metrics(
                    labels[graph_index], scores[graph_index],
                )
                ranking_records.append({
                    "average_precision": average_precision,
                    "pr_auc": pr_auc, "roc_auc": roc_auc,
                })
                if roc_auc is None:
                    single_class_graphs += 1
                else:
                    roc_auc_values.append(roc_auc)
            batch_size = int(x.shape[0])
            loss_sum += float(loss.item()) * batch_size
            sample_count += batch_size

    print(f"{description} graphs excluded from ROC-AUC only: {single_class_graphs}")
    if not roc_auc_values:
        raise ValueError(f"{description.lower()} contains no graph with defined ROC-AUC")

    # Validation selects a threshold; test receives the best checkpoint's threshold.
    if selected_threshold is None:
        threshold_results = [
            (threshold, *_threshold_metrics(graph_labels, graph_scores, threshold))
            for threshold in THRESHOLD_CANDIDATES
        ]
        selected_threshold, _, _ = max(
            threshold_results, key=lambda item: (item[1], item[2], -item[0]),
        )

    records: list[dict[str, Any]] = []
    for sample_index, labels, scores, ranking in zip(
        sample_indices, graph_labels, graph_scores, ranking_records,
    ):
        relative_path, num_nodes, dynamics = loader.dataset.samples[sample_index]
        predictions = (scores >= selected_threshold).astype(np.float32)
        records.append({
            "sample_index": sample_index, "relative_path": relative_path,
            "dynamics": dynamics, "num_nodes": num_nodes,
            **graph_metadata[relative_path],
            "selected_threshold": float(selected_threshold), **ranking,
            "f1": float(f1_score(labels, predictions, zero_division=0)),
            "jaccard": float(jaccard_score(labels, predictions, zero_division=0)),
            "precision": float(precision_score(labels, predictions, zero_division=0)),
            "recall": float(recall_score(labels, predictions, zero_division=0)),
            "true_density": float(np.mean(labels)),
            "predicted_density": float(np.mean(predictions)),
        })

    result = _aggregate_records(records)
    result["loss"] = loss_sum / sample_count
    result["selected_threshold"] = float(selected_threshold)
    for field, output_key in (
        ("dynamics", "by_dynamics"), ("graph_family", "by_graph_family"),
        ("num_nodes", "by_num_nodes"),
    ):
        result[output_key] = {
            str(value): _aggregate_records([
                record for record in records if record[field] == value
            ])
            for value in sorted({record[field] for record in records})
        }
    result["per_sample"] = records
    return result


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


def _graph_metadata(dataset: StructuralTrainingDataset) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for relative_path, _, _ in dataset.samples:
        if relative_path in metadata:
            continue
        with np.load(dataset.data_root / relative_path, allow_pickle=False) as data:
            metadata[relative_path] = {
                "graph_family": str(np.asarray(data["graph_family"]).item()),
                "source_num_nodes": _scalar_int(data["source_num_nodes"], "source_num_nodes"),
            }
    return metadata


def _node_count_distribution(dataset: StructuralTrainingDataset) -> dict[str, int]:
    graphs = {path: num_nodes for path, num_nodes, _ in dataset.samples}
    return {
        str(num_nodes): sum(value == num_nodes for value in graphs.values())
        for num_nodes in sorted(set(graphs.values()))
    }


def _runtime_configuration(model: torch.nn.Module, device: torch.device) -> dict[str, Any]:
    git_commit = None
    git_modified = None
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, check=False,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, check=False,
        )
        if revision.returncode == 0:
            git_commit = revision.stdout.strip()
        if status.returncode == 0:
            git_modified = bool(status.stdout.strip())
    except FileNotFoundError:
        pass
    return {
        "run_command": [sys.executable, *sys.argv],
        "git_commit": git_commit, "git_tracked_files_modified": git_modified,
        "python_version": sys.version.split()[0], "torch_version": torch.__version__,
        "numpy_version": np.__version__, "sklearn_version": sklearn.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }


def _metric_log_values(
    prefix: str,
    metrics: dict[str, Any],
    groups: tuple[str, ...] = ("by_dynamics",),
) -> dict[str, float | int]:
    values = {
        f"{prefix}/{name}": metrics[key]
        for key, name in METRIC_NAMES.items()
        if key in metrics and metrics[key] is not None
    }
    for group in groups:
        for group_name, group_metrics in metrics[group].items():
            values.update({
                f"{prefix}_{group}/{group_name}/{name}": group_metrics[key]
                for key, name in METRIC_NAMES.items()
                if key in group_metrics and group_metrics[key] is not None
            })
    return values


def _write_sample_records(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train small structural predictor.")
    parser.add_argument("--train-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--validation-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--test-root", type=Path, default=None, help="Defaults to validation root.")
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output directory; defaults to a new timestamped run under runs/.",
    )
    parser.add_argument(
        "--observation-budget",
        type=int,
        default=1000,
        help="Number of dynamics transitions used per graph/dynamics sample.",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--swanlab-project", type=str, default="RESCENE")
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument(
        "--swanlab-mode", choices=("online", "offline", "local", "disabled"),
        default="online",
    )
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    if args.seed < 0:
        raise ValueError("seed must be non-negative")
    _set_seed(args.seed)
    import swanlab
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {args.device!r} was requested, but CUDA is unavailable"
        )
    run_stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    default_output = PROJECT_ROOT / "runs" / f"small_structural_continuous_obs{args.observation_budget}_{run_stamp}"
    output_dir = (args.output_dir or default_output).resolve()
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
        sampling_seed=args.seed,
    )
    validation_dataset = StructuralTrainingDataset(
        "validation",
        args.validation_root,
        observation_budget=args.observation_budget,
        trajectory_pool="query",
        randomize_rollouts=False,
        sampling_seed=args.seed,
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
        raise ValueError("train and validation selected rollout counts must match")
    print(f"Observation budget: {train_dataset.observation_budget}")
    print(f"Num steps per rollout: {train_dataset.num_steps_per_rollout}")
    print(f"Selected rollouts: {train_dataset.selected_rollouts}")

    validation_single_class_samples = _count_single_class_graph_samples(
        validation_dataset
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=TrainingSameNodeCountBatchSampler(
            train_dataset,
            args.batch_size,
            shuffle=True,
        ),
        num_workers=NUM_WORKERS,
        collate_fn=collate_structural_training_batch,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_sampler=TrainingSameNodeCountBatchSampler(
            validation_dataset,
            args.batch_size,
            shuffle=False,
        ),
        num_workers=NUM_WORKERS,
        collate_fn=collate_structural_training_batch,
        pin_memory=device.type == "cuda",
    )
    model = RESCENEContinuousSmallStructuralModel(**MODEL_CONFIG).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    configuration = {
        "model_version": "small_structural_continuous_v1",
        "model_class": "RESCENEContinuousSmallStructuralModel",
        "dataset_version": DATASET_VERSION,
        "dynamics": list(DYNAMICS_FIELDS),
        "input_representation": "delta_4d_zero_padded",
        "normalization": "sample_channel_zscore",
        "normalization_epsilon": 1.0e-6,
        "data_root": str(args.train_root.resolve()),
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
        "train_trajectory_pool": "support",
        "validation_trajectory_pool": "query",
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
        "selected_rollouts": train_dataset.selected_rollouts,
        "selected_support_rollouts": train_dataset.selected_rollouts,
        "selected_validation_query_rollouts": (
            validation_dataset.selected_rollouts
        ),
        "train_rollout_sampling": "epoch_random",
        "validation_rollout_sampling": "deterministic",
        "rollout_sampling_seed": args.seed,
        "output_dir": str(output_dir),
        "model_config": MODEL_CONFIG,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": NUM_WORKERS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "seed": args.seed,
        "loss": "graph_balanced_bce",
        "graph_loss_positive_weight": 0.5,
        "graph_loss_negative_weight": 0.5,
        "threshold_candidates": list(THRESHOLD_CANDIDATES),
        "device": str(device),
    }
    family = "continuous"
    experiment_name = args.experiment_name or (
        f"small-{family}-s{args.seed}-obs{args.observation_budget}-{run_stamp}"
    )
    configuration.update({
        "family": family, "dynamics": list(DYNAMICS_FIELDS), "optimizer": "AdamW",
        "selection_metric": "validation_average_precision",
        "metric_aggregation": "graph_dynamics_sample_macro",
        "candidate_pairs": "undirected_upper_triangle_without_self_loops",
        "threshold_selection": "validation_macro_f1_then_jaccard_then_smaller_threshold",
        "train_actual_node_count_distribution": _node_count_distribution(train_dataset),
        "validation_actual_node_count_distribution": _node_count_distribution(validation_dataset),
        "test_root": str((args.test_root or args.validation_root).resolve()),
        "test_split": "test", "test_trajectory_pool": "query",
        **_runtime_configuration(model, device),
        "swanlab": {
            "project": args.swanlab_project, "group": f"small-{family}",
            "experiment_name": experiment_name, "mode": args.swanlab_mode,
            "logdir": str(output_dir / "swanlog"),
            "version": getattr(swanlab, "__version__", None),
        },
    })
    validation_metadata = _graph_metadata(validation_dataset)
    run = swanlab.init(
        project=args.swanlab_project, group=f"small-{family}",
        experiment_name=experiment_name, tags=[family, "small-structural"],
        config=configuration, logdir=str(output_dir / "swanlog"), mode=args.swanlab_mode,
    )
    configuration["swanlab"]["run_id"] = getattr(run, "id", None)
    _write_json(output_dir / "config.json", configuration)
    print(f"Experiment: {experiment_name} | output directory: {output_dir}")
    history: list[dict[str, float | int]] = []
    best_average_precision = -float("inf")
    best_epoch = 0
    best_threshold = 0.0
    for epoch in range(1, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        started = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        train_seconds = time.perf_counter() - started
        started = time.perf_counter()
        validation = validate(
            model, validation_loader, device, graph_metadata=validation_metadata,
        )
        validation_seconds = time.perf_counter() - started
        validation_summary = {
            key: value for key, value in validation.items() if key != "per_sample"
        }
        checkpoint = {
            "model_version": configuration["model_version"],
            "model_class": configuration["model_class"],
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch,
            "model_config": MODEL_CONFIG, "training_configuration": configuration,
            "validation_selected_threshold": validation["selected_threshold"],
            "validation_average_precision": validation["average_precision"],
            "validation_metrics": validation_summary,
        }
        torch.save(checkpoint, output_dir / "last.pt")
        if validation["average_precision"] > best_average_precision:
            best_average_precision = validation["average_precision"]
            best_epoch = epoch
            best_threshold = validation["selected_threshold"]
            torch.save(checkpoint, output_dir / "best.pt")
            _write_json(output_dir / "best_summary.json", {
                "checkpoint": str(output_dir / "best.pt"), "epoch": best_epoch,
                "selection_metric": "validation_average_precision",
                "validation": validation_summary,
                "swanlab": configuration["swanlab"],
            })

        row: dict[str, float | int] = {
            "epoch": epoch, "train_loss": train_loss,
            **{f"validation_{key}": validation[key] for key in VALIDATION_SCALAR_FIELDS},
            **{
                f"validation_ap_{dynamics}": validation["by_dynamics"][dynamics]["average_precision"]
                for dynamics in DYNAMICS_FIELDS
            },
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_seconds": train_seconds, "validation_seconds": validation_seconds,
            "best_epoch": best_epoch,
            "best_validation_average_precision": best_average_precision,
            "best_threshold": best_threshold,
        }
        history.append(row)
        _write_history(output_dir / "history.csv", history)
        swanlab.log({
            "epoch": epoch, "train/loss_epoch": train_loss,
            "train/lr": optimizer.param_groups[0]["lr"],
            "time/train_seconds": train_seconds,
            "time/validation_seconds": validation_seconds,
            **_metric_log_values("val", validation),
            "best/epoch": best_epoch, "best/val_ap_macro": best_average_precision,
            "best/threshold": best_threshold,
        }, step=epoch)
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | loss={train_loss:.6f} | "
            f"val AP={validation['average_precision']:.6f} | "
            f"val F1={validation['f1']:.6f} | "
            f"threshold={validation['selected_threshold']:.2f} | best epoch={best_epoch}"
        )

    # Evaluate test once, after selection, using the best model and its validation threshold.
    best_checkpoint = torch.load(output_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"], strict=True)
    test_dataset = StructuralTrainingDataset(
        "test", (args.test_root or args.validation_root), observation_budget=args.observation_budget,
        trajectory_pool="query", randomize_rollouts=False, sampling_seed=args.seed,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_sampler=TrainingSameNodeCountBatchSampler(test_dataset, args.batch_size, shuffle=False),
        num_workers=NUM_WORKERS, collate_fn=collate_structural_training_batch,
        pin_memory=device.type == "cuda",
    )
    started = time.perf_counter()
    test = validate(
        model, test_loader, device, graph_metadata=_graph_metadata(test_dataset),
        selected_threshold=float(best_checkpoint["validation_selected_threshold"]),
        description="Test",
    )
    test_seconds = time.perf_counter() - started
    test_summary = {
        "checkpoint": str(output_dir / "best.pt"), "checkpoint_epoch": best_epoch,
        "split": "test", "trajectory_pool": "query",
        "threshold_source": "checkpoint_validation_selected_threshold",
        "observation_budget": test_dataset.observation_budget,
        "selected_rollouts": test_dataset.selected_rollouts,
        "num_steps_per_rollout": test_dataset.num_steps_per_rollout,
        "test_seconds": test_seconds, "swanlab": configuration["swanlab"],
        **{key: value for key, value in test.items() if key != "per_sample"},
    }
    test_output = output_dir / "evaluation_test"
    test_output.mkdir(parents=True, exist_ok=True)
    _write_sample_records(test_output / "per_sample.csv", test["per_sample"])
    _write_json(test_output / "summary.json", test_summary)
    _write_json(test_output / "config.json", {
        "checkpoint": str(output_dir / "best.pt"), "checkpoint_epoch": best_epoch,
        "data_root": str((args.test_root or args.validation_root).resolve()), "split": "test",
        "trajectory_pool": "query", "observation_budget": args.observation_budget,
        "selected_threshold": best_threshold,
        "threshold_source": "checkpoint_validation_selected_threshold",
        "seed": args.seed, "swanlab": configuration["swanlab"],
    })
    swanlab.log({
        **_metric_log_values("test", test, ("by_dynamics", "by_graph_family", "by_num_nodes")),
        "time/test_seconds": test_seconds,
    }, step=args.epochs + 1)
    swanlab.finish()
    print(f"Best epoch={best_epoch} | test AP={test['average_precision']:.6f}")


if __name__ == "__main__":
    main()
