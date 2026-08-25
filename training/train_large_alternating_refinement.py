"""Alternate a shared dynamics predictor with one large graph's logits."""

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

from data_loading.large_graph_structural import (  # noqa: E402
    LargeGraphDynamicsDataset,
)
from modeling.dense_gin_dynamics import (  # noqa: E402
    SharedDenseGIN,
    SharedDynamicsTCN,
    dynamics_prediction_loss,
)
from modeling.large_alternating_refinement import (  # noqa: E402
    FrozenMultiscaleKernelInitializer,
    LargeAlternatingRefinement,
)


SEED = 42
WEIGHT_DECAY = 1.0e-4
DEFAULT_DYNAMICS_LEARNING_RATE = 1.0e-3
DEFAULT_GRAPH_LEARNING_RATE = 1.0e-3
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
    "dynamics_phase_loss",
    "graph_phase_loss",
    "evaluation_dynamics_loss",
    "initial_average_precision",
    "refined_average_precision",
    "initial_roc_auc",
    "refined_roc_auc",
    "initial_pr_auc",
    "refined_pr_auc",
    "initial_f1",
    "refined_f1",
    "initial_jaccard",
    "refined_jaccard",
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


def _structural_metrics(
    soft_adjacency: torch.Tensor,
    adjacency: torch.Tensor,
) -> dict[str, float | None]:
    num_nodes = int(adjacency.shape[0])
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    labels = adjacency[upper[0], upper[1]].detach().cpu().numpy()
    scores = soft_adjacency[upper[0], upper[1]].detach().cpu().numpy()
    precision, recall, _ = precision_recall_curve(labels, scores)
    roc_auc = None
    if np.unique(labels).size == 2:
        roc_auc = float(roc_auc_score(labels, scores))
    threshold_results = []
    for threshold in THRESHOLD_CANDIDATES:
        predictions = (scores >= threshold).astype(np.float32)
        threshold_results.append(
            (
                threshold,
                float(f1_score(labels, predictions, zero_division=0)),
                float(jaccard_score(labels, predictions, zero_division=0)),
            )
        )
    selected_threshold, selected_f1, selected_jaccard = max(
        threshold_results,
        key=lambda item: (item[1], item[2], item[0]),
    )
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": roc_auc,
        "pr_auc": float(auc(recall[::-1], precision[::-1])),
        "f1": selected_f1,
        "jaccard": selected_jaccard,
        "selected_threshold": float(selected_threshold),
        "true_density": float(labels.mean()),
        "predicted_density": float(
            (scores >= selected_threshold).astype(np.float32).mean()
        ),
    }


def _next_training_sample(
    dataset: LargeGraphDynamicsDataset,
    sample_index: int,
    sampling_epoch: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    sampling_epoch += 1
    dataset.set_epoch(sampling_epoch)
    sample = dataset[sample_index]
    return sample["query_x"].to(device), sampling_epoch


def train_dynamics_phase(
    refinement: LargeAlternatingRefinement,
    dynamics_tcn: SharedDynamicsTCN,
    dense_gin: SharedDenseGIN,
    dataset: LargeGraphDynamicsDataset,
    sample_index: int,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    steps: int,
    sampling_epoch: int,
) -> tuple[float, int]:
    refinement.graph_logits.requires_grad_(False)
    refinement.graph_logits.grad = None
    _set_trainable(dynamics_tcn, True)
    _set_trainable(dense_gin, True)
    dynamics_tcn.train()
    dense_gin.train()
    losses = []
    progress = tqdm(
        range(steps),
        desc="Dynamics phase",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    for _ in progress:
        query_x, sampling_epoch = _next_training_sample(
            dataset,
            sample_index,
            sampling_epoch,
            device,
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            soft_adjacency = refinement()
        temporal_hidden = dynamics_tcn(query_x)
        predictions = dense_gin(temporal_hidden, soft_adjacency)
        loss = dynamics_prediction_loss(predictions, query_x)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        progress.set_postfix(loss=f"{loss.item():.4f}")
    return float(np.mean(losses)), sampling_epoch


def train_graph_phase(
    refinement: LargeAlternatingRefinement,
    dynamics_tcn: SharedDynamicsTCN,
    dense_gin: SharedDenseGIN,
    dataset: LargeGraphDynamicsDataset,
    sample_index: int,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    steps: int,
    sampling_epoch: int,
) -> tuple[float, int]:
    refinement.graph_logits.requires_grad_(True)
    _set_trainable(dynamics_tcn, False)
    _set_trainable(dense_gin, False)
    dynamics_tcn.eval()
    dense_gin.eval()
    losses = []
    progress = tqdm(
        range(steps),
        desc="Graph phase",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    for _ in progress:
        query_x, sampling_epoch = _next_training_sample(
            dataset,
            sample_index,
            sampling_epoch,
            device,
        )
        optimizer.zero_grad(set_to_none=True)
        temporal_hidden = dynamics_tcn(query_x)
        predictions = dense_gin(temporal_hidden, refinement())
        loss = dynamics_prediction_loss(predictions, query_x)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        progress.set_postfix(loss=f"{loss.item():.4f}")
    return float(np.mean(losses)), sampling_epoch


def evaluate(
    refinement: LargeAlternatingRefinement,
    dynamics_tcn: SharedDynamicsTCN,
    dense_gin: SharedDenseGIN,
    sample: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    dynamics_tcn.eval()
    dense_gin.eval()
    query_x = sample["query_x"].to(device)
    adjacency = sample["adjacency"].to(device)
    with torch.no_grad():
        initial_adjacency = refinement(initial=True)
        refined_adjacency = refinement()
        temporal_hidden = dynamics_tcn(query_x)
        predictions = dense_gin(temporal_hidden, refined_adjacency)
        dynamics_loss = dynamics_prediction_loss(predictions, query_x)
    return {
        "dynamics_loss": float(dynamics_loss.item()),
        "initial": _structural_metrics(initial_adjacency, adjacency),
        "refined": _structural_metrics(refined_adjacency, adjacency),
    }


def _checkpoint(
    *,
    cycle: int,
    refinement: LargeAlternatingRefinement,
    dynamics_tcn: SharedDynamicsTCN,
    dense_gin: SharedDenseGIN,
    optimizer_dynamics: torch.optim.Optimizer,
    optimizer_graph: torch.optim.Optimizer,
    kernel_checkpoint: Path,
    dynamics_loss: float,
    graph_loss: float,
    evaluation: dict[str, Any],
    configuration: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model_version": "large_alternating_refinement_v1",
        "cycle": cycle,
        "graph_logits": refinement.graph_logits.detach().cpu(),
        "initial_graph_logits": refinement.initial_graph_logits.detach().cpu(),
        "dynamics_model_state_dict": {
            "dynamics_tcn": dynamics_tcn.state_dict(),
            "dense_gin": dense_gin.state_dict(),
        },
        "optimizer_dynamics_state_dict": optimizer_dynamics.state_dict(),
        "optimizer_graph_state_dict": optimizer_graph.state_dict(),
        "kernel_checkpoint": str(kernel_checkpoint.resolve()),
        "dynamics_loss": dynamics_loss,
        "graph_loss": graph_loss,
        "evaluation": evaluation,
        "configuration": configuration,
    }


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _history_row(
    cycle: int,
    dynamics_phase_loss: float,
    graph_phase_loss: float,
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    initial = evaluation["initial"]
    refined = evaluation["refined"]
    return {
        "cycle": cycle,
        "dynamics_phase_loss": dynamics_phase_loss,
        "graph_phase_loss": graph_phase_loss,
        "evaluation_dynamics_loss": evaluation["dynamics_loss"],
        "initial_average_precision": initial["average_precision"],
        "refined_average_precision": refined["average_precision"],
        "initial_roc_auc": initial["roc_auc"],
        "refined_roc_auc": refined["roc_auc"],
        "initial_pr_auc": initial["pr_auc"],
        "refined_pr_auc": refined["pr_auc"],
        "initial_f1": initial["f1"],
        "refined_f1": refined["f1"],
        "initial_jaccard": initial["jaccard"],
        "refined_jaccard": refined["jaccard"],
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Refine one large graph by alternating dynamics and graph steps."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation/data/v2_obs1000",
    )
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument(
        "--kernel-checkpoint",
        type=Path,
        default=(
            PROJECT_ROOT
            / "runs/v4_supervised_structural_obs1000_mean/best.pt"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs/large_alternating_refinement",
    )
    parser.add_argument("--min-nodes", type=int, default=50)
    parser.add_argument("--max-nodes", type=int, default=100)
    parser.add_argument("--observation-budget", type=int, default=100)
    parser.add_argument("--query-observation-budget", type=int, default=100)
    parser.add_argument("--window-batch-size", type=int, default=16)
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--dynamics-steps", type=int, default=50)
    parser.add_argument("--graph-steps", type=int, default=10)
    parser.add_argument(
        "--lr-dynamics",
        type=float,
        default=DEFAULT_DYNAMICS_LEARNING_RATE,
    )
    parser.add_argument(
        "--lr-graph",
        type=float,
        default=DEFAULT_GRAPH_LEARNING_RATE,
    )
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    for field in ("cycles", "dynamics_steps", "graph_steps", "window_batch_size"):
        if getattr(args, field) <= 0:
            raise ValueError(f"{field} must be positive")
    if args.sample_index < 0:
        raise ValueError("sample_index must be non-negative")
    if args.lr_dynamics <= 0 or args.lr_graph <= 0:
        raise ValueError("learning rates must be positive")
    _set_seed(SEED)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    training_dataset = LargeGraphDynamicsDataset(
        args.split,
        args.data_root,
        observation_budget=args.observation_budget,
        query_observation_budget=args.query_observation_budget,
        min_nodes=args.min_nodes,
        max_nodes=args.max_nodes,
        randomize_rollouts=True,
        sampling_seed=SEED,
        include_adjacency=False,
    )
    evaluation_dataset = LargeGraphDynamicsDataset(
        args.split,
        args.data_root,
        observation_budget=args.observation_budget,
        query_observation_budget=args.query_observation_budget,
        min_nodes=args.min_nodes,
        max_nodes=args.max_nodes,
        randomize_rollouts=False,
        sampling_seed=SEED,
        include_adjacency=True,
    )
    if args.sample_index >= len(training_dataset):
        raise IndexError(
            f"sample_index {args.sample_index} is outside dataset size "
            f"{len(training_dataset)}"
        )
    initialization_sample = evaluation_dataset[args.sample_index]

    kernel_checkpoint = torch.load(
        args.kernel_checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    for key in ("model_version", "model_config", "model_state_dict"):
        if key not in kernel_checkpoint:
            raise KeyError(f"kernel checkpoint is missing required key: {key}")
    if kernel_checkpoint["model_version"] != "v4_node_time_mean_obs1000":
        raise ValueError(
            "kernel checkpoint must use model_version "
            "'v4_node_time_mean_obs1000'"
        )
    initializer = FrozenMultiscaleKernelInitializer(
        dict(kernel_checkpoint["model_config"]),
        kernel_checkpoint["model_state_dict"],
    ).to(device)
    initializer.eval()
    support_x = initialization_sample["support_x"].to(device)
    initialization = initializer(support_x, args.window_batch_size)
    refinement = LargeAlternatingRefinement(
        initialization["initial_logits"]
    ).to(device)
    dynamics_tcn = SharedDynamicsTCN(**DYNAMICS_TCN_CONFIG).to(device)
    dense_gin = SharedDenseGIN(**DENSE_GIN_CONFIG).to(device)

    optimizer_dynamics = torch.optim.AdamW(
        [*dynamics_tcn.parameters(), *dense_gin.parameters()],
        lr=args.lr_dynamics,
        weight_decay=WEIGHT_DECAY,
    )
    optimizer_graph = torch.optim.AdamW(
        [refinement.graph_logits],
        lr=args.lr_graph,
        weight_decay=WEIGHT_DECAY,
    )
    configuration = {
        "model_version": "large_alternating_refinement_v1",
        "data_root": str(args.data_root.resolve()),
        "split": args.split,
        "sample_index": args.sample_index,
        "relative_path": initialization_sample["relative_path"],
        "dynamics": initialization_sample["dynamics"],
        "num_nodes": initialization_sample["num_nodes"],
        "source_num_nodes": initialization_sample["source_num_nodes"],
        "graph_family": initialization_sample["graph_family"],
        "kernel_checkpoint": str(args.kernel_checkpoint.resolve()),
        "kernel_model_config": dict(kernel_checkpoint["model_config"]),
        "kernel_scales": [10, 15, 20],
        "kernels_frozen": True,
        "support_observation_budget": args.observation_budget,
        "query_observation_budget": args.query_observation_budget,
        "window_batch_size": args.window_batch_size,
        "cycles": args.cycles,
        "dynamics_steps": args.dynamics_steps,
        "graph_steps": args.graph_steps,
        "lr_dynamics": args.lr_dynamics,
        "lr_graph": args.lr_graph,
        "weight_decay": WEIGHT_DECAY,
        "dynamics_tcn_config": DYNAMICS_TCN_CONFIG,
        "dense_gin_config": DENSE_GIN_CONFIG,
        "training_objective": "dynamics_bce_only",
        "seed": SEED,
        "device": str(device),
    }
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "config.json", configuration)

    baseline = evaluate(
        refinement,
        dynamics_tcn,
        dense_gin,
        initialization_sample,
        device,
    )
    _write_json(output_dir / "initial_metrics.json", baseline["initial"])
    history: list[dict[str, Any]] = []
    sampling_epoch = 0
    best_dynamics_loss = float("inf")
    for cycle in range(1, args.cycles + 1):
        dynamics_loss, sampling_epoch = train_dynamics_phase(
            refinement,
            dynamics_tcn,
            dense_gin,
            training_dataset,
            args.sample_index,
            optimizer_dynamics,
            device,
            args.dynamics_steps,
            sampling_epoch,
        )
        graph_loss, sampling_epoch = train_graph_phase(
            refinement,
            dynamics_tcn,
            dense_gin,
            training_dataset,
            args.sample_index,
            optimizer_graph,
            device,
            args.graph_steps,
            sampling_epoch,
        )
        evaluation = evaluate(
            refinement,
            dynamics_tcn,
            dense_gin,
            initialization_sample,
            device,
        )
        history.append(
            _history_row(cycle, dynamics_loss, graph_loss, evaluation)
        )
        _write_history(output_dir / "history.csv", history)
        _write_json(output_dir / "summary.json", evaluation)
        checkpoint = _checkpoint(
            cycle=cycle,
            refinement=refinement,
            dynamics_tcn=dynamics_tcn,
            dense_gin=dense_gin,
            optimizer_dynamics=optimizer_dynamics,
            optimizer_graph=optimizer_graph,
            kernel_checkpoint=args.kernel_checkpoint,
            dynamics_loss=dynamics_loss,
            graph_loss=graph_loss,
            evaluation=evaluation,
            configuration=configuration,
        )
        torch.save(checkpoint, output_dir / "last.pt")
        if evaluation["dynamics_loss"] < best_dynamics_loss:
            best_dynamics_loss = evaluation["dynamics_loss"]
            torch.save(checkpoint, output_dir / "best_dynamics.pt")
        print(
            f"Cycle {cycle:03d}/{args.cycles:03d} | "
            f"dynamics={dynamics_loss:.6f} | graph={graph_loss:.6f} | "
            f"initial AP={evaluation['initial']['average_precision']:.6f} | "
            f"refined AP={evaluation['refined']['average_precision']:.6f}"
        )


if __name__ == "__main__":
    main()
