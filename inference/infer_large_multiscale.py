"""Blind inference for large multiscale dynamics-only structural post-training."""

from __future__ import annotations

import argparse
import csv
import json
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
from data_loading.structural import set_seed  # noqa: E402
from modeling.dense_gin_dynamics import (  # noqa: E402
    SharedDenseGIN,
    SharedDynamicsTCN,
    dynamics_prediction_loss,
)
from modeling.large_multiscale_structural import (  # noqa: E402
    DEFAULT_SCALES,
    LargeMultiscaleStructuralModel,
    SCALE_FUSION_CONFIG,
)


TEST_SEED = 30042
PER_SAMPLE_FIELDS = [
    "sample_index",
    "relative_path",
    "dynamics",
    "source_num_nodes",
    "num_nodes",
    "graph_family",
    "dynamics_loss_predicted_A",
    "dynamics_loss_zero_A",
    "dynamics_loss_shuffled_A",
    "zero_graph_penalty",
    "shuffled_graph_penalty",
    "roc_auc",
    "pr_auc",
    "average_precision",
    "selected_threshold",
    "f1",
    "jaccard",
    "true_density",
    "predicted_density",
]


def _evaluate_structure(
    soft_adjacency: torch.Tensor,
    adjacency: torch.Tensor,
    threshold: float,
) -> dict[str, float | None]:
    num_nodes = int(adjacency.shape[0])
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    labels = adjacency[upper[0], upper[1]].cpu().numpy()
    scores = soft_adjacency[upper[0], upper[1]].cpu().numpy()
    precision, recall, _ = precision_recall_curve(labels, scores)
    predictions = (scores >= threshold).astype(np.float32)
    roc_auc = None
    if np.unique(labels).size == 2:
        roc_auc = float(roc_auc_score(labels, scores))
    return {
        "roc_auc": roc_auc,
        "pr_auc": float(auc(recall[::-1], precision[::-1])),
        "average_precision": float(average_precision_score(labels, scores)),
        "selected_threshold": threshold,
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "jaccard": float(jaccard_score(labels, predictions, zero_division=0)),
        "true_density": float(labels.mean()),
        "predicted_density": float(predictions.mean()),
    }


def _deterministic_node_permutation(
    num_nodes: int,
    sample_index: int,
    device: torch.device,
) -> torch.Tensor:
    if num_nodes <= 1:
        raise ValueError("graph-dependence permutation requires N > 1")
    rng = np.random.default_rng(
        np.random.SeedSequence([TEST_SEED, sample_index, 2])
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Blind inference for large multiscale RESCENE."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=(
            PROJECT_ROOT
            / "runs/large_multiscale_transformer/best_dynamics.pt"
        ),
    )
    parser.add_argument(
        "--v2-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation/data/v2_obs1000",
    )
    parser.add_argument("--split", type=str, default="test_iid")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs/large_multiscale_transformer_test",
    )
    parser.add_argument("--min-nodes", type=int, default=50)
    parser.add_argument("--max-nodes", type=int, default=100)
    parser.add_argument("--observation-budget", type=int, default=None)
    parser.add_argument("--query-observation-budget", type=int, default=None)
    parser.add_argument("--window-batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    set_seed(TEST_SEED)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )
    training_configuration = checkpoint["configuration"]
    if training_configuration["scale_fusion_type"] != "transformer":
        raise ValueError("checkpoint does not use transformer scale fusion")
    if training_configuration["scale_fusion_config"] != SCALE_FUSION_CONFIG:
        raise ValueError("checkpoint scale fusion configuration is incompatible")
    checkpoint_support_budget = int(
        training_configuration["support_observation_budget"]
    )
    support_observation_budget = (
        checkpoint_support_budget
        if args.observation_budget is None
        else args.observation_budget
    )
    if support_observation_budget != checkpoint_support_budget:
        raise ValueError("inference support budget must match checkpoint")
    checkpoint_query_budget = int(
        training_configuration["query_observation_budget"]
    )
    query_observation_budget = (
        checkpoint_query_budget
        if args.query_observation_budget is None
        else args.query_observation_budget
    )
    if query_observation_budget != checkpoint_query_budget:
        raise ValueError("inference query budget must match checkpoint")
    checkpoint_window_batch_size = int(
        training_configuration["window_batch_size"]
    )
    window_batch_size = (
        checkpoint_window_batch_size
        if args.window_batch_size is None
        else args.window_batch_size
    )
    if window_batch_size <= 0:
        raise ValueError("window_batch_size must be positive")

    if "structural_kernel_state_dicts" not in checkpoint:
        raise KeyError(
            "large checkpoint is missing structural_kernel_state_dicts"
        )
    structural_kernel_states = checkpoint["structural_kernel_state_dicts"]
    if not isinstance(structural_kernel_states, dict):
        raise ValueError("structural_kernel_state_dicts must be a dictionary")
    missing_scales = [
        str(scale)
        for scale in DEFAULT_SCALES
        if str(scale) not in structural_kernel_states
    ]
    if missing_scales:
        raise KeyError(
            "large checkpoint is missing structural kernel states: "
            + ", ".join(missing_scales)
        )
    initial_kernel_state = structural_kernel_states["10"]
    structural_model = LargeMultiscaleStructuralModel(
        training_configuration["small_model_config"],
        initial_kernel_state,
    ).to(device)
    for scale in DEFAULT_SCALES:
        structural_model.kernels[str(scale)].load_state_dict(
            structural_kernel_states[str(scale)],
            strict=True,
        )
    structural_model.scale_fusion.load_state_dict(
        checkpoint["scale_fusion_state_dict"],
        strict=True,
    )
    dynamics_tcn = SharedDynamicsTCN(
        **training_configuration["dynamics_tcn_config"]
    ).to(device)
    dynamics_tcn.load_state_dict(
        checkpoint["dynamics_tcn_state_dict"],
        strict=True,
    )
    dense_gin = SharedDenseGIN(
        **training_configuration["dense_gin_config"]
    ).to(device)
    dense_gin.load_state_dict(
        checkpoint["dense_gin_state_dict"],
        strict=True,
    )
    structural_model.eval()
    dynamics_tcn.eval()
    dense_gin.eval()
    selected_threshold = float(checkpoint["selected_threshold"])

    dataset = LargeGraphDynamicsDataset(
        args.split,
        args.v2_root,
        observation_budget=support_observation_budget,
        query_observation_budget=query_observation_budget,
        min_nodes=args.min_nodes,
        max_nodes=args.max_nodes,
        randomize_rollouts=False,
        sampling_seed=TEST_SEED,
        include_adjacency=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_large_graph_sample,
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    configuration = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_cycle": int(checkpoint["cycle"]),
        "v2_root": str(args.v2_root.resolve()),
        "split": args.split,
        "min_nodes": args.min_nodes,
        "max_nodes": args.max_nodes,
        "support_observation_budget": support_observation_budget,
        "query_observation_budget": query_observation_budget,
        "window_batch_size": window_batch_size,
        "selected_threshold": selected_threshold,
        "threshold_source": "large_checkpoint",
        "test_seed": TEST_SEED,
        "device": str(device),
    }
    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(configuration, handle, indent=2, ensure_ascii=False)
    wandb.init(
        project="RESCENE",
        job_type="large_multiscale_inference",
        config=configuration,
    )

    rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    progress = tqdm(
        loader,
        desc="Large blind inference",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=False,
    )
    with torch.no_grad():
        for sample in progress:
            support_x = sample["support_x"].to(device)
            query_x = sample["query_x"].to(device)
            structural_output = structural_model(support_x, window_batch_size)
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
            soft_adjacency = structural_output["soft_adjacency"].cpu()
            adjacency = sample["adjacency"]
            metrics = _evaluate_structure(
                soft_adjacency,
                adjacency,
                selected_threshold,
            )
            predicted_loss_value = float(predicted_loss.item())
            zero_loss_value = float(zero_loss.item())
            shuffled_loss_value = float(shuffled_loss.item())
            row = {
                "sample_index": sample["sample_index"],
                "relative_path": sample["relative_path"],
                "dynamics": sample["dynamics"],
                "source_num_nodes": sample["source_num_nodes"],
                "num_nodes": sample["num_nodes"],
                "graph_family": sample["graph_family"],
                "dynamics_loss_predicted_A": predicted_loss_value,
                "dynamics_loss_zero_A": zero_loss_value,
                "dynamics_loss_shuffled_A": shuffled_loss_value,
                "zero_graph_penalty": zero_loss_value - predicted_loss_value,
                "shuffled_graph_penalty": (
                    shuffled_loss_value - predicted_loss_value
                ),
                **metrics,
            }
            rows.append(row)
            predictions.append(
                {
                    "sample_index": sample["sample_index"],
                    "relative_path": sample["relative_path"],
                    "dynamics": sample["dynamics"],
                    "source_num_nodes": sample["source_num_nodes"],
                    "num_nodes": sample["num_nodes"],
                    "graph_family": sample["graph_family"],
                    "S_lag": structural_output["lagged_correlation"].cpu(),
                    "Z10": structural_output["scale_logits"][10].cpu(),
                    "Z15": structural_output["scale_logits"][15].cpu(),
                    "Z20": structural_output["scale_logits"][20].cpu(),
                    "Z_fused": structural_output["fused_logits"].cpu(),
                    "A_soft": soft_adjacency,
                    "predicted_adjacency": (
                        soft_adjacency >= selected_threshold
                    ).to(torch.float32),
                    "true_adjacency": adjacency.clone(),
                }
            )

    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_cycle": int(checkpoint["cycle"]),
        "split": args.split,
        "selected_threshold": selected_threshold,
        **_macro_summary(rows),
        "by_dynamics": _group_summary(rows, "dynamics"),
        "by_num_nodes": _group_summary(rows, "num_nodes"),
        "by_source_num_nodes": _group_summary(rows, "source_num_nodes"),
        "by_graph_family": _group_summary(rows, "graph_family"),
    }
    per_sample_path = output_dir / "per_sample.csv"
    with per_sample_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PER_SAMPLE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)
    torch.save(predictions, output_dir / "predictions.pt")

    wandb_metrics = {
        "test/Dynamics_BCE_predicted_A": summary[
            "macro_dynamics_loss_predicted_A"
        ],
        "test/Dynamics_BCE_zero_A": summary[
            "macro_dynamics_loss_zero_A"
        ],
        "test/Dynamics_BCE_shuffled_A": summary[
            "macro_dynamics_loss_shuffled_A"
        ],
        "test/ZeroGraph_Penalty": summary["macro_zero_graph_penalty"],
        "test/ShuffledGraph_Penalty": summary[
            "macro_shuffled_graph_penalty"
        ],
        "test/Macro_AP": summary["macro_average_precision"],
        "test/Macro_PR_AUC": summary["macro_pr_auc"],
        "test/Macro_F1": summary["macro_f1"],
        "test/Macro_Jaccard": summary["macro_jaccard"],
    }
    if summary["macro_roc_auc"] is not None:
        wandb_metrics["test/Macro_ROC_AUC"] = summary["macro_roc_auc"]
    wandb.log(wandb_metrics)
    table = wandb.Table(columns=PER_SAMPLE_FIELDS)
    for row in rows:
        table.add_data(*(row[field] for field in PER_SAMPLE_FIELDS))
    wandb.log({"large_inference/per_sample": table})
    wandb.save(str(output_dir / "config.json"))
    wandb.save(str(per_sample_path))
    wandb.save(str(summary_path))
    wandb.finish()

    print("Large multiscale blind inference completed")
    print(f"Samples: {summary['sample_count']}")
    print(
        "Dynamics BCE (predicted A): "
        f"{summary['macro_dynamics_loss_predicted_A']:.6f}"
    )
    print(f"Macro AP: {summary['macro_average_precision']:.6f}")


if __name__ == "__main__":
    main()
