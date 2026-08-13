"""Blind test evaluation for the supervised RESCENE structural baseline."""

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

from inference.infer_v3_langevin_ebm import (  # noqa: E402
    MAX_NUM_NODES,
    SameNodeCountBatchSampler,
    V3BlindInferenceDataset,
    _collate_same_node_count,
    _scalar_int,
    _set_seed,
)
from modeling.v3_supervised_structural import (  # noqa: E402
    RESCENESupervisedStructuralModel,
)


BATCH_SIZE = 4
NUM_WORKERS = 0
TEST_SEED = 30042
PER_GRAPH_FIELDS = [
    "sample_index",
    "relative_path",
    "dynamics",
    "num_nodes",
    "roc_auc",
    "pr_auc",
    "average_precision",
    "selected_threshold",
    "f1",
    "jaccard",
    "true_density",
    "predicted_density",
]


def _evaluate_graph(
    edge_scores: torch.Tensor,
    adjacency: torch.Tensor,
    threshold: float,
) -> dict[str, float]:
    num_nodes = int(adjacency.shape[0])
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    labels = adjacency[upper[0], upper[1]].numpy()
    scores = edge_scores[upper[0], upper[1]].numpy()
    if labels.sum() == 0:
        raise ValueError("ROC-AUC is undefined for an empty graph")
    precision, recall, _ = precision_recall_curve(labels, scores)
    predictions = (scores >= threshold).astype(np.float32)
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(auc(recall[::-1], precision[::-1])),
        "average_precision": float(average_precision_score(labels, scores)),
        "selected_threshold": threshold,
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "jaccard": float(
            jaccard_score(labels, predictions, zero_division=0)
        ),
        "true_density": float(labels.mean()),
        "predicted_density": float(predictions.mean()),
    }


def _macro_summary(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    return {
        "sample_count": len(rows),
        "macro_average_precision": float(
            np.mean([row["average_precision"] for row in rows])
        ),
        "macro_roc_auc": float(np.mean([row["roc_auc"] for row in rows])),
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


def _group_summary(
    rows: list[dict[str, Any]], field: str
) -> dict[str, dict[str, float | int]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row[field]), []).append(row)
    return {key: _macro_summary(values) for key, values in groups.items()}


def _count_complete_graph_samples(dataset: V3BlindInferenceDataset) -> int:
    complete_graphs = 0
    for sample_index in range(len(dataset)):
        adjacency = dataset[sample_index]["adjacency"]
        num_nodes = int(adjacency.shape[0])
        upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
        labels = adjacency[upper[0], upper[1]]
        if float(labels.sum().item()) == labels.numel():
            complete_graphs += 1
    return complete_graphs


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
    parser = argparse.ArgumentParser(
        description="Blind test for supervised RESCENE structural inference."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--v2-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation" / "data" / "v2",
    )
    parser.add_argument("--split", type=str, default="test_iid")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "v3_supervised_structural_test",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    _set_seed(TEST_SEED)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {args.device!r} was requested, but CUDA is unavailable"
        )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    selected_threshold = float(checkpoint["validation_selected_threshold"])
    model = RESCENESupervisedStructuralModel(
        **checkpoint["model_config"]
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    filter_statistics = _manifest_node_filter_statistics(
        args.v2_root, args.split
    )
    dataset = V3BlindInferenceDataset(args.split, args.v2_root)
    complete_graph_samples = _count_complete_graph_samples(dataset)
    loader = DataLoader(
        dataset,
        batch_sampler=SameNodeCountBatchSampler(dataset, BATCH_SIZE),
        num_workers=NUM_WORKERS,
        collate_fn=_collate_same_node_count,
        pin_memory=device.type == "cuda",
    )
    configuration = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "v2_root": str(args.v2_root.resolve()),
        "split": args.split,
        "validation_selected_threshold": selected_threshold,
        "test_seed": TEST_SEED,
        "device": str(device),
        "manifest_filter_statistics": filter_statistics,
        "complete_graph_samples_excluded_from_metrics": complete_graph_samples,
    }
    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(configuration, handle, indent=2, ensure_ascii=False)
    wandb.init(
        project="RESCENE",
        job_type="blind_inference",
        config=configuration,
    )
    wandb.run.name = (
        f"supervised_blind_epoch{checkpoint['epoch']}_{args.split}"
    )

    rows: list[dict[str, Any]] = []
    predictions = []
    skipped_complete_graphs = 0
    progress = tqdm(
        loader,
        desc="Blind supervised inference",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=False,
    )
    with torch.no_grad():
        for batch in progress:
            logits = model(batch["x"].to(device))
            edge_scores = torch.sigmoid(logits).cpu()
            diagonal = torch.eye(
                edge_scores.shape[-1],
                dtype=torch.bool,
            )
            edge_scores = edge_scores.masked_fill(diagonal, 0.0)
            for index in range(int(edge_scores.shape[0])):
                prediction = {
                    "sample_index": int(batch["sample_index"][index]),
                    "relative_path": batch["relative_path"][index],
                    "dynamics": batch["dynamics"][index],
                    "num_nodes": int(batch["num_nodes"]),
                    "edge_scores": edge_scores[index].clone(),
                    "predicted_adjacency": (
                        edge_scores[index] >= selected_threshold
                    ).to(torch.float32),
                    "true_adjacency": batch["adjacency"][index].clone(),
                }
                predictions.append(prediction)
                num_nodes = prediction["num_nodes"]
                upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
                labels = prediction["true_adjacency"][upper[0], upper[1]]
                if float(labels.sum().item()) == labels.numel():
                    skipped_complete_graphs += 1
                    continue
                metrics = _evaluate_graph(
                    edge_scores[index],
                    batch["adjacency"][index],
                    selected_threshold,
                )
                row = {
                    "sample_index": int(batch["sample_index"][index]),
                    "relative_path": batch["relative_path"][index],
                    "dynamics": batch["dynamics"][index],
                    "num_nodes": int(batch["num_nodes"]),
                    **metrics,
                }
                rows.append(row)

    print(
        "Blind inference skipped complete graphs from metrics: "
        f"{skipped_complete_graphs}"
    )

    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "split": args.split,
        "validation_selected_threshold": selected_threshold,
        "skipped_complete_graphs": skipped_complete_graphs,
        **_macro_summary(rows),
        "by_dynamics": _group_summary(rows, "dynamics"),
        "by_num_nodes": _group_summary(rows, "num_nodes"),
    }
    per_graph_path = output_dir / "per_sample.csv"
    with per_graph_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PER_GRAPH_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)
    predictions_path = output_dir / "predictions.pt"
    torch.save(predictions, predictions_path)

    wandb.log(
        {
            "test/Macro_AP": summary["macro_average_precision"],
            "test/Macro_ROC_AUC": summary["macro_roc_auc"],
            "test/Macro_PR_AUC": summary["macro_pr_auc"],
            "test/Macro_F1": summary["macro_f1"],
            "test/Macro_Jaccard": summary["macro_jaccard"],
        }
    )
    table = wandb.Table(columns=PER_GRAPH_FIELDS)
    for row in rows:
        table.add_data(*(row[field] for field in PER_GRAPH_FIELDS))
    wandb.log({"inference/per_sample": table})
    wandb.save(str(output_dir / "config.json"))
    wandb.save(str(per_graph_path))
    wandb.save(str(summary_path))
    wandb.finish()

    print("Supervised blind inference completed")
    print(f"Samples: {summary['sample_count']}")
    print(f"Macro AP: {summary['macro_average_precision']:.6f}")
    print(f"Macro ROC-AUC: {summary['macro_roc_auc']:.6f}")
    print(f"Macro PR-AUC: {summary['macro_pr_auc']:.6f}")
    print(f"Macro F1: {summary['macro_f1']:.6f}")
    print(f"Macro Jaccard: {summary['macro_jaccard']:.6f}")


if __name__ == "__main__":
    main()
