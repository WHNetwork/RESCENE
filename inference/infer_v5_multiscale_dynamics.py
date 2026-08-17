"""Single-forward inference for RESCENE v5 multiscale structural refinement."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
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
    RESCENEDenseGINDynamicsPredictor,
    RESCENEMultiscaleStructuralRefiner,
)
from training.train_v4_graph_ebm import (  # noqa: E402
    SameNodeCountBatchSampler,
    V4GraphEBMDataset,
    _collate_same_node_count,
)


BATCH_SIZE = 4
NUM_WORKERS = 0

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
PER_SAMPLE_FIELDS = [
    "relative_path",
    "dynamics",
    "num_nodes",
    "true_edge_count",
    "candidate_recall",
    *[
        f"{section}_{QUALITY_LABELS[name]}"
        for section in ("before", "after", "delta")
        for name in QUALITY_METRICS
    ],
    "initial_dynamics_BCE",
    "refined_dynamics_BCE",
]


def _candidate_recall(
    candidate_mask: torch.Tensor,
    true_adjacency: torch.Tensor,
) -> float | None:
    num_nodes = int(true_adjacency.shape[0])
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    labels = true_adjacency[upper[0], upper[1]]
    true_count = int(labels.sum().item())
    if true_count == 0:
        return None
    candidates = candidate_mask[upper[0], upper[1]]
    return float(candidates[labels == 1].float().mean().item())


def _section_metrics(
    rows: list[dict[str, Any]],
    section: str,
) -> dict[str, float] | None:
    evaluable = [row for row in rows if row["before_metrics"] is not None]
    if not evaluable:
        return None
    return {
        name: float(np.mean([row[f"{section}_metrics"][name] for row in evaluable]))
        for name in QUALITY_METRICS
    }


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    before = _section_metrics(rows, "before")
    after = _section_metrics(rows, "after")
    delta = (
        {name: after[name] - before[name] for name in QUALITY_METRICS}
        if before is not None and after is not None
        else None
    )
    candidate_values = [
        row["candidate_recall"]
        for row in rows
        if row["candidate_recall"] is not None
    ]
    return {
        "sample_count": len(rows),
        "quality_evaluable_sample_count": sum(
            row["before_metrics"] is not None for row in rows
        ),
        "candidate_recall": (
            float(np.mean(candidate_values)) if candidate_values else None
        ),
        "before": before,
        "after": after,
        "delta": delta,
        "initial_dynamics_BCE": float(
            np.mean([row["initial_dynamics_BCE"] for row in rows])
        ),
        "refined_dynamics_BCE": float(
            np.mean([row["refined_dynamics_BCE"] for row in rows])
        ),
        "dynamics_BCE_delta": float(
            np.mean(
                [
                    row["refined_dynamics_BCE"] - row["initial_dynamics_BCE"]
                    for row in rows
                ]
            )
        ),
    }


def _group_summary(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row[field]), []).append(row)
    return {key: _summary(values) for key, values in grouped.items()}


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Infer graph structure with RESCENE v5 multiscale refinement."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "runs" / "v5_multiscale_dynamics" / "best.pt",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation" / "data" / "v2",
    )
    parser.add_argument("--split", type=str, default="test_iid")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "v5_multiscale_dynamics_inference",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {args.device!r} requested but unavailable")
    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"v5 checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    structural_model = RESCENESupervisedStructuralModel(
        **checkpoint["pretrained_model_config"]
    ).to(device)
    refiner_config = dict(checkpoint["refiner_config"])
    refiner_config["scales"] = tuple(refiner_config["scales"])
    refiner = RESCENEMultiscaleStructuralRefiner(
        structural_model=structural_model, **refiner_config
    ).to(device)
    densegin = RESCENEDenseGINDynamicsPredictor(
        **checkpoint["densegin_config"]
    ).to(device)
    refiner.load_state_dict(checkpoint["refiner_state_dict"], strict=True)
    densegin.load_state_dict(checkpoint["densegin_state_dict"], strict=True)
    refiner.eval()
    densegin.eval()
    for parameter in refiner.parameters():
        parameter.requires_grad_(False)
    for parameter in densegin.parameters():
        parameter.requires_grad_(False)
    dataset = V4GraphEBMDataset(args.split, args.data_root)
    loader = DataLoader(
        dataset,
        batch_sampler=SameNodeCountBatchSampler(
            dataset, args.batch_size, shuffle=False
        ),
        num_workers=NUM_WORKERS,
        collate_fn=_collate_same_node_count,
        pin_memory=device.type == "cuda",
    )
    rows: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    progress = tqdm(
        loader,
        desc="V5 inference",
        ncols=130,
        dynamic_ncols=False,
        ascii=True,
        leave=False,
    )
    with torch.no_grad():
        for batch in progress:
            x = batch["x"].to(device)
            inferred = refiner(x)
            targets = x[:, :, :, 1:, 0]
            initial_prediction = densegin(x, inferred["initial_adjacency"])
            refined_prediction = densegin(x, inferred["refined_adjacency"])
            initial_losses = F.binary_cross_entropy_with_logits(
                initial_prediction, targets, reduction="none"
            ).mean(dim=(1, 2, 3))
            refined_losses = F.binary_cross_entropy_with_logits(
                refined_prediction, targets, reduction="none"
            ).mean(dim=(1, 2, 3))
            true_batch = batch["adjacency"]
            initial_scores = inferred["initial_adjacency"].cpu()
            refined_scores = inferred["refined_adjacency"].cpu()
            candidate_masks = inferred["candidate_mask"].cpu()
            for index in range(int(x.shape[0])):
                true_adjacency = true_batch[index]
                num_nodes = int(batch["num_nodes"])
                upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
                labels = true_adjacency[upper[0], upper[1]]
                true_edge_count = int(labels.sum().item())
                record: dict[str, Any] = {
                    "relative_path": batch["relative_path"][index],
                    "dynamics": batch["dynamics"][index],
                    "num_nodes": num_nodes,
                    "true_edge_count": true_edge_count,
                    "candidate_recall": _candidate_recall(
                        candidate_masks[index], true_adjacency
                    ),
                    "before_metrics": None,
                    "after_metrics": None,
                    "initial_dynamics_BCE": float(initial_losses[index].item()),
                    "refined_dynamics_BCE": float(refined_losses[index].item()),
                }
                if true_edge_count > 0 and true_edge_count < labels.numel():
                    before_metrics, _ = evaluate_sample(
                        initial_scores[index], true_adjacency
                    )
                    after_metrics, _ = evaluate_sample(
                        refined_scores[index], true_adjacency
                    )
                    record["before_metrics"] = before_metrics
                    record["after_metrics"] = after_metrics
                csv_record = {
                    field: record[field]
                    for field in (
                        "relative_path",
                        "dynamics",
                        "num_nodes",
                        "true_edge_count",
                        "candidate_recall",
                        "initial_dynamics_BCE",
                        "refined_dynamics_BCE",
                    )
                }
                for name in QUALITY_METRICS:
                    label = QUALITY_LABELS[name]
                    before_value = (
                        record["before_metrics"][name]
                        if record["before_metrics"] is not None
                        else None
                    )
                    after_value = (
                        record["after_metrics"][name]
                        if record["after_metrics"] is not None
                        else None
                    )
                    csv_record[f"before_{label}"] = before_value
                    csv_record[f"after_{label}"] = after_value
                    csv_record[f"delta_{label}"] = (
                        after_value - before_value
                        if before_value is not None and after_value is not None
                        else None
                    )
                rows.append(record)
                csv_rows.append(csv_record)
    all_summary = _summary(rows)
    in_range_rows = [row for row in rows if row["num_nodes"] <= 50]
    extrapolation_rows = [row for row in rows if row["num_nodes"] > 50]
    summary = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "split": args.split,
        "data_root": str(args.data_root.resolve()),
        "sample_count": len(rows),
        "candidate_recall": all_summary["candidate_recall"],
        "before": all_summary["before"],
        "after": all_summary["after"],
        "delta": all_summary["delta"],
        "initial_dynamics_BCE": all_summary["initial_dynamics_BCE"],
        "refined_dynamics_BCE": all_summary["refined_dynamics_BCE"],
        "dynamics_BCE_delta": all_summary["dynamics_BCE_delta"],
        "ALL": all_summary,
        "N <= 50": _summary(in_range_rows) if in_range_rows else None,
        "N > 50": _summary(extrapolation_rows) if extrapolation_rows else None,
        "by_dynamics": _group_summary(rows, "dynamics"),
        "by_num_nodes": _group_summary(rows, "num_nodes"),
    }
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "summary.json", summary)
    with (output_dir / "per_sample.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=PER_SAMPLE_FIELDS)
        writer.writeheader()
        writer.writerows(csv_rows)
    print("v5 multiscale dynamics inference completed")
    print(f"Samples: {len(rows)}")
    if all_summary["after"] is not None:
        print(f"After macro AP: {all_summary['after']['average_precision']:.6f}")


if __name__ == "__main__":
    main()
