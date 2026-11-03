"""Evaluate the final small structural checkpoint on small_discrete test data."""

from __future__ import annotations

import argparse
import csv
import json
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
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loading.structural import (  # noqa: E402
    DYNAMICS_FIELDS,
    StructuralTrainingDataset,
    TrainingSameNodeCountBatchSampler,
    collate_structural_training_batch,
)
from modeling.small_structural import (  # noqa: E402
    RESCENESmallStructuralModel,
)
from evaluation.reporting import (  # noqa: E402
    add_swanlab_arguments,
    publish,
    sample_figures,
)


DATA_ROOT = PROJECT_ROOT / "data_generation" / "data" / "small_discrete"
CHECKPOINT_PATH = (
    PROJECT_ROOT / "runs" / "small_structural_obs1000" / "best.pt"
)
SPLIT = "test"
TRAJECTORY_POOL = "query"
OBSERVATION_BUDGET = 1000
SELECTED_ROLLOUTS = 100
NUM_STEPS_PER_ROLLOUT = 10
BATCH_SIZE = 4
NUM_WORKERS = 0
SEED = 42
DEVICE = "cuda"


def _sample_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float | None]:
    predictions = (scores >= threshold).astype(np.float32)
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "pr_auc": float(auc(recall[::-1], precision[::-1])),
        "roc_auc": (
            float(roc_auc_score(labels, scores))
            if np.unique(labels).size == 2
            else None
        ),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "jaccard": float(jaccard_score(labels, predictions, zero_division=0)),
    }


def _aggregate(records: list[dict[str, Any]]) -> dict[str, float | int | None]:
    metrics = ("average_precision", "pr_auc", "roc_auc", "f1", "jaccard")
    aggregated: dict[str, float | int | None] = {
        "sample_count": len(records),
    }
    for metric in metrics:
        values = [record[metric] for record in records if record[metric] is not None]
        aggregated[metric] = float(np.mean(values)) if values else None
    return aggregated


def _graph_metadata(
    dataset: StructuralTrainingDataset,
) -> dict[str, dict[str, int | str]]:
    metadata: dict[str, dict[str, int | str]] = {}
    for relative_path, expected_num_nodes, _ in dataset.samples:
        if relative_path in metadata:
            continue
        with np.load(dataset.data_root / relative_path, allow_pickle=False) as data:
            num_nodes = int(np.asarray(data["num_nodes"]).item())
            if num_nodes != expected_num_nodes:
                raise ValueError("num_nodes changed after dataset indexing")
            metadata[relative_path] = {
                "relative_path": relative_path,
                "source_num_nodes": int(
                    np.asarray(data["source_num_nodes"]).item()
                ),
                "num_nodes": num_nodes,
                "graph_family": str(np.asarray(data["graph_family"]).item()),
                "target_mean_degree": int(
                    np.asarray(data["target_mean_degree"]).item()
                ),
            }
    return metadata


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the discrete small structural predictor.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--split", default=SPLIT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=DEVICE)
    add_swanlab_arguments(parser)
    args = parser.parse_args()
    checkpoint_path = args.checkpoint.resolve()
    data_root = args.data_root.resolve()
    output_dir = (args.output_dir.resolve() if args.output_dir is not None else
                  checkpoint_path.parent / "evaluation_test")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    for field in (
        "model_config",
        "model_state_dict",
        "validation_selected_threshold",
    ):
        if field not in checkpoint:
            raise KeyError(f"checkpoint is missing required key: {field}")
    validation_threshold = float(checkpoint["validation_selected_threshold"])

    dataset = StructuralTrainingDataset(
        split=args.split,
        data_root=data_root,
        observation_budget=OBSERVATION_BUDGET,
        trajectory_pool=TRAJECTORY_POOL,
        randomize_rollouts=False,
        sampling_seed=SEED,
    )
    if dataset.selected_rollouts != SELECTED_ROLLOUTS:
        raise ValueError("small structural test evaluation requires 100 query rollouts")
    if dataset.num_steps_per_rollout != NUM_STEPS_PER_ROLLOUT:
        raise ValueError(
            "small structural test evaluation requires 10 transitions per rollout"
        )
    graph_metadata = _graph_metadata(dataset)
    loader = DataLoader(
        dataset,
        batch_sampler=TrainingSameNodeCountBatchSampler(
            dataset,
            BATCH_SIZE,
            shuffle=False,
        ),
        num_workers=NUM_WORKERS,
        collate_fn=collate_structural_training_batch,
        pin_memory=device.type == "cuda",
    )

    model = RESCENESmallStructuralModel(
        **dict(checkpoint["model_config"])
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    records: list[dict[str, Any]] = []
    sample_paths: list[Path] = []
    seen_plot_groups: set[tuple[str, str]] = set()
    swanlab_enabled = args.swanlab_mode != "disabled"
    progress = tqdm(
        loader,
        desc="Evaluate small structural test",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    with torch.no_grad():
        for batch in progress:
            x = batch["x"].to(device)
            adjacency = batch["adjacency"].to(device)
            logits = model(x)
            num_nodes = int(logits.shape[-1])
            upper = torch.triu_indices(
                num_nodes,
                num_nodes,
                offset=1,
                device=device,
            )
            labels = adjacency[:, upper[0], upper[1]].cpu().numpy()
            scores = torch.sigmoid(logits[:, upper[0], upper[1]]).cpu().numpy()
            for batch_index, sample_index in enumerate(
                batch["sample_index"].tolist()
            ):
                relative_path, _, dynamics = dataset.samples[sample_index]
                records.append(
                    {
                        "sample_index": int(sample_index),
                        **graph_metadata[relative_path],
                        "dynamics": dynamics,
                        **_sample_metrics(
                            labels[batch_index],
                            scores[batch_index],
                            validation_threshold,
                        ),
                    }
                )
                if swanlab_enabled:
                    sample_paths.extend(sample_figures(
                        output_dir,
                        records[-1],
                        adjacency[batch_index],
                        torch.sigmoid(logits[batch_index]),
                        seen_plot_groups,
                    ))

    num_nodes_values = sorted({int(record["num_nodes"]) for record in records})
    graph_families = sorted({str(record["graph_family"]) for record in records})
    summary = {
        "overall": _aggregate(records),
        "by_num_nodes": {
            str(num_nodes): _aggregate(
                [record for record in records if record["num_nodes"] == num_nodes]
            )
            for num_nodes in num_nodes_values
        },
        "by_graph_family": {
            family: _aggregate(
                [
                    record
                    for record in records
                    if record["graph_family"] == family
                ]
            )
            for family in graph_families
        },
        "by_dynamics": {
            dynamics: _aggregate(
                [record for record in records if record["dynamics"] == dynamics]
            )
            for dynamics in DYNAMICS_FIELDS
        },
    }

    config = {
        "checkpoint": str(checkpoint_path),
        "data_root": str(data_root),
        "split": args.split,
        "trajectory_pool": TRAJECTORY_POOL,
        "observation_budget": OBSERVATION_BUDGET,
        "selected_rollouts": dataset.selected_rollouts,
        "num_steps_per_rollout": dataset.num_steps_per_rollout,
        "validation_selected_threshold": validation_threshold,
        "sample_count": len(records),
        "swanlab_mode": args.swanlab_mode,
        "swanlab_project": args.swanlab_project,
        "swanlab_experiment_name": args.swanlab_experiment_name,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "config.json", config)
    _write_csv(output_dir / "per_sample.csv", records)
    _write_json(output_dir / "summary.json", summary)
    publish(
        records, summary, "discrete", "small", output_dir,
        args, config, sample_paths,
    )


if __name__ == "__main__":
    main()
