"""Evaluate a trained continuous small-graph structural predictor on test data."""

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

from data_loading.structural_continuous import (  # noqa: E402
    DYNAMICS_FIELDS,
    InferenceSameNodeCountBatchSampler,
    StructuralInferenceDataset,
    collate_structural_inference_batch,
)
from modeling.small_structural_continuous import (  # noqa: E402
    RESCENEContinuousSmallStructuralModel,
)
from evaluation.reporting import (  # noqa: E402
    add_swanlab_arguments,
    publish,
    sample_figures,
)


DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "runs" / "small_structural_continuous_obs1000" / "best.pt"
)
DEFAULT_DATA_ROOT = (
    PROJECT_ROOT / "data_generation" / "data" / "small_continuous"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "small_structural_continuous_test"
DEFAULT_SPLIT = "test"
DEFAULT_DEVICE = "cuda"
TRAJECTORY_POOL = "support"
BATCH_SIZE = 4
NUM_WORKERS = 0
EXPECTED_INPUT_REPRESENTATION = "delta_4d_zero_padded"
EXPECTED_NORMALIZATION = "sample_channel_zscore"
EXPECTED_NORMALIZATION_EPSILON = 1.0e-6


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the continuous small structural predictor."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split", type=str, default=DEFAULT_SPLIT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE)
    add_swanlab_arguments(parser)
    return parser.parse_args()


def _validate_training_protocol(
    training_configuration: dict[str, Any],
) -> int:
    expected_values = {
        "input_representation": EXPECTED_INPUT_REPRESENTATION,
        "normalization": EXPECTED_NORMALIZATION,
        "normalization_epsilon": EXPECTED_NORMALIZATION_EPSILON,
    }
    for field, expected in expected_values.items():
        actual = training_configuration.get(field)
        if actual != expected:
            raise ValueError(
                f"checkpoint training_configuration[{field!r}] must be "
                f"{expected!r}, got {actual!r}"
            )

    observation_budget = training_configuration.get("observation_budget")
    if not isinstance(observation_budget, int) or isinstance(
        observation_budget, bool
    ):
        raise ValueError(
            "checkpoint training_configuration['observation_budget'] "
            "must be an integer"
        )
    return observation_budget


def _sample_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float | None]:
    predictions = scores >= threshold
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
        "jaccard": float(
            jaccard_score(labels, predictions, zero_division=0)
        ),
        "true_density": float(np.mean(labels)),
        "predicted_density": float(np.mean(predictions)),
    }


def _aggregate(records: list[dict[str, Any]]) -> dict[str, float | int | None]:
    metric_names = (
        "average_precision",
        "pr_auc",
        "roc_auc",
        "f1",
        "jaccard",
        "true_density",
        "predicted_density",
    )
    result: dict[str, float | int | None] = {
        "sample_count": len(records),
        "roc_auc_defined_sample_count": sum(
            record["roc_auc"] is not None for record in records
        ),
    }
    for metric_name in metric_names:
        values = [
            float(record[metric_name])
            for record in records
            if record[metric_name] is not None
        ]
        result[metric_name] = float(np.mean(values)) if values else None
    return result


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "sample_index",
        "relative_path",
        "dynamics",
        "num_nodes",
        "selected_threshold",
        "average_precision",
        "pr_auc",
        "roc_auc",
        "f1",
        "jaccard",
        "true_density",
        "predicted_density",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _format_metric(value: float | int | None) -> str:
    return "N/A" if value is None else f"{float(value):.6f}"


def _print_metric_group(name: str, metrics: dict[str, Any]) -> None:
    print(f"{name}:")
    print(f"AP={_format_metric(metrics['average_precision'])}")
    print(f"PR-AUC={_format_metric(metrics['pr_auc'])}")
    print(f"ROC-AUC={_format_metric(metrics['roc_auc'])}")
    print(f"F1={_format_metric(metrics['f1'])}")
    print(f"Jaccard={_format_metric(metrics['jaccard'])}")


def main() -> None:
    args = _parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {args.device!r} was requested, but CUDA is unavailable"
        )

    checkpoint_path = args.checkpoint.resolve()
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    for field in (
        "epoch",
        "model_config",
        "model_state_dict",
        "training_configuration",
        "validation_selected_threshold",
    ):
        if field not in checkpoint:
            raise KeyError(f"checkpoint is missing required key: {field}")

    training_configuration = checkpoint["training_configuration"]
    if not isinstance(training_configuration, dict):
        raise ValueError("checkpoint training_configuration must be a dictionary")
    observation_budget = _validate_training_protocol(training_configuration)
    selected_threshold = float(checkpoint["validation_selected_threshold"])

    dataset = StructuralInferenceDataset(
        args.split,
        data_root,
        observation_budget=observation_budget,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=InferenceSameNodeCountBatchSampler(dataset, BATCH_SIZE),
        num_workers=NUM_WORKERS,
        collate_fn=collate_structural_inference_batch,
        pin_memory=device.type == "cuda",
    )

    model = RESCENEContinuousSmallStructuralModel(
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
        desc="Evaluate continuous small structural test",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    with torch.no_grad():
        for batch in progress:
            x = batch["x"].to(device)
            expected_shape = (
                dataset.selected_support_rollouts,
                int(batch["num_nodes"]),
                dataset.num_steps_per_rollout + 1,
                4,
            )
            if tuple(x.shape[1:]) != expected_shape:
                raise ValueError(
                    "continuous inference input must have shape "
                    f"[B, R, N, T, 4], got {tuple(x.shape)}"
                )

            logits = model(x)
            scores = torch.sigmoid(logits)

            adjacency = batch["adjacency"].to(device)
            num_nodes = int(logits.shape[-1])
            upper = torch.triu_indices(
                num_nodes,
                num_nodes,
                offset=1,
                device=device,
            )
            upper_scores = scores[:, upper[0], upper[1]].cpu().numpy()
            upper_labels = adjacency[:, upper[0], upper[1]].cpu().numpy()

            for batch_index, sample_index in enumerate(
                batch["sample_index"].tolist()
            ):
                records.append(
                    {
                        "sample_index": int(sample_index),
                        "relative_path": batch["relative_path"][batch_index],
                        "dynamics": batch["dynamics"][batch_index],
                        "num_nodes": int(batch["num_nodes"]),
                        "selected_threshold": selected_threshold,
                        **_sample_metrics(
                            upper_labels[batch_index],
                            upper_scores[batch_index],
                            selected_threshold,
                        ),
                    }
                )
                if swanlab_enabled:
                    sample_paths.extend(sample_figures(
                        output_dir,
                        records[-1],
                        adjacency[batch_index],
                        scores[batch_index],
                        seen_plot_groups,
                    ))

    overall = _aggregate(records)
    by_dynamics = {
        dynamics: _aggregate(
            [record for record in records if record["dynamics"] == dynamics]
        )
        for dynamics in DYNAMICS_FIELDS
    }
    roc_auc_defined_sample_count = int(
        overall["roc_auc_defined_sample_count"]
    )
    checkpoint_epoch = int(checkpoint["epoch"])
    summary = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint_epoch,
        "split": args.split,
        "trajectory_pool": TRAJECTORY_POOL,
        "observation_budget": observation_budget,
        "selected_rollouts": dataset.selected_support_rollouts,
        "num_steps_per_rollout": dataset.num_steps_per_rollout,
        "selected_threshold": selected_threshold,
        "threshold_source": "checkpoint_validation_selected_threshold",
        "sample_count": len(records),
        "roc_auc_defined_sample_count": roc_auc_defined_sample_count,
        "overall": {
            key: overall[key]
            for key in (
                "average_precision",
                "pr_auc",
                "roc_auc",
                "f1",
                "jaccard",
                "true_density",
                "predicted_density",
            )
        },
        "by_dynamics": by_dynamics,
    }
    config = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint_epoch,
        "data_root": str(data_root),
        "split": args.split,
        "trajectory_pool": TRAJECTORY_POOL,
        "observation_budget": observation_budget,
        "selected_rollouts": dataset.selected_support_rollouts,
        "num_steps_per_rollout": dataset.num_steps_per_rollout,
        "selected_threshold": selected_threshold,
        "threshold_source": "checkpoint_validation_selected_threshold",
        "input_representation": training_configuration["input_representation"],
        "normalization": training_configuration["normalization"],
        "normalization_epsilon": training_configuration[
            "normalization_epsilon"
        ],
        "device": str(device),
        "sample_count": len(records),
        "swanlab_mode": args.swanlab_mode,
        "swanlab_project": args.swanlab_project,
        "swanlab_experiment_name": args.swanlab_experiment_name,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "per_sample.csv", records)
    _write_json(output_dir / "summary.json", summary)
    _write_json(output_dir / "config.json", config)
    publish(
        records, summary, "continuous", "small", output_dir,
        args, config, sample_paths,
    )

    print("Test completed")
    print(f"Samples = {len(records)}")
    print(f"Observation budget = {observation_budget}")
    print(f"Validation-selected threshold = {selected_threshold:.6f}")
    print()
    _print_metric_group("Overall", summary["overall"])
    for dynamics, display_name in (
        ("spring", "Spring"),
        ("mmk", "MMK"),
        ("kuramoto", "Kuramoto"),
        ("cml", "CML"),
    ):
        print()
        _print_metric_group(display_name, by_dynamics[dynamics])


if __name__ == "__main__":
    main()
