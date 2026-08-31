"""Blind N500 and N100 evaluation for the trained large alternating refiner."""

from __future__ import annotations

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


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loading.large_graph_structural import LargeGraphDynamicsDataset  # noqa: E402
from data_loading.structural import DYNAMICS_FIELDS  # noqa: E402
from modeling.dense_gin_dynamics import SharedDynamicsTCN, dynamics_prediction_loss  # noqa: E402
from modeling.large_alternating_refinement import (  # noqa: E402
    FrozenMultiscaleKernelInitializer,
    SharedLargeGraphRefiner,
    SharedOneLayerGCN,
)


SEED = 30042
DATA_ROOT = PROJECT_ROOT / "data_generation/data_generation/data/v3_large_source"
CHECKPOINT = PROJECT_ROOT / "runs/large_alternating_refinement_degree_calibrated_feedback/best_dynamics.pt"
INITIALIZATION_CACHE_ROOT = PROJECT_ROOT / "runs/large_alternating_refinement/initialization_cache"
DEVICE = "cuda:3"
INITIALIZER_OBSERVATION_BUDGET = 1000
DYNAMICS_OBSERVATION_BUDGET = 1000
SCALES = (10, 15, 20)
TEST_CONFIGS = (
    {
        "name": "N500",
        "split": "test_iid",
        "source_num_nodes_filter": 500,
        "output_dir": PROJECT_ROOT / "runs/large_alternating_refinement_degree_calibrated_feedback/test_iid",
    },
    {
        "name": "N100",
        "split": "test_n100",
        "source_num_nodes_filter": 100,
        "output_dir": PROJECT_ROOT / "runs/large_alternating_refinement_degree_calibrated_feedback/test_n100",
    },
)

KERNEL_CHECKPOINT = PROJECT_ROOT / "runs/v4_supervised_structural_obs1000_mean/best.pt"
KERNEL_MODEL_VERSION = "v4_node_time_mean_obs1000"
WINDOW_BATCH_SIZES = {10: 48, 15: 40, 20: 28}
SELECTED_SUPPORT_ROLLOUTS = 100
NUM_STEPS_PER_ROLLOUT = 10
THRESHOLD_SOURCE = "validation_macro_refined_best_threshold"
METRIC_FIELDS = (
    "average_precision",
    "pr_auc",
    "roc_auc",
    "f1",
    "jaccard",
    "true_density",
    "predicted_density",
)
PER_SAMPLE_FIELDS = (
    "sample_index",
    "relative_path",
    "dynamics",
    "source_num_nodes",
    "num_nodes",
    "graph_family",
    "dynamics_loss",
    "alpha",
    "delta_log_degree",
    "degree_scale",
    "initial_mean_soft_degree",
    "target_mean_soft_degree",
    "refined_mean_soft_degree",
    "calibration_bias",
    "selected_threshold",
    "threshold_source",
    *(f"initial_{field}" for field in METRIC_FIELDS),
    *(f"refined_{field}" for field in METRIC_FIELDS),
)


def _set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def _cache_path(dataset: LargeGraphDynamicsDataset, sample_index: int) -> Path:
    relative_path, _, _, _, dynamics = dataset.samples[sample_index]
    return INITIALIZATION_CACHE_ROOT / Path(relative_path).with_suffix("") / f"{dynamics}.pt"


def _cache_metadata(dataset: LargeGraphDynamicsDataset, sample_index: int) -> dict[str, Any]:
    relative_path, num_nodes, source_num_nodes, _, dynamics = dataset.samples[sample_index]
    return {
        "relative_path": relative_path,
        "dynamics": dynamics,
        "source_num_nodes": source_num_nodes,
        "num_nodes": num_nodes,
        "initializer_trajectory_pool": "support",
        "initializer_observation_budget": INITIALIZER_OBSERVATION_BUDGET,
        "selected_support_rollouts": SELECTED_SUPPORT_ROLLOUTS,
        "num_steps_per_rollout": NUM_STEPS_PER_ROLLOUT,
        "kernel_checkpoint": str(KERNEL_CHECKPOINT.resolve()),
        "kernel_model_version": KERNEL_MODEL_VERSION,
        "kernel_scales": list(SCALES),
    }


def _load_cache(dataset: LargeGraphDynamicsDataset, sample_index: int) -> dict[str, torch.Tensor]:
    path = _cache_path(dataset, sample_index)
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        expected = _cache_metadata(dataset, sample_index)
        if not isinstance(loaded, dict):
            raise ValueError
        if any(loaded.get(key) != value for key, value in expected.items()):
            raise ValueError
        shape = (expected["num_nodes"], expected["num_nodes"])
        tensor_fields = ("z10", "z15", "z20", "lagged_correlation", "initial_logits")
        if any(
            not isinstance(loaded.get(key), torch.Tensor)
            or tuple(loaded[key].shape) != shape
            for key in tensor_fields
        ):
            raise ValueError
    except Exception as error:
        raise RuntimeError(
            f"Existing {dataset.split} initializer cache is incompatible with the current "
            "experiment. Delete only runs/large_alternating_refinement/"
            f"initialization_cache/{dataset.split} and run again."
        ) from error
    return {key: loaded[key] for key in tensor_fields}


def _get_initialization(
    dataset: LargeGraphDynamicsDataset,
    sample_index: int,
    sample: dict[str, Any],
    initializer: FrozenMultiscaleKernelInitializer,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    path = _cache_path(dataset, sample_index)
    if path.exists():
        return _load_cache(dataset, sample_index)

    initialized = initializer(sample["support_x"].to(device), WINDOW_BATCH_SIZES)
    values = {
        "z10": initialized["scale_logits"][10].detach().cpu(),
        "z15": initialized["scale_logits"][15].detach().cpu(),
        "z20": initialized["scale_logits"][20].detach().cpu(),
        "lagged_correlation": initialized["lagged_correlation"].detach().cpu(),
        "initial_logits": initialized["initial_logits"].detach().cpu(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**_cache_metadata(dataset, sample_index), **values}, path)
    return values


def _structural_metrics(
    scores_tensor: torch.Tensor,
    adjacency: torch.Tensor,
    threshold: float,
) -> dict[str, float | None]:
    num_nodes = int(adjacency.shape[0])
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    labels = adjacency[upper[0], upper[1]].detach().cpu().numpy()
    scores = scores_tensor[upper[0], upper[1]].detach().cpu().numpy()
    predictions = (scores >= threshold).astype(np.float32)
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "pr_auc": float(auc(recall[::-1], precision[::-1])),
        "roc_auc": float(roc_auc_score(labels, scores)) if np.unique(labels).size == 2 else None,
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "jaccard": float(jaccard_score(labels, predictions, zero_division=0)),
        "true_density": float(labels.mean()),
        "predicted_density": float(predictions.mean()),
    }


def _mean_metrics(rows: list[dict[str, Any]], prefix: str) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for field in METRIC_FIELDS:
        values = [row[f"{prefix}_{field}"] for row in rows if row[f"{prefix}_{field}"] is not None]
        result[field] = float(np.mean(values)) if values else None
    return result


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "sample_count": len(rows),
        "dynamics_loss": float(np.mean([row["dynamics_loss"] for row in rows])),
        "mean_alpha": float(np.mean([row["alpha"] for row in rows])),
        "std_alpha": float(np.std([row["alpha"] for row in rows])),
        "mean_delta_log_degree": float(np.mean([row["delta_log_degree"] for row in rows])),
        "std_delta_log_degree": float(np.std([row["delta_log_degree"] for row in rows])),
        "mean_degree_scale": float(np.mean([row["degree_scale"] for row in rows])),
        "std_degree_scale": float(np.std([row["degree_scale"] for row in rows])),
        "mean_initial_soft_degree": float(np.mean([row["initial_mean_soft_degree"] for row in rows])),
        "std_initial_soft_degree": float(np.std([row["initial_mean_soft_degree"] for row in rows])),
        "mean_target_soft_degree": float(np.mean([row["target_mean_soft_degree"] for row in rows])),
        "std_target_soft_degree": float(np.std([row["target_mean_soft_degree"] for row in rows])),
        "mean_refined_soft_degree": float(np.mean([row["refined_mean_soft_degree"] for row in rows])),
        "std_refined_soft_degree": float(np.std([row["refined_mean_soft_degree"] for row in rows])),
        "mean_calibration_bias": float(np.mean([row["calibration_bias"] for row in rows])),
        "std_calibration_bias": float(np.std([row["calibration_bias"] for row in rows])),
        "initial": _mean_metrics(rows, "initial"),
        "refined": _mean_metrics(rows, "refined"),
    }


def _grouped(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row[field]), []).append(row)
    return {name: _summary(group) for name, group in groups.items()}


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def evaluate_test_config(
    test_config: dict[str, Any],
    checkpoint: dict[str, Any],
    refiner: SharedLargeGraphRefiner,
    dynamics_tcn: SharedDynamicsTCN,
    one_layer_gcn: SharedOneLayerGCN,
    initializer: FrozenMultiscaleKernelInitializer,
    device: torch.device,
    selected_threshold: float,
) -> dict[str, Any]:
    name = test_config["name"]
    split = test_config["split"]
    source_num_nodes_filter = test_config["source_num_nodes_filter"]
    output_dir = test_config["output_dir"]
    print(f"===== Source N={source_num_nodes_filter} =====")

    dataset = LargeGraphDynamicsDataset(
        split=split,
        data_root=DATA_ROOT,
        observation_budget=INITIALIZER_OBSERVATION_BUDGET,
        query_observation_budget=DYNAMICS_OBSERVATION_BUDGET,
        randomize_rollouts=False,
        sampling_seed=SEED,
        include_adjacency=True,
        source_num_nodes_filter=source_num_nodes_filter,
    )
    if dataset.selected_support_rollouts != SELECTED_SUPPORT_ROLLOUTS:
        raise ValueError("initializer requires exactly 100 support rollouts")
    if dataset.selected_query_rollouts != SELECTED_SUPPORT_ROLLOUTS:
        raise ValueError("dynamics evaluation requires exactly 100 query rollouts")
    if dataset.num_steps_per_rollout != NUM_STEPS_PER_ROLLOUT:
        raise ValueError("current experiment requires 10 transitions per rollout")

    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for sample_index in tqdm(range(len(dataset)), desc=f"Test {name}", ncols=120):
            sample = dataset[sample_index]
            cached = _get_initialization(dataset, sample_index, sample, initializer, device)
            values = {key: value.to(device) for key, value in cached.items()}

            initial_adjacency = torch.sigmoid(values["initial_logits"])
            initial_adjacency.fill_diagonal_(0.0)
            refined_output = refiner(
                values["z10"],
                values["z15"],
                values["z20"],
                values["lagged_correlation"],
            )
            refined_adjacency = refined_output["adjacency"]
            alpha = float(refined_output["alpha"].item())
            delta_log_degree = float(refined_output["delta_log_degree"].item())
            degree_scale = float(refined_output["degree_scale"].item())
            initial_mean_soft_degree = float(refined_output["initial_mean_soft_degree"].item())
            target_mean_soft_degree = float(refined_output["target_mean_soft_degree"].item())
            refined_mean_soft_degree = float(refined_output["refined_mean_soft_degree"].item())
            calibration_bias = float(refined_output["calibration_bias"].item())
            query_x = sample["query_x"].to(device)
            temporal_hidden = dynamics_tcn(query_x)
            dynamics_logits = one_layer_gcn(temporal_hidden, refined_adjacency)
            dynamics_loss = dynamics_prediction_loss(dynamics_logits, query_x)
            truth = sample["adjacency"].to(device)
            initial_metrics = _structural_metrics(initial_adjacency, truth, selected_threshold)
            refined_metrics = _structural_metrics(refined_adjacency, truth, selected_threshold)

            rows.append(
                {
                    "sample_index": sample["sample_index"],
                    "relative_path": sample["relative_path"],
                    "dynamics": sample["dynamics"],
                    "source_num_nodes": sample["source_num_nodes"],
                    "num_nodes": sample["num_nodes"],
                    "graph_family": sample["graph_family"],
                    "dynamics_loss": float(dynamics_loss.item()),
                    "alpha": alpha,
                    "delta_log_degree": delta_log_degree,
                    "degree_scale": degree_scale,
                    "initial_mean_soft_degree": initial_mean_soft_degree,
                    "target_mean_soft_degree": target_mean_soft_degree,
                    "refined_mean_soft_degree": refined_mean_soft_degree,
                    "calibration_bias": calibration_bias,
                    "selected_threshold": selected_threshold,
                    "threshold_source": THRESHOLD_SOURCE,
                    **{f"initial_{key}": value for key, value in initial_metrics.items()},
                    **{f"refined_{key}": value for key, value in refined_metrics.items()},
                }
            )

    overall = _summary(rows)
    by_dynamics = _grouped(rows, "dynamics")
    summary = {
        "checkpoint": str(CHECKPOINT.resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "split": split,
        "sample_count": len(rows),
        "source_num_nodes_filter": source_num_nodes_filter,
        "selected_threshold": selected_threshold,
        "threshold_source": THRESHOLD_SOURCE,
        "macro_initial": overall["initial"],
        "macro_refined": overall["refined"],
        "macro_dynamics_loss": overall["dynamics_loss"],
        "mean_alpha": overall["mean_alpha"],
        "std_alpha": overall["std_alpha"],
        "mean_delta_log_degree": overall["mean_delta_log_degree"],
        "std_delta_log_degree": overall["std_delta_log_degree"],
        "mean_degree_scale": overall["mean_degree_scale"],
        "std_degree_scale": overall["std_degree_scale"],
        "mean_initial_soft_degree": overall["mean_initial_soft_degree"],
        "std_initial_soft_degree": overall["std_initial_soft_degree"],
        "mean_target_soft_degree": overall["mean_target_soft_degree"],
        "std_target_soft_degree": overall["std_target_soft_degree"],
        "mean_refined_soft_degree": overall["mean_refined_soft_degree"],
        "std_refined_soft_degree": overall["std_refined_soft_degree"],
        "mean_calibration_bias": overall["mean_calibration_bias"],
        "std_calibration_bias": overall["std_calibration_bias"],
        "by_dynamics": by_dynamics,
        "by_graph_family": _grouped(rows, "graph_family"),
    }
    output_configuration = {
        "seed": SEED,
        "data_root": str(DATA_ROOT.resolve()),
        "checkpoint": str(CHECKPOINT.resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "initialization_cache_root": str(INITIALIZATION_CACHE_ROOT.resolve()),
        "kernel_checkpoint": str(KERNEL_CHECKPOINT.resolve()),
        "kernel_model_version": KERNEL_MODEL_VERSION,
        "kernel_scales": list(SCALES),
        "window_batch_sizes": {str(scale): size for scale, size in WINDOW_BATCH_SIZES.items()},
        "output_dir": str(output_dir.resolve()),
        "split": split,
        "device": DEVICE,
        "source_num_nodes_filter": source_num_nodes_filter,
        "initializer_observation_budget": INITIALIZER_OBSERVATION_BUDGET,
        "dynamics_observation_budget": DYNAMICS_OBSERVATION_BUDGET,
        "initializer_trajectory_pool": "support",
        "dynamics_trajectory_pool": "query",
        "support_query_disjoint": True,
        "selected_threshold": selected_threshold,
        "threshold_source": THRESHOLD_SOURCE,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "config.json", output_configuration)
    with (output_dir / "per_sample.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PER_SAMPLE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    _write_json(output_dir / "summary.json", summary)

    print(f"Test {name} completed")
    print(f"Samples = {summary['sample_count']}")
    print(f"Validation-selected threshold = {selected_threshold:.6f}")
    print(f"Initial Macro AP = {summary['macro_initial']['average_precision']:.6f}")
    print(f"Refined Macro AP = {summary['macro_refined']['average_precision']:.6f}")
    print(f"Initial Macro PR-AUC = {summary['macro_initial']['pr_auc']:.6f}")
    print(f"Refined Macro PR-AUC = {summary['macro_refined']['pr_auc']:.6f}")
    print(f"Initial Macro ROC-AUC = {summary['macro_initial']['roc_auc']:.6f}")
    print(f"Refined Macro ROC-AUC = {summary['macro_refined']['roc_auc']:.6f}")
    print(f"Initial Macro F1 = {summary['macro_initial']['f1']:.6f}")
    print(f"Refined Macro F1 = {summary['macro_refined']['f1']:.6f}")
    print(f"Mean alpha = {summary['mean_alpha']:.6f}")
    print(f"Mean initial soft degree = {summary['mean_initial_soft_degree']:.6f}")
    print(f"Mean target soft degree = {summary['mean_target_soft_degree']:.6f}")
    print(f"Mean refined soft degree = {summary['mean_refined_soft_degree']:.6f}")
    print(f"Mean degree scale = {summary['mean_degree_scale']:.6f}")
    print(f"Mean calibration bias = {summary['mean_calibration_bias']:.6f}")
    titles = {"threshold": "Threshold", "voter": "Voter", "sis": "SIS", "ising": "Ising"}
    for dynamics in DYNAMICS_FIELDS:
        group = by_dynamics[dynamics]
        print(
            f"{titles[dynamics]} | "
            f"Initial AP={group['initial']['average_precision']:.6f} | "
            f"Refined AP={group['refined']['average_precision']:.6f} | "
            f"Initial density={group['initial']['predicted_density']:.6f} | "
            f"Refined density={group['refined']['predicted_density']:.6f} | "
            f"alpha={group['mean_alpha']:.6f} | degree_scale={group['mean_degree_scale']:.6f} | "
            f"bias={group['mean_calibration_bias']:.6f}"
        )
    return summary


def main() -> None:
    _set_seed()
    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    for key in (
        "shared_refiner_state_dict",
        "dynamics_tcn_state_dict",
        "one_layer_gcn_state_dict",
        "configuration",
        "validation",
    ):
        if key not in checkpoint:
            raise KeyError(f"current dynamics checkpoint is missing required key: {key}")
    try:
        SELECTED_THRESHOLD = float(
            checkpoint["validation"]["macro_mean"]["refined"]["best_threshold"]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(
            "best_dynamics.pt does not contain validation.macro_mean.refined.best_threshold"
        ) from error

    configuration = checkpoint["configuration"]
    refiner = SharedLargeGraphRefiner(**configuration["refiner_config"]).to(device)
    dynamics_tcn = SharedDynamicsTCN(**configuration["dynamics_tcn_config"]).to(device)
    one_layer_gcn = SharedOneLayerGCN(**configuration["gcn_config"]).to(device)
    refiner.load_state_dict(checkpoint["shared_refiner_state_dict"], strict=True)
    dynamics_tcn.load_state_dict(checkpoint["dynamics_tcn_state_dict"], strict=True)
    one_layer_gcn.load_state_dict(checkpoint["one_layer_gcn_state_dict"], strict=True)
    refiner.eval()
    dynamics_tcn.eval()
    one_layer_gcn.eval()

    kernel_checkpoint = torch.load(KERNEL_CHECKPOINT, map_location="cpu", weights_only=False)
    if kernel_checkpoint.get("model_version") != KERNEL_MODEL_VERSION:
        raise ValueError(f"initializer checkpoint model_version must be {KERNEL_MODEL_VERSION!r}")
    initializer = FrozenMultiscaleKernelInitializer(
        dict(kernel_checkpoint["model_config"]),
        kernel_checkpoint["model_state_dict"],
        scales=SCALES,
    ).to(device)
    initializer.eval()

    summaries: dict[str, dict[str, Any]] = {}
    for test_config in TEST_CONFIGS:
        summaries[test_config["name"]] = evaluate_test_config(
            test_config,
            checkpoint,
            refiner,
            dynamics_tcn,
            one_layer_gcn,
            initializer,
            device,
            SELECTED_THRESHOLD,
        )

    for name in ("N500", "N100"):
        summary = summaries[name]
        print(
            f"{name} | "
            f"Initial AP={summary['macro_initial']['average_precision']:.6f} | "
            f"Refined AP={summary['macro_refined']['average_precision']:.6f} | "
            f"Initial F1={summary['macro_initial']['f1']:.6f} | "
            f"Refined F1={summary['macro_refined']['f1']:.6f} | "
            f"k0={summary['mean_initial_soft_degree']:.6f} | "
            f"target_k={summary['mean_target_soft_degree']:.6f} | "
            f"refined_k={summary['mean_refined_soft_degree']:.6f} | "
            f"degree_scale={summary['mean_degree_scale']:.6f} | "
            f"bias={summary['mean_calibration_bias']:.6f}"
        )

if __name__ == "__main__":
    main()
