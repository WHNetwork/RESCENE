"""Train a shared pairwise graph refiner with alternating dynamics updates."""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import auc, average_precision_score, f1_score, jaccard_score, precision_recall_curve, roc_auc_score
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loading.large_graph_structural import LargeGraphDynamicsDataset  # noqa: E402
from data_loading.structural import DYNAMICS_FIELDS  # noqa: E402
from modeling.dense_gin_dynamics import dynamics_prediction_loss  # noqa: E402
from modeling.liquid_graph_dynamics import SharedDynamicsCfC  # noqa: E402
from modeling.large_alternating_refinement import FrozenMultiscaleKernelInitializer, SharedLargeGraphRefiner, \
    SharedOneLayerGCN, WINDOW_BATCH_SIZES  # noqa: E402

SEED = 42
DATA_ROOT = PROJECT_ROOT / "data_generation/data_generation/data/v3_large_source"
KERNEL_CHECKPOINT = PROJECT_ROOT / "runs/v4_supervised_structural_obs1000_mean/best.pt"
OUTPUT_DIR = PROJECT_ROOT / "runs/large_alternating_refinement_degree_calibrated_feedback_cfc_gcn"
INITIALIZATION_CACHE_ROOT = PROJECT_ROOT / "runs/large_alternating_refinement/initialization_cache"
DEVICE = "cuda:3"
SCALES = (10, 15, 20)
SOURCE_NUM_NODES_FILTER = 500
INITIALIZER_OBSERVATION_BUDGET = 1000
DYNAMICS_OBSERVATION_BUDGET = 1000
SELECTED_ROLLOUTS = 100
NUM_STEPS_PER_ROLLOUT = 10
WARMUP_STEPS = 400
CYCLES = 40
REFINER_STEPS = 50
DYNAMICS_STEPS = 50
LR_REFINER = 1.0e-3
LR_DYNAMICS = 1.0e-3
WEIGHT_DECAY = 1.0e-4
THRESHOLD_CANDIDATES = tuple(np.linspace(0.05, 0.95, 19).tolist())
CFC_CONFIG = {"input_dim": 1, "hidden_dim": 128}
DENSE_GCN_CONFIG = {"hidden_dim": 128}
REFINER_CONFIG = {"pair_hidden_dim": 64, "head_hidden_dim": 128, "dropout": 0.0}
VALIDATION_HISTORY_FIELDS = (
    "validation_dynamics_loss", "validation_next_step_accuracy",
    "validation_mean_alpha", "validation_mean_degree_scale",
    "validation_mean_initial_soft_degree", "validation_mean_target_soft_degree",
    "validation_mean_refined_soft_degree", "validation_mean_calibration_bias",
    "validation_initial_average_precision", "validation_refined_average_precision",
    "validation_initial_roc_auc", "validation_refined_roc_auc", "validation_initial_pr_auc",
    "validation_refined_pr_auc",
    "validation_initial_best_f1", "validation_refined_best_f1", "validation_initial_best_jaccard",
    "validation_refined_best_jaccard",
)
HISTORY_FIELDS = ["epoch", "visited_samples", "dynamics_steps", "refiner_steps", "mean_dynamics_phase_loss",
                  "mean_refiner_phase_loss", *VALIDATION_HISTORY_FIELDS]


def _set_seed(seed: int) -> None:
    random.seed(seed);
    np.random.seed(seed);
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def _set_trainable(module: torch.nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)
        if not enabled: parameter.grad = None


def _structural_metrics(soft_adjacency: torch.Tensor, adjacency: torch.Tensor) -> dict[str, float | None]:
    n = int(adjacency.shape[0]);
    upper = torch.triu_indices(n, n, offset=1)
    labels = adjacency[upper[0], upper[1]].detach().cpu().numpy()
    scores = soft_adjacency[upper[0], upper[1]].detach().cpu().numpy()
    precision, recall, _ = precision_recall_curve(labels, scores)
    candidates = [(t, float(f1_score(labels, (scores >= t).astype(np.float32), zero_division=0)),
                   float(jaccard_score(labels, (scores >= t).astype(np.float32), zero_division=0))) for t in
                  THRESHOLD_CANDIDATES]
    threshold, best_f1, best_jaccard = max(candidates, key=lambda value: (value[1], value[2], value[0]))
    return {"average_precision": float(average_precision_score(labels, scores)),
            "roc_auc": float(roc_auc_score(labels, scores)) if np.unique(labels).size == 2 else None,
            "pr_auc": float(auc(recall[::-1], precision[::-1])), "best_f1": best_f1, "best_jaccard": best_jaccard,
            "best_threshold": float(threshold), "true_density": float(labels.mean()),
            "predicted_density": float((scores >= threshold).astype(np.float32).mean())}


def _filter_sample_indices(dataset: LargeGraphDynamicsDataset, dynamics: str) -> list[int]:
    return [index for index, record in enumerate(dataset.samples) if record[4] == dynamics]


def _next_training_sample(dataset: LargeGraphDynamicsDataset, sample_index: int, sampling_epoch: int,
                          device: torch.device) -> tuple[torch.Tensor, int]:
    return dataset[sample_index]["query_x"].to(device), sampling_epoch + 1


def _cached_tensors(initialization: dict[str, Any]) -> dict[str, torch.Tensor]:
    scales = initialization["scale_logits"]
    return {"z10": scales[10].detach().cpu().clone(), "z15": scales[15].detach().cpu().clone(),
            "z20": scales[20].detach().cpu().clone(),
            "lagged_correlation": initialization["lagged_correlation"].detach().cpu().clone(),
            "initial_logits": initialization["initial_logits"].detach().cpu().clone()}


def _cache_path(cache_root: Path, dataset: LargeGraphDynamicsDataset, sample_index: int) -> Path:
    relative_path, _, _, _, dynamics = dataset.samples[sample_index]
    relative = Path(relative_path)
    return cache_root / relative.with_suffix("") / f"{dynamics}.pt"


def _cache_metadata(dataset: LargeGraphDynamicsDataset, sample_index: int) -> dict[str, Any]:
    relative_path, num_nodes, source_num_nodes, _, dynamics = dataset.samples[sample_index]
    return {"relative_path": relative_path, "dynamics": dynamics,
            "source_num_nodes": source_num_nodes, "num_nodes": num_nodes,
            "initializer_trajectory_pool": "support",
            "initializer_observation_budget": INITIALIZER_OBSERVATION_BUDGET,
            "selected_support_rollouts": SELECTED_ROLLOUTS,
            "num_steps_per_rollout": NUM_STEPS_PER_ROLLOUT}


def _load_initialization(dataset: LargeGraphDynamicsDataset, sample_index: int,
                         cache_root: Path) -> dict[str, torch.Tensor]:
    path = _cache_path(cache_root, dataset, sample_index)
    if not path.is_file():
        raise FileNotFoundError(f"initializer cache is missing: {path}")
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(loaded, dict):
        raise ValueError(f"initializer cache must contain a dictionary: {path}")
    expected_metadata = _cache_metadata(dataset, sample_index)
    for key, expected in expected_metadata.items():
        if key not in loaded or loaded[key] != expected:
            raise ValueError(f"initializer cache metadata mismatch for {key}: {path}")
    num_nodes = expected_metadata["num_nodes"]
    tensor_fields = ("z10", "z15", "z20", "lagged_correlation", "initial_logits")
    for key in tensor_fields:
        value = loaded.get(key)
        if not isinstance(value, torch.Tensor) or value.shape != (num_nodes, num_nodes):
            raise ValueError(f"initializer cache tensor {key} has an invalid shape: {path}")
    return {key: loaded[key].detach().cpu() for key in tensor_fields}


def _precompute_initialization_cache(*, dataset: LargeGraphDynamicsDataset,
                                     initializer: FrozenMultiscaleKernelInitializer,
                                     cache_root: Path, device: torch.device,
                                     description: str) -> tuple[int, int]:
    generated_count = 0
    reused_count = 0
    progress = tqdm(range(len(dataset)), desc=description, ncols=120, dynamic_ncols=False, ascii=True, leave=True)
    for sample_index in progress:
        path = _cache_path(cache_root, dataset, sample_index)
        if path.exists():
            _load_initialization(dataset, sample_index, cache_root)
            _, num_nodes, _, _, dynamics = dataset.samples[sample_index]
            reused_count += 1
            progress.set_postfix(dynamics=dynamics, N=num_nodes, cache="cached")
            continue
        sample = dataset[sample_index]
        initialization = initializer(sample["support_x"].to(device), WINDOW_BATCH_SIZES)
        tensors = _cached_tensors(initialization)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({**_cache_metadata(dataset, sample_index), **tensors}, path)
        generated_count += 1
        progress.set_postfix(dynamics=sample["dynamics"], N=sample["num_nodes"], cache="generated")
    return generated_count, reused_count


def _validate_initialization_cache(dataset: LargeGraphDynamicsDataset, cache_root: Path) -> None:
    for sample_index in range(len(dataset)):
        _load_initialization(dataset, sample_index, cache_root)


def _to_device_initialization(
        values: dict[str, torch.Tensor],
        device: torch.device,
) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in values.items()}


def _refine(refiner: SharedLargeGraphRefiner, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return refiner(values["z10"], values["z15"], values["z20"], values["lagged_correlation"])


def next_step_accuracy(
        prediction_logits: torch.Tensor,
        query_x: torch.Tensor,
) -> torch.Tensor:
    target = query_x[:, :, 1:, 0].permute(0, 2, 1)
    prediction = torch.sigmoid(prediction_logits) >= 0.5
    return (prediction == (target >= 0.5)).float().mean()


def warmup_dynamics_predictor(
        refiner: SharedLargeGraphRefiner,
        temporal_encoder: SharedDynamicsCfC,
        gcn: SharedOneLayerGCN,
        dataset: LargeGraphDynamicsDataset,
        sample_indices: list[int],
        cache_root: Path,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        steps: int,
        sampling_epoch: int,
) -> tuple[float, int]:
    _set_trainable(refiner, False)
    _set_trainable(temporal_encoder, True)
    _set_trainable(gcn, True)
    refiner.eval()
    temporal_encoder.train()
    gcn.train()
    losses = []
    progress = tqdm(
        range(steps),
        desc="Dynamics warm-up",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=True,
    )
    for _ in progress:
        index = random.choice(sample_indices)
        cached_values = _load_initialization(dataset, index, cache_root)
        values = _to_device_initialization(cached_values, device)
        query_x, sampling_epoch = _next_training_sample(
            dataset, index, sampling_epoch, device
        )
        optimizer.zero_grad(set_to_none=True)
        adjacency = torch.sigmoid(values["initial_logits"])
        adjacency = adjacency.masked_fill(
            torch.eye(
                int(adjacency.shape[0]),
                dtype=torch.bool,
                device=adjacency.device,
            ),
            0.0,
        )
        temporal_hidden = temporal_encoder(query_x)
        prediction_logits = gcn(temporal_hidden, adjacency)
        loss = dynamics_prediction_loss(prediction_logits, query_x)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        progress.set_postfix(loss=f"{loss.item():.4f}")
    return float(np.mean(losses)), sampling_epoch


def train_dynamics_phase(refiner: SharedLargeGraphRefiner, temporal_encoder: SharedDynamicsCfC, gcn: SharedOneLayerGCN,
                         dataset: LargeGraphDynamicsDataset, sample_indices: list[int],
                         cache_root: Path, optimizer: torch.optim.Optimizer,
                         device: torch.device, steps: int, sampling_epoch: int) -> tuple[
    float, int]:
    _set_trainable(refiner, False);
    _set_trainable(temporal_encoder, True);
    _set_trainable(gcn, True)
    refiner.eval();
    temporal_encoder.train();
    gcn.train();
    losses = []
    progress = tqdm(range(steps), desc="Dynamics phase", ncols=120, dynamic_ncols=False, ascii=True, leave=True)
    for _ in progress:
        index = random.choice(sample_indices)
        values = _to_device_initialization(
            _load_initialization(dataset, index, cache_root),
            device,
        )
        query_x, sampling_epoch = _next_training_sample(dataset, index, sampling_epoch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            adjacency = _refine(refiner, values)["adjacency"]
        temporal_hidden = temporal_encoder(query_x)
        prediction_logits = gcn(temporal_hidden, adjacency)
        loss = dynamics_prediction_loss(prediction_logits, query_x)
        loss.backward();
        optimizer.step();
        losses.append(float(loss.item()));
        progress.set_postfix(loss=f"{loss.item():.4f}")
    return float(np.mean(losses)), sampling_epoch


def train_refiner_phase(refiner: SharedLargeGraphRefiner, temporal_encoder: SharedDynamicsCfC, gcn: SharedOneLayerGCN,
                        dataset: LargeGraphDynamicsDataset, sample_indices: list[int],
                        cache_root: Path, optimizer: torch.optim.Optimizer,
                        device: torch.device, steps: int, sampling_epoch: int) -> tuple[
    float, int]:
    _set_trainable(refiner, True);
    _set_trainable(temporal_encoder, False);
    _set_trainable(gcn, False)
    refiner.train();
    temporal_encoder.eval();
    gcn.eval();
    losses = []
    progress = tqdm(range(steps), desc="Refiner phase", ncols=120, dynamic_ncols=False, ascii=True, leave=True)
    for _ in progress:
        index = random.choice(sample_indices)
        values = _to_device_initialization(
            _load_initialization(dataset, index, cache_root),
            device,
        )
        query_x, sampling_epoch = _next_training_sample(dataset, index, sampling_epoch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            temporal_hidden = temporal_encoder(query_x)
        refined_output = _refine(refiner, values)
        prediction_logits = gcn(
            temporal_hidden,
            refined_output["adjacency"],
        )
        loss = dynamics_prediction_loss(prediction_logits, query_x)
        loss.backward();
        optimizer.step();
        losses.append(float(loss.item()));
        progress.set_postfix(loss=f"{loss.item():.4f}")
    return float(np.mean(losses)), sampling_epoch


def evaluate(refiner: SharedLargeGraphRefiner, temporal_encoder: SharedDynamicsCfC, gcn: SharedOneLayerGCN,
             values: dict[str, torch.Tensor], sample: dict[str, Any], device: torch.device) -> dict[str, Any]:
    values = _to_device_initialization(values, device)
    query_x, truth = sample["query_x"].to(device), sample["adjacency"].to(device)
    with torch.no_grad():
        initial = torch.sigmoid(values["initial_logits"]);
        initial.fill_diagonal_(0.0)
        refined_output = _refine(refiner, values)
        refined = refined_output["adjacency"]
        temporal_hidden = temporal_encoder(query_x)
        prediction_logits = gcn(temporal_hidden, refined)
        loss = dynamics_prediction_loss(prediction_logits, query_x)
        accuracy = next_step_accuracy(prediction_logits, query_x)
    return {"dynamics_loss": float(loss.item()),
            "next_step_accuracy": float(accuracy.item()),
            "alpha": float(refined_output["alpha"].item()),
            "delta_log_degree": float(refined_output["delta_log_degree"].item()),
            "degree_scale": float(refined_output["degree_scale"].item()),
            "initial_mean_soft_degree": float(refined_output["initial_mean_soft_degree"].item()),
            "target_mean_soft_degree": float(refined_output["target_mean_soft_degree"].item()),
            "refined_mean_soft_degree": float(refined_output["refined_mean_soft_degree"].item()),
            "calibration_bias": float(refined_output["calibration_bias"].item()),
            "initial": _structural_metrics(initial, truth),
            "refined": _structural_metrics(refined, truth)}


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    def average(key: str) -> dict[str, float | None]:
        fields = ("average_precision", "roc_auc", "pr_auc", "best_f1", "best_jaccard", "best_threshold", "true_density",
                  "predicted_density")
        return {field: float(np.mean(values)) if (
            values := [record[key][field] for record in records if record[key][field] is not None]) else None for field
                in fields}

    return {"sample_count": len(records),
            "dynamics_loss": float(np.mean([record["dynamics_loss"] for record in records])),
            "next_step_accuracy": float(np.mean([record["next_step_accuracy"] for record in records])),
            "mean_alpha": float(np.mean([record["alpha"] for record in records])),
            "std_alpha": float(np.std([record["alpha"] for record in records])),
            "mean_delta_log_degree": float(np.mean([record["delta_log_degree"] for record in records])),
            "std_delta_log_degree": float(np.std([record["delta_log_degree"] for record in records])),
            "mean_degree_scale": float(np.mean([record["degree_scale"] for record in records])),
            "std_degree_scale": float(np.std([record["degree_scale"] for record in records])),
            "mean_initial_soft_degree": float(np.mean([record["initial_mean_soft_degree"] for record in records])),
            "std_initial_soft_degree": float(np.std([record["initial_mean_soft_degree"] for record in records])),
            "mean_target_soft_degree": float(np.mean([record["target_mean_soft_degree"] for record in records])),
            "std_target_soft_degree": float(np.std([record["target_mean_soft_degree"] for record in records])),
            "mean_refined_soft_degree": float(np.mean([record["refined_mean_soft_degree"] for record in records])),
            "std_refined_soft_degree": float(np.std([record["refined_mean_soft_degree"] for record in records])),
            "mean_calibration_bias": float(np.mean([record["calibration_bias"] for record in records])),
            "std_calibration_bias": float(np.std([record["calibration_bias"] for record in records])),
            "initial": average("initial"), "refined": average("refined")}


def _initialization_baseline(dataset: LargeGraphDynamicsDataset,
                             cache_root: Path) -> dict[str, Any]:
    metric_fields = ("average_precision", "roc_auc", "pr_auc", "best_f1", "best_jaccard",
                     "best_threshold", "true_density", "predicted_density")
    per_dynamics: dict[str, dict[str, Any]] = {}
    for dynamics in DYNAMICS_FIELDS:
        records = []
        for index in _filter_sample_indices(dataset, dynamics):
            values = _load_initialization(dataset, index, cache_root)
            sample = dataset[index]
            initial = torch.sigmoid(values["initial_logits"])
            initial.fill_diagonal_(0.0)
            records.append(_structural_metrics(initial, sample["adjacency"]))
        if records:
            per_dynamics[dynamics] = {
                "sample_count": len(records),
                **{field: float(np.mean(values)) if (
                    values := [record[field] for record in records if record[field] is not None]) else None
                   for field in metric_fields},
            }
    if not per_dynamics:
        raise RuntimeError("validation dataset is empty")
    grouped = list(per_dynamics.values())
    macro_mean = {
        field: float(np.mean(values)) if (
            values := [record[field] for record in grouped if record[field] is not None]) else None
        for field in metric_fields
    }
    return {"per_dynamics": per_dynamics, "macro_mean": macro_mean}


def validate(*, refiner: SharedLargeGraphRefiner, temporal_encoder: SharedDynamicsCfC, gcn: SharedOneLayerGCN,
             dataset: LargeGraphDynamicsDataset, device: torch.device,
             cache_root: Path) -> dict[str, Any] | None:
    refiner.eval();
    temporal_encoder.eval();
    gcn.eval();
    per_dynamics: dict[str, dict[str, Any]] = {}
    all_records: list[dict[str, Any]] = []
    for dynamics in DYNAMICS_FIELDS:
        records = [evaluate(refiner, temporal_encoder, gcn,
                            _load_initialization(dataset, index, cache_root),
                            dataset[index], device) for index in
                   _filter_sample_indices(dataset, dynamics)]
        if records:
            per_dynamics[dynamics] = _aggregate(records)
            all_records.extend(records)
    if not per_dynamics: return None
    records = list(per_dynamics.values())

    def macro(kind: str) -> dict[str, float | None]:
        return {field: float(np.mean(values)) if (
            values := [record[kind][field] for record in records if record[kind][field] is not None]) else None for
                field in records[0][kind]}

    return {"per_dynamics": per_dynamics,
            "macro_mean": {"dynamics_loss": float(np.mean([record["dynamics_loss"] for record in records])),
                           "next_step_accuracy": float(np.mean([record["next_step_accuracy"] for record in records])),
                           "mean_alpha": float(np.mean([record["alpha"] for record in all_records])),
                           "std_alpha": float(np.std([record["alpha"] for record in all_records])),
                           "mean_delta_log_degree": float(np.mean([record["delta_log_degree"] for record in all_records])),
                           "std_delta_log_degree": float(np.std([record["delta_log_degree"] for record in all_records])),
                           "mean_degree_scale": float(np.mean([record["degree_scale"] for record in all_records])),
                           "std_degree_scale": float(np.std([record["degree_scale"] for record in all_records])),
                           "mean_initial_soft_degree": float(np.mean([record["initial_mean_soft_degree"] for record in all_records])),
                           "std_initial_soft_degree": float(np.std([record["initial_mean_soft_degree"] for record in all_records])),
                           "mean_target_soft_degree": float(np.mean([record["target_mean_soft_degree"] for record in all_records])),
                           "std_target_soft_degree": float(np.std([record["target_mean_soft_degree"] for record in all_records])),
                           "mean_refined_soft_degree": float(np.mean([record["refined_mean_soft_degree"] for record in all_records])),
                           "std_refined_soft_degree": float(np.std([record["refined_mean_soft_degree"] for record in all_records])),
                           "mean_calibration_bias": float(np.mean([record["calibration_bias"] for record in all_records])),
                           "std_calibration_bias": float(np.std([record["calibration_bias"] for record in all_records])),
                           "initial": macro("initial"), "refined": macro("refined")}}


def _checkpoint(*, epoch: int, refiner: SharedLargeGraphRefiner, temporal_encoder: SharedDynamicsCfC, gcn: SharedOneLayerGCN,
                optimizer_dynamics: torch.optim.Optimizer, optimizer_refiner: torch.optim.Optimizer,
                kernel_checkpoint: Path, warmup_dynamics_loss: float, dynamics_loss: float, refiner_loss: float,
                validation: dict[str, Any] | None, configuration: dict[str, Any]) -> dict[str, Any]:
    return {"model_version": "large_residual_degree_feedback_calibrated_cfc_gcn_dynamics_v4_kernel", "epoch": epoch,
            "shared_refiner_state_dict": refiner.state_dict(), "cfc_temporal_encoder_state_dict": temporal_encoder.state_dict(),
            "one_layer_gcn_state_dict": gcn.state_dict(),
            "optimizer_dynamics_state_dict": optimizer_dynamics.state_dict(),
            "optimizer_refiner_state_dict": optimizer_refiner.state_dict(),
            "kernel_checkpoint": str(kernel_checkpoint.resolve()), "warmup_dynamics_loss": warmup_dynamics_loss,
            "dynamics_loss": dynamics_loss, "refiner_loss": refiner_loss, "validation": validation,
            "dynamics_backbone": "shared_cfc_plus_one_layer_gcn",
            "temporal_encoder": "CfC", "graph_interaction": "SharedOneLayerGCN",
            "cfc_config": CFC_CONFIG, "prediction_task": "binary_next_step_prediction",
            "prediction_loss": "BCEWithLogits", "dynamics_labels_used_for_training": False,
            "configuration": configuration}


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle: json.dump(value, handle, indent=2, ensure_ascii=False,
                                                               allow_nan=False)


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS);
        writer.writeheader();
        writer.writerows(rows)


def _history_row(epoch: int, dynamics_steps: int, refiner_steps: int, dynamics_loss: float, refiner_loss: float,
                 validation: dict[str, Any] | None) -> dict[str, Any]:
    row: dict[str, Any] = {"epoch": epoch, "visited_samples": dynamics_steps + refiner_steps,
                           "dynamics_steps": dynamics_steps, "refiner_steps": refiner_steps,
                           "mean_dynamics_phase_loss": dynamics_loss, "mean_refiner_phase_loss": refiner_loss}
    macro_mean = validation["macro_mean"] if validation is not None else None
    if macro_mean is None:
        for field in VALIDATION_HISTORY_FIELDS: row[field] = ""
    else:
        row["validation_dynamics_loss"] = macro_mean["dynamics_loss"]
        row["validation_next_step_accuracy"] = macro_mean["next_step_accuracy"]
        row["validation_mean_alpha"] = macro_mean["mean_alpha"]
        row["validation_mean_degree_scale"] = macro_mean["mean_degree_scale"]
        row["validation_mean_initial_soft_degree"] = macro_mean["mean_initial_soft_degree"]
        row["validation_mean_target_soft_degree"] = macro_mean["mean_target_soft_degree"]
        row["validation_mean_refined_soft_degree"] = macro_mean["mean_refined_soft_degree"]
        row["validation_mean_calibration_bias"] = macro_mean["mean_calibration_bias"]
        for kind in ("initial", "refined"):
            for metric in ("average_precision", "roc_auc", "pr_auc", "best_f1", "best_jaccard"): row[
                f"validation_{kind}_{metric}"] = macro_mean[kind][metric]
    return row


def main() -> None:
    _set_seed(SEED);
    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available(): raise RuntimeError(
        "CUDA was requested but is unavailable")
    train = LargeGraphDynamicsDataset(
        "train", DATA_ROOT, observation_budget=INITIALIZER_OBSERVATION_BUDGET,
        query_observation_budget=DYNAMICS_OBSERVATION_BUDGET, randomize_rollouts=False,
        sampling_seed=SEED, include_adjacency=False,
        source_num_nodes_filter=SOURCE_NUM_NODES_FILTER,
    )
    validation_dataset = LargeGraphDynamicsDataset("validation", DATA_ROOT,
                                                   observation_budget=INITIALIZER_OBSERVATION_BUDGET,
                                                   query_observation_budget=DYNAMICS_OBSERVATION_BUDGET,
                                                   randomize_rollouts=False, sampling_seed=SEED,
                                                   include_adjacency=True,
                                                   source_num_nodes_filter=SOURCE_NUM_NODES_FILTER)
    for dataset in (train, validation_dataset):
        if dataset.num_steps_per_rollout != NUM_STEPS_PER_ROLLOUT:
            raise ValueError(f"initializer requires {NUM_STEPS_PER_ROLLOUT} transitions per rollout")
        if dataset.selected_support_rollouts != SELECTED_ROLLOUTS:
            raise ValueError(f"initializer requires exactly {SELECTED_ROLLOUTS} support rollouts")
        if dataset.selected_query_rollouts != SELECTED_ROLLOUTS:
            raise ValueError(f"dynamics prediction requires exactly {SELECTED_ROLLOUTS} query rollouts")
    train_indices = list(range(len(train.samples)))
    if len(train_indices) < 2: raise RuntimeError("training requires at least two samples")
    kernel_checkpoint = torch.load(KERNEL_CHECKPOINT, map_location="cpu", weights_only=False)
    for key in ("model_version", "model_config", "model_state_dict"):
        if key not in kernel_checkpoint: raise KeyError(f"kernel checkpoint is missing required key: {key}")
    if kernel_checkpoint["model_version"] != "v4_node_time_mean_obs1000": raise ValueError(
        "kernel checkpoint must use model_version 'v4_node_time_mean_obs1000'")
    output_dir = OUTPUT_DIR.resolve();
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_root = INITIALIZATION_CACHE_ROOT.resolve()
    if not cache_root.is_dir():
        raise FileNotFoundError(f"initializer cache is missing: {cache_root}")
    _validate_initialization_cache(train, cache_root)
    _validate_initialization_cache(validation_dataset, cache_root)
    train_generated_count = 0
    validation_generated_count = 0
    train_reused_count = len(train)
    validation_reused_count = len(validation_dataset)
    print(f"train cache generated count: {train_generated_count}")
    print(f"train cache reused count: {train_reused_count}")
    print(f"validation cache generated count: {validation_generated_count}")
    print(f"validation cache reused count: {validation_reused_count}")
    print(f"cache root: {cache_root}")
    print(f"initializer observation budget={INITIALIZER_OBSERVATION_BUDGET}")
    print(f"dynamics observation budget={DYNAMICS_OBSERVATION_BUDGET}")
    print(f"selected support rollouts={SELECTED_ROLLOUTS}")
    print(f"selected query rollouts={SELECTED_ROLLOUTS}")
    print(f"K10/K15/K20 window batch sizes={WINDOW_BATCH_SIZES}")
    print(f"kernel checkpoint: {KERNEL_CHECKPOINT.resolve()}")

    initialization_metrics = _initialization_baseline(validation_dataset, cache_root)
    _write_json(output_dir / "initialization_metrics.json", initialization_metrics)
    initial_macro = initialization_metrics["macro_mean"]
    print(
        "Initializer validation baseline | "
        f"macro AP={initial_macro['average_precision']:.6f} | "
        f"macro ROC-AUC={initial_macro['roc_auc']:.6f} | "
        f"macro PR-AUC={initial_macro['pr_auc']:.6f} | "
        f"macro best F1={initial_macro['best_f1']:.6f}"
    )
    print("Initialization cache complete. Starting dynamics warm-up.")
    refiner = SharedLargeGraphRefiner(**REFINER_CONFIG).to(device);
    temporal_encoder = SharedDynamicsCfC(**CFC_CONFIG).to(device);
    one_layer_gcn = SharedOneLayerGCN(**DENSE_GCN_CONFIG).to(device)
    optimizer_dynamics = torch.optim.AdamW(
        list(temporal_encoder.parameters())
        + list(one_layer_gcn.parameters()),
        lr=LR_DYNAMICS,
        weight_decay=WEIGHT_DECAY,
    )
    optimizer_refiner = torch.optim.AdamW(refiner.parameters(), lr=LR_REFINER, weight_decay=WEIGHT_DECAY)
    config = {"model_version": "large_residual_degree_feedback_calibrated_cfc_gcn_dynamics_v4_kernel",
              "data_root": str(DATA_ROOT.resolve()), "train_split": "train",
              "source_num_nodes_filter": SOURCE_NUM_NODES_FILTER,
              "train_sample_count": len(train_indices),
              "unique_train_graph_count": len({train.samples[index][0] for index in train_indices}),
              "validation_split": "validation", "kernel_checkpoint": str(KERNEL_CHECKPOINT.resolve()),
              "kernel_model_config": dict(kernel_checkpoint["model_config"]), "kernel_scales": list(SCALES),
              "kernels_frozen": True, "refiner_shared_across_graphs": True, "refiner_node_count_independent": True,
              "training_objective": "dynamics_bce_only", "dynamics_labels_used_for_training": False,
              "dynamics_backbone": "shared_cfc_plus_one_layer_gcn",
              "temporal_encoder": "CfC", "graph_interaction": "SharedOneLayerGCN",
              "prediction_task": "binary_next_step_prediction", "prediction_loss": "BCEWithLogits",
              "training_dynamics_mode": "mixed_blind", "validation_grouped_by_dynamics": True,
              "initializer_observation_budget": INITIALIZER_OBSERVATION_BUDGET,
              "dynamics_observation_budget": DYNAMICS_OBSERVATION_BUDGET,
              "initializer_trajectory_pool": "support", "dynamics_trajectory_pool": "query",
              "support_query_disjoint": True, "selected_support_rollouts": SELECTED_ROLLOUTS,
              "selected_query_rollouts": SELECTED_ROLLOUTS,
              "num_steps_per_rollout": NUM_STEPS_PER_ROLLOUT,
              "window_batch_sizes": {str(scale): size for scale, size in WINDOW_BATCH_SIZES.items()},
              "initialization_cache_root": str(cache_root), "initialization_cache_precomputed": True,
              "initialization_cache_generated_count": train_generated_count + validation_generated_count,
              "initialization_cache_reused_count": train_reused_count + validation_reused_count,
              "cycles": CYCLES, "warmup_steps": WARMUP_STEPS, "warmup_adjacency": "frozen_multiscale_initial",
              "alternating_order": "refiner_then_dynamics", "dynamics_steps": DYNAMICS_STEPS,
              "refiner_steps": REFINER_STEPS, "lr_dynamics": LR_DYNAMICS, "lr_refiner": LR_REFINER,
              "weight_decay": WEIGHT_DECAY, "cfc_config": CFC_CONFIG, "gcn_config": DENSE_GCN_CONFIG,
              "pair_encoder_dimensions": [4, 64, 64], "pair_head_dimensions": [256, 128, 1],
              "refiner_type": "residual_learned_mean_degree_feedback_calibration",
              "refiner_formula": "S=Z0+alpha*DeltaZ; target_k=k0*exp(delta_log_k); Zref=S+b(target_k)",
              "degree_calibration": "learned_relative_mean_soft_degree",
              "calibration_solver": "fixed_step_density_error_feedback",
              "calibration_steps": 32, "calibration_step_size": 4.0,
              "calibration_features": ["mean soft degree of A0", "std soft degree of A0", "A0 q50", "A0 q75",
                                       "A0 q90", "A0 q95", "mean(S_lag)", "std(S_lag)"],
              "alpha_initial": 0.1, "delta_log_degree_initial": 0.0,
              "refiner_config": REFINER_CONFIG, "seed": SEED, "device": str(device)}
    _write_json(output_dir / "config.json", config)
    history: list[dict[str, Any]] = [];
    best = float("inf");
    sampling_epoch = 0
    warmup_dynamics_loss, sampling_epoch = warmup_dynamics_predictor(
        refiner, temporal_encoder, one_layer_gcn, train, train_indices, cache_root,
        optimizer_dynamics, device, WARMUP_STEPS, sampling_epoch,
    )
    for epoch in range(1, CYCLES + 1):
        refiner_loss, sampling_epoch = train_refiner_phase(refiner, temporal_encoder, one_layer_gcn, train, train_indices, cache_root,
                                                           optimizer_refiner, device,
                                                           REFINER_STEPS, sampling_epoch)
        dynamics_loss, sampling_epoch = train_dynamics_phase(refiner, temporal_encoder, one_layer_gcn, train, train_indices, cache_root,
                                                             optimizer_dynamics, device, DYNAMICS_STEPS,
                                                             sampling_epoch)
        validation = validate(refiner=refiner, temporal_encoder=temporal_encoder, gcn=one_layer_gcn, dataset=validation_dataset,
                              device=device, cache_root=cache_root)
        history.append(
            _history_row(epoch, DYNAMICS_STEPS, REFINER_STEPS, dynamics_loss, refiner_loss, validation));
        _write_history(output_dir / "history.csv", history)
        checkpoint = _checkpoint(epoch=epoch, refiner=refiner, temporal_encoder=temporal_encoder, gcn=one_layer_gcn, optimizer_dynamics=optimizer_dynamics,
                                 optimizer_refiner=optimizer_refiner, kernel_checkpoint=KERNEL_CHECKPOINT,
                                 warmup_dynamics_loss=warmup_dynamics_loss, dynamics_loss=dynamics_loss,
                                 refiner_loss=refiner_loss, validation=validation, configuration=config)
        torch.save(checkpoint, output_dir / "last.pt")
        macro_mean = validation["macro_mean"] if validation is not None else None
        score = macro_mean["dynamics_loss"] if macro_mean is not None else dynamics_loss
        if score < best: best = score; torch.save(checkpoint, output_dir / "best_dynamics.pt")
        suffix = f" | val_macro_dynamics={macro_mean['dynamics_loss']:.6f}" if macro_mean is not None else ""
        print(
            f"Epoch {epoch:03d}/{CYCLES:03d} | dyn_steps={DYNAMICS_STEPS} | refiner_steps={REFINER_STEPS} | dyn_loss={dynamics_loss:.6f} | refiner_loss={refiner_loss:.6f}{suffix}")


if __name__ == "__main__": main()
