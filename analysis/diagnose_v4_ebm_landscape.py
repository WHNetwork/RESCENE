"""Offline diagnostics for the learned RESCENE v4 graph-EBM landscape."""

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
import wandb
from scipy.stats import rankdata
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.infer_v3_langevin_ebm import evaluate_sample  # noqa: E402
from inference.refine_v4_graph_ebm import (  # noqa: E402
    SameNodeCountBatchSampler,
    V4RefinementDataset,
    _collate_same_node_count,
    _symmetrize_zero_diagonal,
)
from modeling.v3_supervised_structural import (  # noqa: E402
    RESCENESupervisedStructuralModel,
)
from modeling.v4_graph_ebm import RESCENEGraphEBM  # noqa: E402


BATCH_SIZE = 4
NUM_WORKERS = 0
DIAGNOSTIC_SEED = 40042
DIAGNOSTIC_STEP_SIZE = 0.001
TRUE_LOGIT_MAGNITUDES = (0.5, 1.0, 2.0, 4.0, 8.0)
DENSITY_MATCHED_ALPHAS = (0.05, 0.10, 0.20, 0.40, 0.60)
DENSITY_MATCHED_REFERENCE_ALPHA = 0.20

PER_SAMPLE_FIELDS = [
    "relative_path",
    "dynamics",
    "num_nodes",
    "true_edge_count",
    "true_density",
    "E_true_binary_per_node",
    "E_true_soft_per_node",
    "E_true_raw_soft_per_node",
    "E_true_density_matched_soft_per_node",
    "E_supervised_per_node",
    "E_random_binary_per_node",
    "soft_true_minus_binary_true",
    "raw_soft_minus_binary_true",
    "density_matched_soft_minus_binary_true",
    "random_binary_minus_true_binary",
    "supervised_minus_true_binary",
    "before_AP",
    "before_ROC_AUC",
    "before_PR_AUC",
    "before_F1_topE",
    "before_Jaccard_topE",
    "correction_edge_AP",
    "correction_edge_ROC_AUC",
    "correction_edge_PR_AUC",
    "gradient_desired_pearson",
    "gradient_desired_spearman",
    "gradient_sign_accuracy",
    "gradient_balanced_sign_accuracy",
    "mean_correction_true_edges",
    "mean_correction_non_edges",
    "fraction_true_edges_pushed_up",
    "fraction_non_edges_pushed_down",
    "mean_abs_gradient",
    "median_abs_gradient",
    "max_abs_gradient",
    "mean_abs_gradient_true_edges",
    "median_abs_gradient_true_edges",
    "max_abs_gradient_true_edges",
    "mean_abs_gradient_non_edges",
    "median_abs_gradient_non_edges",
    "max_abs_gradient_non_edges",
    "mean_abs_correction_direction",
    "mean_abs_correction_true_edges",
    "mean_abs_correction_non_edges",
    "tiny_step_energy_before_per_node",
    "tiny_step_energy_after_per_node",
    "tiny_step_delta_energy_per_node",
    "tiny_step_AP_after",
    "tiny_step_delta_AP",
    "tiny_step_ROC_AUC_after",
    "tiny_step_delta_ROC_AUC",
    "tiny_step_PR_AUC_after",
    "tiny_step_delta_PR_AUC",
    "tiny_step_F1_topE_after",
    "tiny_step_delta_F1_topE",
    "tiny_step_Jaccard_topE_after",
    "tiny_step_delta_Jaccard_topE",
]

SWEEP_FIELDS = [
    "relative_path",
    "dynamics",
    "num_nodes",
    "magnitude",
    "energy_per_node",
]

DENSITY_MATCHED_SWEEP_FIELDS = [
    "relative_path",
    "dynamics",
    "num_nodes",
    "true_edge_count",
    "true_density",
    "alpha",
    "edge_value",
    "non_edge_value",
    "mean_off_diagonal_mass",
    "energy_per_node",
]

SUMMARY_DIAGNOSTICS = (
    "true_density",
    "E_true_binary_per_node",
    "E_true_soft_per_node",
    "E_true_raw_soft_per_node",
    "E_true_density_matched_soft_per_node",
    "E_supervised_per_node",
    "E_random_binary_per_node",
    "soft_true_minus_binary_true",
    "raw_soft_minus_binary_true",
    "density_matched_soft_minus_binary_true",
    "random_binary_minus_true_binary",
    "supervised_minus_true_binary",
    "before_AP",
    "before_ROC_AUC",
    "before_PR_AUC",
    "before_F1_topE",
    "before_Jaccard_topE",
    "correction_edge_AP",
    "correction_edge_ROC_AUC",
    "correction_edge_PR_AUC",
    "gradient_desired_pearson",
    "gradient_desired_spearman",
    "gradient_sign_accuracy",
    "gradient_balanced_sign_accuracy",
    "fraction_true_edges_pushed_up",
    "fraction_non_edges_pushed_down",
    "mean_correction_true_edges",
    "mean_correction_non_edges",
    "mean_abs_gradient",
    "median_abs_gradient",
    "max_abs_gradient",
    "mean_abs_gradient_true_edges",
    "median_abs_gradient_true_edges",
    "max_abs_gradient_true_edges",
    "mean_abs_gradient_non_edges",
    "median_abs_gradient_non_edges",
    "max_abs_gradient_non_edges",
    "mean_abs_correction_direction",
    "mean_abs_correction_true_edges",
    "mean_abs_correction_non_edges",
    "tiny_step_energy_before_per_node",
    "tiny_step_energy_after_per_node",
    "tiny_step_delta_energy_per_node",
    "tiny_step_AP_after",
    "tiny_step_delta_AP",
    "tiny_step_ROC_AUC_after",
    "tiny_step_delta_ROC_AUC",
    "tiny_step_PR_AUC_after",
    "tiny_step_delta_PR_AUC",
    "tiny_step_F1_topE_after",
    "tiny_step_delta_F1_topE",
    "tiny_step_Jaccard_topE_after",
    "tiny_step_delta_Jaccard_topE",
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _require_finite(values: torch.Tensor, description: str) -> None:
    if not bool(torch.isfinite(values).all().item()):
        raise FloatingPointError(f"{description} contains NaN or Inf")


def _adjacency_to_logits(adjacency: torch.Tensor, magnitude: float) -> torch.Tensor:
    logits = (2.0 * adjacency - 1.0) * magnitude
    return _symmetrize_zero_diagonal(logits)


def _density_matched_soft_adjacency(
    adjacency: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mix binary A with its density without changing off-diagonal mass."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("density-matched alpha must be in [0, 1]")
    batch_size, num_nodes, _ = adjacency.shape
    upper = torch.triu_indices(
        num_nodes, num_nodes, offset=1, device=adjacency.device
    )
    if upper.shape[1] == 0:
        raise ValueError("density-matched diagnostic requires at least two nodes")
    true_density = adjacency[:, upper[0], upper[1]].mean(dim=1)
    off_diagonal = (~torch.eye(
        num_nodes, dtype=torch.bool, device=adjacency.device
    )).to(adjacency.dtype)
    density_mass = true_density[:, None, None] * off_diagonal[None, :, :]
    density_matched = (1.0 - alpha) * adjacency + alpha * density_mass
    measured_mass = density_matched[:, upper[0], upper[1]].mean(dim=1)
    if bool((torch.abs(measured_mass - true_density) > 1.0e-6).any().item()):
        raise ValueError(
            "density-matched adjacency does not preserve upper-triangle density"
        )
    if not torch.equal(density_matched, density_matched.transpose(-1, -2)):
        raise ValueError("density-matched adjacency must be symmetric")
    if bool(
        (torch.diagonal(density_matched, dim1=-2, dim2=-1) != 0).any().item()
    ):
        raise ValueError("density-matched adjacency diagonal must be zero")
    return density_matched, true_density, measured_mass


def _random_binary_same_edge_count(
    adjacency: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    batch_size, num_nodes, _ = adjacency.shape
    upper = torch.triu_indices(num_nodes, num_nodes, offset=1)
    random_adjacency = torch.zeros_like(adjacency, device="cpu")
    adjacency_cpu = adjacency.detach().cpu()
    for index in range(batch_size):
        edge_count = int(
            adjacency_cpu[index, upper[0], upper[1]].sum().item()
        )
        selected = torch.randperm(
            upper.shape[1], generator=generator
        )[:edge_count]
        sources = upper[0, selected]
        targets = upper[1, selected]
        random_adjacency[index, sources, targets] = 1.0
        random_adjacency[index, targets, sources] = 1.0
    return random_adjacency.to(adjacency.device)


def _binary_score_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    positive_count = int(labels.sum())
    if positive_count == 0 or positive_count == labels.size:
        raise ValueError("binary score metrics require both edge classes")
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(auc(recall[::-1], precision[::-1])),
    }


def _pearson(left: np.ndarray, right: np.ndarray) -> float | None:
    left_centered = left - left.mean()
    right_centered = right - right.mean()
    denominator = float(
        np.sqrt(
            np.sum(np.square(left_centered))
            * np.sum(np.square(right_centered))
        )
    )
    if denominator == 0.0:
        return None
    return float(np.sum(left_centered * right_centered) / denominator)


def _distribution_statistics(
    values: np.ndarray,
) -> tuple[float | None, float | None, float | None]:
    if values.size == 0:
        return None, None, None
    return float(values.mean()), float(np.median(values)), float(values.max())


def _optional_mean(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(values.mean())


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    empty_count = sum(row["true_edge_count"] == 0 for row in rows)
    complete_count = sum(
        row["true_edge_count"]
        == row["num_nodes"] * (row["num_nodes"] - 1) // 2
        for row in rows
    )
    result: dict[str, Any] = {
        "sample_count": len(rows),
        "quality_evaluable_sample_count": (
            len(rows) - empty_count - complete_count
        ),
        "skipped_empty_graph_count": empty_count,
        "skipped_complete_graph_count": complete_count,
    }
    for field in SUMMARY_DIAGNOSTICS:
        values = [row[field] for row in rows if row[field] is not None]
        result[field] = float(np.mean(values)) if values else None
    return result


def _group(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row[field]), []).append(row)
    return {key: _aggregate(group_rows) for key, group_rows in grouped.items()}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose the v4 EBM landscape.")
    parser.add_argument(
        "--supervised-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "runs" / "v3_supervised_structural" / "best.pt",
    )
    parser.add_argument(
        "--ebm-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "runs" / "v4_graph_ebm" / "best.pt",
    )
    parser.add_argument(
        "--v2-root",
        type=Path,
        default=PROJECT_ROOT / "data_generation" / "data" / "v2",
    )
    parser.add_argument("--split", type=str, default="test_iid")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "v4_graph_ebm_landscape_diagnostic",
    )
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    _set_seed(DIAGNOSTIC_SEED)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {args.device!r} was requested, but CUDA is unavailable"
        )
    supervised_path = args.supervised_checkpoint.resolve()
    ebm_path = args.ebm_checkpoint.resolve()
    if not supervised_path.is_file():
        raise FileNotFoundError(f"supervised checkpoint not found: {supervised_path}")
    if not ebm_path.is_file():
        raise FileNotFoundError(f"v4 EBM checkpoint not found: {ebm_path}")
    supervised_checkpoint = torch.load(
        supervised_path, map_location=device, weights_only=False
    )
    ebm_checkpoint = torch.load(ebm_path, map_location=device, weights_only=False)
    supervised = RESCENESupervisedStructuralModel(
        **supervised_checkpoint["model_config"]
    ).to(device)
    supervised.load_state_dict(supervised_checkpoint["model_state_dict"], strict=True)
    ebm = RESCENEGraphEBM(**ebm_checkpoint["model_config"]).to(device)
    ebm.load_state_dict(ebm_checkpoint["model_state_dict"], strict=True)
    supervised.eval()
    ebm.eval()
    for parameter in supervised.parameters():
        parameter.requires_grad_(False)
    for parameter in ebm.parameters():
        parameter.requires_grad_(False)

    adjacency_temperature = float(
        ebm_checkpoint["langevin_config"]["adjacency_temperature"]
    )
    dataset = V4RefinementDataset(args.split, args.v2_root)
    loader = DataLoader(
        dataset,
        batch_sampler=SameNodeCountBatchSampler(dataset, BATCH_SIZE),
        num_workers=NUM_WORKERS,
        collate_fn=_collate_same_node_count,
        pin_memory=device.type == "cuda",
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    configuration = {
        "supervised_checkpoint": str(supervised_path),
        "supervised_checkpoint_epoch": int(supervised_checkpoint["epoch"]),
        "ebm_checkpoint": str(ebm_path),
        "ebm_checkpoint_epoch": int(ebm_checkpoint["epoch"]),
        "v2_root": str(args.v2_root.resolve()),
        "split": args.split,
        "sample_count": len(dataset),
        "graph_count": dataset.graph_count,
        "node_counts": dataset.node_counts,
        "adjacency_temperature": adjacency_temperature,
        "true_logit_magnitudes": list(TRUE_LOGIT_MAGNITUDES),
        "raw_soft_magnitude_sweep": True,
        "density_matched_alphas": list(DENSITY_MATCHED_ALPHAS),
        "density_matched_reference_alpha": DENSITY_MATCHED_REFERENCE_ALPHA,
        "diagnostic_step_size": DIAGNOSTIC_STEP_SIZE,
        "seed": DIAGNOSTIC_SEED,
        "device": str(device),
    }
    wandb.init(project="RESCENE", job_type="analysis", config=configuration)
    wandb.run.name = f"diagnose_v4_epoch{ebm_checkpoint['epoch']}_{args.split}"
    generator = torch.Generator(device="cpu")
    generator.manual_seed(DIAGNOSTIC_SEED)
    rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    density_matched_sweep_rows: list[dict[str, Any]] = []
    skipped_empty: list[dict[str, Any]] = []
    skipped_complete: list[dict[str, Any]] = []
    progress = tqdm(
        loader,
        desc="EBM landscape diagnostic",
        ncols=120,
        dynamic_ncols=False,
        ascii=True,
        leave=False,
    )

    for batch in progress:
        x = batch["x"].to(device)
        true_adjacency = batch["adjacency"].to(device)
        batch_size = int(x.shape[0])
        num_nodes = int(batch["num_nodes"])
        upper = torch.triu_indices(num_nodes, num_nodes, offset=1, device=device)
        with torch.no_grad():
            supervised_logits = _symmetrize_zero_diagonal(supervised(x))
            supervised_adjacency = ebm.logits_to_soft_adjacency(
                supervised_logits, temperature=adjacency_temperature
            )
            true_binary_energy = ebm(x, true_adjacency)
            random_binary = _random_binary_same_edge_count(
                true_adjacency, generator
            )
            random_binary_energy = ebm(x, random_binary)
            supervised_energy = ebm(x, supervised_adjacency)
            sweep_energies: dict[float, torch.Tensor] = {}
            for magnitude in TRUE_LOGIT_MAGNITUDES:
                true_logits = _adjacency_to_logits(true_adjacency, magnitude)
                true_soft = ebm.logits_to_soft_adjacency(
                    true_logits, temperature=adjacency_temperature
                )
                sweep_energies[magnitude] = ebm(x, true_soft)
            density_matched_energies: dict[float, torch.Tensor] = {}
            density_matched_masses: dict[float, torch.Tensor] = {}
            true_density = None
            for alpha in DENSITY_MATCHED_ALPHAS:
                density_matched, alpha_density, measured_mass = (
                    _density_matched_soft_adjacency(true_adjacency, alpha)
                )
                if true_density is None:
                    true_density = alpha_density
                elif not torch.equal(true_density, alpha_density):
                    raise ValueError(
                        "true density changed across density-matched alpha sweep"
                    )
                density_matched_masses[alpha] = measured_mass
                density_matched_energies[alpha] = ebm(x, density_matched)
            if true_density is None:
                raise RuntimeError("density-matched alpha sweep is empty")
        for description, values in (
            ("true binary energy", true_binary_energy),
            ("random binary energy", random_binary_energy),
            ("supervised energy", supervised_energy),
            *(
                (f"true soft energy magnitude {magnitude}", energy)
                for magnitude, energy in sweep_energies.items()
            ),
            *(
                (f"density-matched energy alpha {alpha}", energy)
                for alpha, energy in density_matched_energies.items()
            ),
        ):
            _require_finite(values, description)

        z0 = supervised_logits.detach().requires_grad_(True)
        a0 = ebm.logits_to_soft_adjacency(
            z0, temperature=adjacency_temperature
        )
        energy0 = ebm(x, a0)
        gradient = torch.autograd.grad(
            energy0.sum(), z0, create_graph=False, retain_graph=False
        )[0]
        gradient = 2.0 * _symmetrize_zero_diagonal(gradient)
        _require_finite(gradient, "diagnostic energy gradient")
        correction_direction = -gradient
        z1 = _symmetrize_zero_diagonal(
            z0.detach() + DIAGNOSTIC_STEP_SIZE * correction_direction.detach()
        )
        with torch.no_grad():
            a1 = ebm.logits_to_soft_adjacency(
                z1, temperature=adjacency_temperature
            )
            energy1 = ebm(x, a1)
        _require_finite(energy1, "tiny-step energy")

        for index in range(batch_size):
            relative_path = batch["relative_path"][index]
            dynamics = batch["dynamics"][index]
            labels_tensor = true_adjacency[index, upper[0], upper[1]]
            labels = labels_tensor.detach().cpu().numpy()
            positive_count = int(labels.sum())
            possible_count = int(labels.size)
            current_probability = a0[index, upper[0], upper[1]].detach()
            desired_direction = labels_tensor - current_probability
            correction = correction_direction[
                index, upper[0], upper[1]
            ].detach()
            gradient_upper = gradient[index, upper[0], upper[1]].detach()
            correction_np = correction.cpu().numpy()
            desired_np = desired_direction.cpu().numpy()
            gradient_abs = gradient_upper.abs().cpu().numpy()
            true_mask = labels.astype(bool)
            non_edge_mask = ~true_mask
            mean_grad, median_grad, max_grad = _distribution_statistics(gradient_abs)
            true_grad = _distribution_statistics(gradient_abs[true_mask])
            non_edge_grad = _distribution_statistics(gradient_abs[non_edge_mask])
            pearson = _pearson(correction_np, desired_np)
            spearman = _pearson(
                rankdata(correction_np, method="average"),
                rankdata(desired_np, method="average"),
            )
            sign_accuracy = float(
                np.mean(np.sign(correction_np) == np.sign(desired_np))
            )
            fraction_true_edges_pushed_up = (
                None
                if positive_count == 0
                else float(np.mean(correction_np[true_mask] > 0))
            )
            fraction_non_edges_pushed_down = (
                None
                if positive_count == possible_count
                else float(np.mean(correction_np[non_edge_mask] < 0))
            )
            balanced_sign_accuracy = (
                None
                if (
                    fraction_true_edges_pushed_up is None
                    or fraction_non_edges_pushed_down is None
                )
                else 0.5
                * (
                    fraction_true_edges_pushed_up
                    + fraction_non_edges_pushed_down
                )
            )
            evaluable = positive_count not in (0, possible_count)
            sample_identity = {
                "relative_path": relative_path,
                "dynamics": dynamics,
                "num_nodes": num_nodes,
            }
            if positive_count == 0:
                skipped_empty.append(sample_identity)
            elif positive_count == possible_count:
                skipped_complete.append(sample_identity)

            before_metrics = None
            after_metrics = None
            correction_metrics = None
            if evaluable:
                before_metrics, _ = evaluate_sample(
                    a0[index].detach().cpu(), true_adjacency[index].detach().cpu()
                )
                after_metrics, _ = evaluate_sample(
                    a1[index].detach().cpu(), true_adjacency[index].detach().cpu()
                )
                correction_metrics = _binary_score_metrics(labels, correction_np)

            true_binary_per_node = float(true_binary_energy[index].item() / num_nodes)
            true_soft_per_node = float(
                sweep_energies[4.0][index].item() / num_nodes
            )
            density_matched_per_node = float(
                density_matched_energies[DENSITY_MATCHED_REFERENCE_ALPHA][
                    index
                ].item()
                / num_nodes
            )
            sample_true_density = float(true_density[index].item())
            supervised_per_node = float(supervised_energy[index].item() / num_nodes)
            random_binary_per_node = float(
                random_binary_energy[index].item() / num_nodes
            )
            energy0_per_node = float(energy0[index].detach().item() / num_nodes)
            energy1_per_node = float(energy1[index].item() / num_nodes)
            row = {
                **sample_identity,
                "true_edge_count": positive_count,
                "true_density": sample_true_density,
                "E_true_binary_per_node": true_binary_per_node,
                "E_true_soft_per_node": true_soft_per_node,
                "E_true_raw_soft_per_node": true_soft_per_node,
                "E_true_density_matched_soft_per_node": (
                    density_matched_per_node
                ),
                "E_supervised_per_node": supervised_per_node,
                "E_random_binary_per_node": random_binary_per_node,
                "soft_true_minus_binary_true": true_soft_per_node - true_binary_per_node,
                "raw_soft_minus_binary_true": (
                    true_soft_per_node - true_binary_per_node
                ),
                "density_matched_soft_minus_binary_true": (
                    density_matched_per_node - true_binary_per_node
                ),
                "random_binary_minus_true_binary": random_binary_per_node - true_binary_per_node,
                "supervised_minus_true_binary": supervised_per_node - true_binary_per_node,
                "before_AP": None if before_metrics is None else before_metrics["average_precision"],
                "before_ROC_AUC": None if before_metrics is None else before_metrics["roc_auc"],
                "before_PR_AUC": None if before_metrics is None else before_metrics["pr_auc"],
                "before_F1_topE": None if before_metrics is None else before_metrics["f1_top_true_edges"],
                "before_Jaccard_topE": None if before_metrics is None else before_metrics["jaccard_top_true_edges"],
                "correction_edge_AP": None if correction_metrics is None else correction_metrics["average_precision"],
                "correction_edge_ROC_AUC": None if correction_metrics is None else correction_metrics["roc_auc"],
                "correction_edge_PR_AUC": None if correction_metrics is None else correction_metrics["pr_auc"],
                "gradient_desired_pearson": pearson,
                "gradient_desired_spearman": spearman,
                "gradient_sign_accuracy": sign_accuracy,
                "gradient_balanced_sign_accuracy": balanced_sign_accuracy,
                "mean_correction_true_edges": _optional_mean(correction_np[true_mask]),
                "mean_correction_non_edges": _optional_mean(correction_np[non_edge_mask]),
                "fraction_true_edges_pushed_up": fraction_true_edges_pushed_up,
                "fraction_non_edges_pushed_down": fraction_non_edges_pushed_down,
                "mean_abs_gradient": mean_grad,
                "median_abs_gradient": median_grad,
                "max_abs_gradient": max_grad,
                "mean_abs_gradient_true_edges": None if positive_count == 0 else true_grad[0],
                "median_abs_gradient_true_edges": None if positive_count == 0 else true_grad[1],
                "max_abs_gradient_true_edges": None if positive_count == 0 else true_grad[2],
                "mean_abs_gradient_non_edges": None if positive_count == possible_count else non_edge_grad[0],
                "median_abs_gradient_non_edges": None if positive_count == possible_count else non_edge_grad[1],
                "max_abs_gradient_non_edges": None if positive_count == possible_count else non_edge_grad[2],
                "mean_abs_correction_direction": float(np.mean(np.abs(correction_np))),
                "mean_abs_correction_true_edges": None if positive_count == 0 else float(np.mean(np.abs(correction_np[true_mask]))),
                "mean_abs_correction_non_edges": None if positive_count == possible_count else float(np.mean(np.abs(correction_np[non_edge_mask]))),
                "tiny_step_energy_before_per_node": energy0_per_node,
                "tiny_step_energy_after_per_node": energy1_per_node,
                "tiny_step_delta_energy_per_node": energy1_per_node - energy0_per_node,
                "tiny_step_AP_after": None if after_metrics is None else after_metrics["average_precision"],
                "tiny_step_delta_AP": None if after_metrics is None else after_metrics["average_precision"] - before_metrics["average_precision"],
                "tiny_step_ROC_AUC_after": None if after_metrics is None else after_metrics["roc_auc"],
                "tiny_step_delta_ROC_AUC": None if after_metrics is None else after_metrics["roc_auc"] - before_metrics["roc_auc"],
                "tiny_step_PR_AUC_after": None if after_metrics is None else after_metrics["pr_auc"],
                "tiny_step_delta_PR_AUC": None if after_metrics is None else after_metrics["pr_auc"] - before_metrics["pr_auc"],
                "tiny_step_F1_topE_after": None if after_metrics is None else after_metrics["f1_top_true_edges"],
                "tiny_step_delta_F1_topE": None if after_metrics is None else after_metrics["f1_top_true_edges"] - before_metrics["f1_top_true_edges"],
                "tiny_step_Jaccard_topE_after": None if after_metrics is None else after_metrics["jaccard_top_true_edges"],
                "tiny_step_delta_Jaccard_topE": None if after_metrics is None else after_metrics["jaccard_top_true_edges"] - before_metrics["jaccard_top_true_edges"],
            }
            rows.append(row)
            for magnitude, energies in sweep_energies.items():
                sweep_rows.append(
                    {
                        **sample_identity,
                        "magnitude": magnitude,
                        "energy_per_node": float(energies[index].item() / num_nodes),
                    }
                )
            for alpha, energies in density_matched_energies.items():
                density_matched_sweep_rows.append(
                    {
                        **sample_identity,
                        "true_edge_count": positive_count,
                        "true_density": sample_true_density,
                        "alpha": alpha,
                        "edge_value": (
                            1.0 - alpha + alpha * sample_true_density
                        ),
                        "non_edge_value": alpha * sample_true_density,
                        "mean_off_diagonal_mass": float(
                            density_matched_masses[alpha][index].item()
                        ),
                        "energy_per_node": float(
                            energies[index].item() / num_nodes
                        ),
                    }
                )

        available_balanced_sign = [
            row["gradient_balanced_sign_accuracy"]
            for row in rows
            if row["gradient_balanced_sign_accuracy"] is not None
        ]
        available_delta_ap = [
            row["tiny_step_delta_AP"] for row in rows
            if row["tiny_step_delta_AP"] is not None
        ]
        progress.set_postfix(
            raw_gap=f"{np.mean([row['raw_soft_minus_binary_true'] for row in rows]):.4f}",
            dm_gap=f"{np.mean([row['density_matched_soft_minus_binary_true'] for row in rows]):.4f}",
            grad_bal_acc=(
                f"{np.mean(available_balanced_sign):.3f}"
                if available_balanced_sign
                else "n/a"
            ),
            tiny_dAP=(
                f"{np.mean(available_delta_ap):+.5f}" if available_delta_ap else "n/a"
            ),
        )

    all_summary = _aggregate(rows)
    in_range_summary = _aggregate([row for row in rows if row["num_nodes"] <= 50])
    extrapolation_summary = _aggregate(
        [row for row in rows if row["num_nodes"] > 50]
    )
    mean_sweep = {
        f"{magnitude:g}": float(
            np.mean(
                [
                    row["energy_per_node"]
                    for row in sweep_rows
                    if row["magnitude"] == magnitude
                ]
            )
        )
        for magnitude in TRUE_LOGIT_MAGNITUDES
    }
    mean_density_matched_sweep = {
        f"{alpha:.2f}": float(
            np.mean(
                [
                    row["energy_per_node"]
                    for row in density_matched_sweep_rows
                    if row["alpha"] == alpha
                ]
            )
        )
        for alpha in DENSITY_MATCHED_ALPHAS
    }
    summary = {
        **configuration,
        "skipped_empty_quality_count": len(skipped_empty),
        "skipped_empty_quality_samples": skipped_empty,
        "skipped_complete_quality_count": len(skipped_complete),
        "skipped_complete_quality_samples": skipped_complete,
        "all": all_summary,
        "in_range": in_range_summary,
        "extrapolation": extrapolation_summary,
        "by_num_nodes": _group(rows, "num_nodes"),
        "by_dynamics": _group(rows, "dynamics"),
        "soft_magnitude_mean_energy_per_node": mean_sweep,
        "raw_soft_magnitude_mean_energy_per_node": mean_sweep,
        "density_matched_mean_energy_per_node_by_alpha": (
            mean_density_matched_sweep
        ),
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)
    per_sample_path = output_dir / "per_sample.csv"
    with per_sample_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PER_SAMPLE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    sweep_path = output_dir / "soft_magnitude_sweep.csv"
    with sweep_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SWEEP_FIELDS)
        writer.writeheader()
        writer.writerows(sweep_rows)
    density_matched_sweep_path = output_dir / "density_matched_sweep.csv"
    with density_matched_sweep_path.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=DENSITY_MATCHED_SWEEP_FIELDS
        )
        writer.writeheader()
        writer.writerows(density_matched_sweep_rows)

    wandb_fields = {
        "soft_true_minus_binary_true": "soft_true_minus_binary_true",
        "random_binary_minus_true_binary": "random_binary_minus_true_binary",
        "gradient_sign_accuracy": "gradient_sign_accuracy",
        "density_matched_soft_minus_binary_true": (
            "density_matched_soft_minus_binary_true"
        ),
        "gradient_balanced_sign_accuracy": (
            "gradient_balanced_sign_accuracy"
        ),
        "fraction_true_edges_pushed_up": "fraction_true_edges_pushed_up",
        "fraction_non_edges_pushed_down": "fraction_non_edges_pushed_down",
        "gradient_desired_pearson": "gradient_desired_pearson",
        "gradient_desired_spearman": "gradient_desired_spearman",
        "tiny_step_delta_AP": "tiny_step_delta_AP",
        "tiny_step_delta_energy": "tiny_step_delta_energy_per_node",
    }
    for range_name, range_summary in (
        ("diagnostic", all_summary),
        ("in_range", in_range_summary),
        ("extrapolation", extrapolation_summary),
    ):
        if range_summary is not None:
            for output_name, field in wandb_fields.items():
                value = range_summary[field]
                if value is not None:
                    wandb.run.summary[f"{range_name}/{output_name}"] = value
    sweep_table = wandb.Table(columns=SWEEP_FIELDS)
    for row in sweep_rows:
        sweep_table.add_data(*(row[field] for field in SWEEP_FIELDS))
    wandb.log({"diagnostic/soft_magnitude_sweep": sweep_table})
    density_matched_sweep_table = wandb.Table(
        columns=DENSITY_MATCHED_SWEEP_FIELDS
    )
    for row in density_matched_sweep_rows:
        density_matched_sweep_table.add_data(
            *(row[field] for field in DENSITY_MATCHED_SWEEP_FIELDS)
        )
    wandb.log(
        {
            "diagnostic/density_matched_sweep": (
                density_matched_sweep_table
            )
        }
    )
    for magnitude, value in mean_sweep.items():
        wandb.run.summary[f"soft_magnitude/{magnitude}/energy_per_node"] = value
    for alpha, value in mean_density_matched_sweep.items():
        wandb.run.summary[
            f"density_matched_soft/alpha_{alpha}/energy_per_node"
        ] = value
    wandb.save(str(summary_path))
    wandb.save(str(per_sample_path))
    wandb.save(str(sweep_path))
    wandb.save(str(density_matched_sweep_path))
    wandb.finish()


if __name__ == "__main__":
    main()
