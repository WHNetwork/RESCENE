"""Diagnose whether the discrete Markov dynamics model prefers denser soft graphs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_loading.initialization_cache import load_initialization_cache
from data_loading.large_dynamics import LargeDiscreteDynamicsDataset
from data_loading.structural import DYNAMICS_FIELDS
from modeling.dynamics_discrete_markov import (
    SharedDiscreteMarkovGCN,
    discrete_markov_dynamics_loss,
)
from modeling.large_refiner import SharedLargeGraphRefiner


DATA_ROOT = PROJECT_ROOT / "data_generation" / "data" / "large_discrete"

INITIALIZATION_CACHE_ROOT = (
    PROJECT_ROOT
    / "runs"
    / "large_alternating_refinement"
    / "initialization_cache"
)

KERNEL_CHECKPOINT = (
    PROJECT_ROOT
    / "runs"
    / "small_structural_obs1000"
    / "best.pt"
)

MARKOV_MODEL_VERSION = "large_discrete_markov_gcn_prior_v2"

LOGIT_BIASES = (
    -2.0,
    -1.5,
    -1.0,
    -0.5,
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
)


def _transition_batch(
    query_x: torch.Tensor,
    num_rollouts: int,
    num_transitions: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if query_x.ndim != 4 or query_x.shape[-1] != 1:
        raise ValueError("query_x must have shape [R, N, T+1, 1]")

    query_x = query_x[
        :num_rollouts,
        :,
        : num_transitions + 1,
        :,
    ]

    current_state = (
        query_x[:, :, :-1, :]
        .permute(0, 2, 1, 3)
        .contiguous()
    )

    next_state = (
        query_x[:, :, 1:, :]
        .permute(0, 2, 1, 3)
        .contiguous()
    )

    return current_state, next_state


def _mean_soft_degree(adjacency: torch.Tensor) -> float:
    return float(adjacency.sum(dim=1).mean().item())


def _density(adjacency: torch.Tensor) -> float:
    num_nodes = adjacency.shape[0]
    return float(
        adjacency.sum().item()
        / (num_nodes * (num_nodes - 1))
    )


def _biased_adjacency(
    logits: torch.Tensor,
    bias: float,
) -> torch.Tensor:
    num_nodes = logits.shape[0]

    adjacency = torch.sigmoid(logits + bias)

    diagonal = torch.eye(
        num_nodes,
        dtype=torch.bool,
        device=adjacency.device,
    )

    return adjacency.masked_fill(diagonal, 0.0)


def _load_models(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[
    dict[str, Any],
    SharedLargeGraphRefiner,
    SharedDiscreteMarkovGCN,
]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint["model_version"] != MARKOV_MODEL_VERSION:
        raise ValueError(
            f"Expected {MARKOV_MODEL_VERSION}, "
            f"got {checkpoint['model_version']}"
        )

    configuration = checkpoint["configuration"]

    refiner = SharedLargeGraphRefiner(
        **configuration["refiner_config"]
    ).to(device)

    refiner.load_state_dict(
        checkpoint["shared_refiner_state_dict"],
        strict=True,
    )

    dynamics_model = SharedDiscreteMarkovGCN(
        **configuration["dynamics_model_config"]
    ).to(device)

    dynamics_model.load_state_dict(
        checkpoint["dynamics_model_state_dict"],
        strict=True,
    )

    refiner.eval()
    dynamics_model.eval()

    return checkpoint, refiner, dynamics_model


def _select_samples(
    dataset: LargeDiscreteDynamicsDataset,
    samples_per_dynamics: int,
    seed: int,
) -> list[int]:
    grouped: dict[str, list[int]] = defaultdict(list)

    for sample_index in range(len(dataset)):
        metadata = dataset.sample_metadata(sample_index)
        grouped[str(metadata["dynamics"])].append(sample_index)

    rng = np.random.default_rng(seed)
    selected: list[int] = []

    for dynamics in DYNAMICS_FIELDS:
        candidates = grouped[dynamics]

        if len(candidates) < samples_per_dynamics:
            raise RuntimeError(
                f"Not enough {dynamics} samples: "
                f"{len(candidates)} available"
            )

        chosen = rng.choice(
            candidates,
            size=samples_per_dynamics,
            replace=False,
        )

        selected.extend(int(index) for index in chosen)

    return selected


def _correlation(
    x: list[float],
    y: list[float],
) -> float | None:
    if len(x) < 2:
        return None

    x_array = np.asarray(x, dtype=np.float64)
    y_array = np.asarray(y, dtype=np.float64)

    if np.std(x_array) < 1.0e-12:
        return None

    if np.std(y_array) < 1.0e-12:
        return None

    return float(np.corrcoef(x_array, y_array)[0, 1])


def _summarize(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    by_bias: dict[str, Any] = {}

    for bias in LOGIT_BIASES:
        rows = [
            row
            for row in records
            if abs(row["logit_bias"] - bias) < 1.0e-9
        ]

        by_bias[str(bias)] = {
            "mean_soft_degree": float(
                np.mean([row["mean_soft_degree"] for row in rows])
            ),
            "soft_density": float(
                np.mean([row["soft_density"] for row in rows])
            ),
            "dynamics_bce": float(
                np.mean([row["dynamics_bce"] for row in rows])
            ),
        }

    by_dynamics: dict[str, Any] = {}

    for dynamics in DYNAMICS_FIELDS:
        rows = [
            row
            for row in records
            if row["dynamics"] == dynamics
        ]

        degrees = [row["mean_soft_degree"] for row in rows]
        losses = [row["dynamics_bce"] for row in rows]

        by_dynamics[dynamics] = {
            "degree_bce_correlation": _correlation(
                degrees,
                losses,
            ),
            "minimum_bce": float(min(losses)),
            "maximum_bce": float(max(losses)),
        }

    degrees = [row["mean_soft_degree"] for row in records]
    losses = [row["dynamics_bce"] for row in records]

    zero_rows = [
        row
        for row in records
        if abs(row["logit_bias"]) < 1.0e-9
    ]

    most_dense_rows = [
        row
        for row in records
        if abs(row["logit_bias"] - max(LOGIT_BIASES)) < 1.0e-9
    ]

    most_sparse_rows = [
        row
        for row in records
        if abs(row["logit_bias"] - min(LOGIT_BIASES)) < 1.0e-9
    ]

    return {
        "overall_degree_bce_correlation": _correlation(
            degrees,
            losses,
        ),
        "baseline_bias_zero": {
            "mean_soft_degree": float(
                np.mean(
                    [row["mean_soft_degree"] for row in zero_rows]
                )
            ),
            "dynamics_bce": float(
                np.mean(
                    [row["dynamics_bce"] for row in zero_rows]
                )
            ),
        },
        "most_sparse": {
            "mean_soft_degree": float(
                np.mean(
                    [
                        row["mean_soft_degree"]
                        for row in most_sparse_rows
                    ]
                )
            ),
            "dynamics_bce": float(
                np.mean(
                    [
                        row["dynamics_bce"]
                        for row in most_sparse_rows
                    ]
                )
            ),
        },
        "most_dense": {
            "mean_soft_degree": float(
                np.mean(
                    [
                        row["mean_soft_degree"]
                        for row in most_dense_rows
                    ]
                )
            ),
            "dynamics_bce": float(
                np.mean(
                    [
                        row["dynamics_bce"]
                        for row in most_dense_rows
                    ]
                )
            ),
        },
        "by_bias": by_bias,
        "by_dynamics": by_dynamics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=(
            "runs/large_discrete_prior/"
            "lambda_1e-1_full/best.pt"
        ),
    )

    parser.add_argument(
        "--device",
        default="cuda:3",
    )

    parser.add_argument(
        "--split",
        default="test_n1000",
    )

    parser.add_argument(
        "--source-num-nodes",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--samples-per-dynamics",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--rollouts",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--transitions",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)

    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path

    device = torch.device(args.device)

    checkpoint, refiner, dynamics_model = _load_models(
        checkpoint_path,
        device,
    )

    dataset = LargeDiscreteDynamicsDataset(
        split=args.split,
        data_root=DATA_ROOT,
        support_observation_budget=1000,
        query_observation_budget=1000,
        source_num_nodes_filter=args.source_num_nodes,
    )

    sample_indices = _select_samples(
        dataset,
        args.samples_per_dynamics,
        args.seed,
    )

    output_dir = (
        checkpoint_path.parent
        / "diagnostics"
        / f"density_bias_n{args.source_num_nodes}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    records: list[dict[str, Any]] = []

    print(
        f"Selected {len(sample_indices)} samples "
        f"from {args.split}"
    )

    for sample_number, sample_index in enumerate(
        sample_indices,
        start=1,
    ):
        metadata = dataset.sample_metadata(sample_index)

        values = {
            field: value.to(device)
            for field, value in load_initialization_cache(
                INITIALIZATION_CACHE_ROOT,
                dataset,
                sample_index,
                KERNEL_CHECKPOINT,
            ).items()
        }

        query_x = dataset.load_query_x(
            sample_index
        ).to(device)

        current_state, next_state = _transition_batch(
            query_x,
            args.rollouts,
            args.transitions,
        )

        with torch.no_grad():
            refined_output = refiner(
                values["z10"],
                values["z15"],
                values["z20"],
                values["lagged_correlation"],
            )

            refined_logits = refined_output["logits"]

            print(
                f"\n[{sample_number}/{len(sample_indices)}] "
                f"{metadata['dynamics']} | "
                f"{metadata['graph_family']} | "
                f"alpha={float(refined_output['alpha'].item()):.4f}"
            )

            for bias in LOGIT_BIASES:
                adjacency = _biased_adjacency(
                    refined_logits,
                    bias,
                )

                prediction_logits = dynamics_model(
                    current_state,
                    adjacency,
                )

                loss = discrete_markov_dynamics_loss(
                    prediction_logits,
                    next_state,
                )

                mean_degree = _mean_soft_degree(
                    adjacency
                )

                density = _density(
                    adjacency
                )

                record = {
                    "sample_index": sample_index,
                    "relative_path": str(
                        metadata["relative_path"]
                    ),
                    "dynamics": str(
                        metadata["dynamics"]
                    ),
                    "graph_family": str(
                        metadata["graph_family"]
                    ),
                    "num_nodes": int(
                        metadata["num_nodes"]
                    ),
                    "alpha": float(
                        refined_output["alpha"].item()
                    ),
                    "delta_log_degree": float(
                        refined_output[
                            "delta_log_degree"
                        ].item()
                    ),
                    "logit_bias": float(bias),
                    "mean_soft_degree": mean_degree,
                    "soft_density": density,
                    "dynamics_bce": float(
                        loss.item()
                    ),
                }

                records.append(record)

                print(
                    f"  bias={bias:+.1f} | "
                    f"degree={mean_degree:8.3f} | "
                    f"BCE={loss.item():.6f}"
                )

    summary = _summarize(records)

    csv_path = output_dir / "per_bias.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(records[0].keys()),
        )
        writer.writeheader()
        writer.writerows(records)

    result = {
        "checkpoint": str(
            checkpoint_path.resolve()
        ),
        "model_version": checkpoint["model_version"],
        "split": args.split,
        "source_num_nodes": args.source_num_nodes,
        "samples_per_dynamics": args.samples_per_dynamics,
        "rollouts_per_sample": args.rollouts,
        "transitions_per_rollout": args.transitions,
        "logit_biases": list(LOGIT_BIASES),
        "summary": summary,
    }

    json_path = output_dir / "summary.json"

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            result,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("\n========================================")
    print("Diagnostic summary")
    print("========================================")

    print(
        "Overall degree-BCE correlation: "
        f"{summary['overall_degree_bce_correlation']}"
    )

    print(
        "Sparse : "
        f"degree={summary['most_sparse']['mean_soft_degree']:.3f}, "
        f"BCE={summary['most_sparse']['dynamics_bce']:.6f}"
    )

    print(
        "Base   : "
        f"degree={summary['baseline_bias_zero']['mean_soft_degree']:.3f}, "
        f"BCE={summary['baseline_bias_zero']['dynamics_bce']:.6f}"
    )

    print(
        "Dense  : "
        f"degree={summary['most_dense']['mean_soft_degree']:.3f}, "
        f"BCE={summary['most_dense']['dynamics_bce']:.6f}"
    )

    print("\nBy dynamics:")

    for dynamics, values in summary["by_dynamics"].items():
        print(
            f"  {dynamics}: "
            f"corr(degree, BCE)="
            f"{values['degree_bce_correlation']}"
        )

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()