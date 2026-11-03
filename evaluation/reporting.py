"""Publish synthetic evaluation metrics and figures to SwanLab."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np


STRUCTURE_FIELDS = (
    "average_precision", "pr_auc", "roc_auc", "f1", "jaccard",
    "f1_at_true_edges", "jaccard_at_true_edges", "top_e_overlap",
    "true_density", "predicted_density",
)
DYNAMICS_FIELDS = {
    "discrete": ("bce", "accuracy", "f1", "average_precision", "roc_auc"),
    "continuous": ("mse", "rmse", "mae", "r2", "pearson_r"),
}
REFINER_FIELDS = (
    "alpha", "delta_log_degree", "degree_scale", "calibration_bias",
    "initial_mean_soft_degree", "target_mean_soft_degree", "refined_mean_soft_degree",
)
GROUP_FIELDS = {
    "by_dynamics": "dynamics",
    "by_graph_family": "graph_family",
    "by_num_nodes": "num_nodes",
}


def add_swanlab_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--swanlab-mode", choices=("online", "offline", "local", "disabled"),
        default="online",
        help="Default: upload to SwanLab. Use offline for local logs or disabled to turn logging off.",
    )
    parser.add_argument("--swanlab-project", default="RESCENE")
    parser.add_argument("--swanlab-experiment-name")


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float, np.number)) and math.isfinite(float(value))


def _flatten(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    result = {}
    for field, item in value.items():
        if isinstance(item, dict):
            result.update(_flatten(item, f"{prefix}{field}_"))
        else:
            result[f"{prefix}{field}"] = item
    return result


def _logging_values(value: dict[str, Any], mode: str) -> dict[str, Any]:
    flat = _flatten(value)
    for fields, initial_prefix, refined_prefix, delta_prefix in (
        (STRUCTURE_FIELDS, "initial_", "refined_", "delta_"),
        (DYNAMICS_FIELDS[mode], "initial_dynamics_", "refined_dynamics_", "dynamics_"),
    ):
        for field in fields:
            initial = f"{initial_prefix}{field}"
            refined = f"{refined_prefix}{field}"
            if initial not in flat or refined not in flat:
                continue
            delta = f"{delta_prefix}{field}"
            if delta_prefix == "dynamics_":
                delta += "_delta"
            if delta not in flat:
                flat[delta] = (
                    float(flat[refined] - flat[initial])
                    if _finite(flat[initial]) and _finite(flat[refined]) else None
                )
    return flat


def _namespace(field: str, mode: str) -> str | None:
    if field in STRUCTURE_FIELDS:
        return f"structure/{field}"
    for stage in ("initial", "refined", "delta"):
        prefix = f"{stage}_"
        if field.startswith(prefix) and field[len(prefix):] in STRUCTURE_FIELDS:
            return f"structure/{stage}/{field[len(prefix):]}"
    for stage in ("initial", "refined"):
        prefix = f"{stage}_dynamics_"
        if field.startswith(prefix) and field[len(prefix):] in DYNAMICS_FIELDS[mode]:
            return f"dynamics/{stage}/{field[len(prefix):]}"
    for metric in DYNAMICS_FIELDS[mode]:
        if field == f"dynamics_{metric}_delta":
            return f"dynamics/delta/{metric}"
        if field == f"dynamics_{metric}_relative_improvement":
            return f"dynamics/relative_improvement/{metric}"
    if field in ("dynamics_bce", "dynamics_mse", "next_step_accuracy"):
        return f"dynamics/legacy/{field}"
    if field in ("selected_threshold", "validation_selected_threshold"):
        return "structure/selected_threshold"
    for stage in ("initial", "refined"):
        if field in (f"{stage}_selected_threshold", f"validation_{stage}_threshold"):
            return f"structure/{stage}/selected_threshold"
    if field in REFINER_FIELDS:
        return f"refiner/{field}"
    if field.endswith("_count"):
        return f"counts/{field}"
    return None


def _scalar_log(value: dict[str, Any], mode: str, prefix: str = "") -> dict[str, float]:
    result = {}
    for field, item in _logging_values(value, mode).items():
        namespace = _namespace(field, mode)
        if namespace is not None and _finite(item):
            result[f"{prefix}{namespace}"] = float(item)
    return result


def _valid_counts(records: list[dict[str, Any]], mode: str, prefix: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in records:
        for field, value in _logging_values(row, mode).items():
            namespace = _namespace(field, mode)
            if namespace is not None and namespace.startswith(("structure/", "dynamics/")):
                key = f"{prefix}valid_sample_count/{namespace}"
                counts[key] = counts.get(key, 0) + int(_finite(value))
    return counts


def _summary_log(
    metrics: dict[str, Any],
    records: list[dict[str, Any]],
    mode: str,
    prefix: str,
) -> dict[str, float | int]:
    logs = _scalar_log(metrics, mode, prefix)
    deltas: dict[str, list[float]] = {}
    for row in records:
        for field, value in _logging_values(row, mode).items():
            namespace = _namespace(field, mode)
            if namespace is None or not namespace.startswith(("structure/delta/", "dynamics/delta/")):
                continue
            values = deltas.setdefault(namespace, [])
            if _finite(value):
                values.append(float(value))
    # Average paired sample changes, including when Pearson r is undefined for one stage.
    for namespace, values in deltas.items():
        key = f"{prefix}{namespace}"
        logs.pop(key, None)
        if values:
            logs[key] = float(np.mean(values))
    logs.update(_valid_counts(records, mode, prefix))
    return logs


def _pyplot() -> Any:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def sample_figures(
    output_dir: Path,
    metadata: dict[str, Any],
    adjacency: Any,
    prediction: Any,
    seen_groups: set[tuple[str, str]],
    refined: Any = None,
) -> list[Path]:
    """Plot the first graph per graph-family/dynamics pair from existing tensors."""
    group = (str(metadata.get("graph_family", "all")), str(metadata["dynamics"]))
    if group in seen_groups:
        return []
    seen_groups.add(group)
    from sklearn.metrics import precision_recall_curve
    plt = _pyplot()
    matrices = [tensor.detach().cpu().numpy() for tensor in (adjacency, prediction)]
    titles = [
        "True binary adjacency",
        "Initial edge probabilities" if refined is not None else "Predicted edge probabilities",
    ]
    stages = ["Initial" if refined is not None else "Prediction"]
    if refined is not None:
        matrices.append(refined.detach().cpu().numpy())
        titles.append("Refined edge probabilities")
        stages.append("Refined")
    folder = output_dir / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"sample_{metadata['sample_index']}_{metadata['dynamics']}"
    upper = np.triu_indices(matrices[0].shape[0], k=1)
    labels = matrices[0][upper]
    fig, ax = plt.subplots(figsize=(6, 5))
    for stage, matrix in zip(stages, matrices[1:]):
        precision, recall, _ = precision_recall_curve(labels, matrix[upper])
        ax.plot(recall, precision, label=stage)
    ax.axhline(labels.mean(), color="gray", linestyle="--", label="Random (true density)")
    ax.set(xlabel="Recall", ylabel="Precision", title=f"{group[0]} / {group[1]}")
    ax.legend()
    pr_path = folder / f"pr_curve_{name}.png"
    fig.savefig(pr_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, len(matrices), figsize=(4.5 * len(matrices), 4))
    mask = np.eye(matrices[0].shape[0], dtype=bool)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")
    for ax, title, matrix in zip(axes, titles, matrices):
        im = ax.imshow(np.ma.array(matrix, mask=mask), vmin=0, vmax=1, cmap=cmap)
        ax.set(title=title, xlabel="Node index", ylabel="Node index")
    fig.colorbar(im, ax=axes.tolist(), shrink=0.7)
    adjacency_path = folder / f"adjacency_{name}.png"
    fig.savefig(adjacency_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return [pr_path, adjacency_path]


def summary_figures(summary: dict[str, Any], mode: str, output_dir: Path) -> list[Path]:
    plt = _pyplot()
    folder = output_dir / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    stages = ("initial", "refined") if "initial" in summary["overall"] else ("prediction",)
    for group_name in GROUP_FIELDS:
        groups = summary.get(group_name)
        if not groups:
            continue
        names = list(groups)
        x = np.arange(len(names))
        fig, axes = plt.subplots(1, 2, figsize=(max(8, len(names)), 4))
        for ax, field in zip(axes, ("average_precision", "f1")):
            for index, stage in enumerate(stages):
                values = []
                for name in names:
                    metrics = groups[name] if stage == "prediction" else groups[name][stage]
                    value = metrics.get(field)
                    values.append(float(value) if _finite(value) else np.nan)
                width = 0.8 / len(stages)
                offset = (index - (len(stages) - 1) / 2) * width
                ax.bar(x + offset, values, width, label=stage)
            ax.set_xticks(x, names, rotation=30, ha="right")
            ax.set(ylabel=field, ylim=(0, 1), title=field)
            ax.legend()
        fig.suptitle(f"Synthetic structure: {group_name}")
        fig.tight_layout()
        path = folder / f"structure_{group_name}.png"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    if "initial_dynamics" in summary["overall"]:
        groups = summary["by_dynamics"]
        names = list(groups)
        x = np.arange(len(names))
        fields = DYNAMICS_FIELDS[mode]
        fig, axes = plt.subplots(1, len(fields), figsize=(4 * len(fields), 4))
        for ax, field in zip(axes, fields):
            for offset, stage in ((-0.2, "initial"), (0.2, "refined")):
                values = [groups[name][f"{stage}_dynamics"][field] for name in names]
                ax.bar(x + offset, [float(v) if _finite(v) else np.nan for v in values], 0.4, label=stage)
            ax.set_xticks(x, names, rotation=30, ha="right")
            ax.set_title(field)
            ax.legend()
        fig.suptitle(f"Synthetic {mode} one-step prediction")
        fig.tight_layout()
        path = folder / "dynamics_initial_refined_by_dynamics.png"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def publish(
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    mode: str,
    scale: str,
    output_dir: Path,
    options: argparse.Namespace,
    configuration: dict[str, Any],
    sample_paths: list[Path],
    target: str | None = None,
) -> None:
    """Publish after CSV/JSON are saved, using the selected SwanLab mode."""
    if options.swanlab_mode == "disabled":
        return
    import swanlab
    checkpoint_name = Path(configuration["checkpoint"]).parent.name
    experiment_name = options.swanlab_experiment_name or f"synthetic-{scale}-{mode}-{checkpoint_name}"
    if target is not None:
        experiment_name = f"{experiment_name}-{target}"
    protocol_fields = (
        "model_version", "dataset_version", "checkpoint_epoch", "split", "trajectory_pool",
        "observation_budget", "selected_rollouts", "num_steps_per_rollout",
        "initializer_observation_budget", "dynamics_observation_budget",
        "source_num_nodes_filter", "validation_selected_threshold",
        "validation_initial_threshold", "validation_refined_threshold",
        "selected_threshold", "initial_selected_threshold", "refined_selected_threshold",
        "threshold_source", "dynamics_metric_space", "sample_count",
    )
    swanlab.init(
        project=options.swanlab_project,
        group=f"synthetic-{scale}-{mode}",
        experiment_name=experiment_name,
        tags=["synthetic", scale, mode, "evaluation"],
        mode=options.swanlab_mode,
        logdir=str(output_dir / "swanlog"),
        config={
            **{field: configuration[field] for field in protocol_fields if field in configuration},
            "checkpoint_run": checkpoint_name,
            "sample_axis": "Evaluation sample index; not training convergence",
            "delta_definition": "Refined - Initial",
            "sample_index": [
                {key: row[key] for key in ("sample_index", "relative_path", "dynamics", "num_nodes", "source_num_nodes", "graph_family") if key in row}
                for row in records
            ],
        },
    )
    try:
        for step, row in enumerate(records):
            swanlab.log({
                "eval/sample_index": step,
                "eval/dataset_sample_index": int(row.get("sample_index", step)),
                **_scalar_log(row, mode),
                **_valid_counts([row], mode, ""),
            }, step=step)
        logs = _summary_log(summary["overall"], records, mode, "summary/overall/")
        logs["summary/overall/counts/sample_count"] = len(records)
        for group_name, field in GROUP_FIELDS.items():
            for name, metrics in summary.get(group_name, {}).items():
                prefix = f"summary/{group_name}/{name}/"
                rows = [row for row in records if str(row.get(field)) == str(name)]
                logs.update(_summary_log(metrics, rows, mode, prefix))
        swanlab.log(logs, step=len(records))
        paths = sample_paths + summary_figures(summary, mode, output_dir)
        for index, path in enumerate(paths):
            swanlab.log({f"figures/{path.stem}": swanlab.Image(str(path), caption=path.stem)}, step=len(records) + 1 + index)
    finally:
        swanlab.finish()
