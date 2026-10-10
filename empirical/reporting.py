"""Report already-computed empirical metrics; never invoke a model here."""

from __future__ import annotations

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
    "initial_selected_threshold", "refined_selected_threshold",
)


def finite(value: Any) -> bool:
    return isinstance(value, (int, float, np.number)) and math.isfinite(float(value))


def mean_optional(values: list[Any]) -> float | None:
    retained = [float(value) for value in values if finite(value)]
    return float(np.mean(retained)) if retained else None


def difference(initial: Any, refined: Any) -> float | None:
    return float(refined - initial) if finite(initial) and finite(refined) else None


def metric_fields(mode: str) -> tuple[str, ...]:
    loss = "bce" if mode == "discrete" else "mse"
    legacy = ("dynamics_bce", "next_step_accuracy") if mode == "discrete" else ("dynamics_mse",)
    return (
        *(f"{stage}_{field}" for stage in ("initial", "refined", "delta") for field in STRUCTURE_FIELDS),
        *(f"{stage}_dynamics_{field}" for stage in ("initial", "refined") for field in DYNAMICS_FIELDS[mode]),
        *(f"dynamics_{field}_delta" for field in DYNAMICS_FIELDS[mode]),
        f"dynamics_{loss}_relative_improvement", *legacy, *REFINER_FIELDS,
    )


def complete_records(records: list[dict[str, Any]], mode: str) -> None:
    """Add deltas and validity flags without changing any metric definitions."""
    for row in records:
        for field in STRUCTURE_FIELDS:
            row[f"delta_{field}"] = difference(row[f"initial_{field}"], row[f"refined_{field}"])
        for field in DYNAMICS_FIELDS[mode]:
            row[f"dynamics_{field}_delta"] = difference(
                row[f"initial_dynamics_{field}"], row[f"refined_dynamics_{field}"]
            )
        for field in metric_fields(mode):
            row[f"{field}_valid_count"] = int(finite(row[field]))
            if not finite(row[field]):
                row[field] = None


def aggregate(records: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    fields = metric_fields(mode)
    result = {
        "sample_count": len(records),
        "valid_sample_count": {
            f"{field}_count": sum(finite(row[field]) for row in records) for field in fields
        },
    }
    for field in fields:
        value = mean_optional([row[field] for row in records])
        if field.startswith(("initial_dynamics_", "refined_dynamics_")):
            stage, name = field.split("_dynamics_", 1)
            result.setdefault(f"{stage}_dynamics", {})[name] = value
        elif field.startswith(("initial_", "refined_", "delta_")) and field.split("_", 1)[1] in STRUCTURE_FIELDS:
            stage, name = field.split("_", 1)
            result.setdefault(stage, {})[name] = value
        else:
            result[field] = value
    if mode == "continuous":
        result["roc_auc_defined_sample_count"] = sum(finite(row["refined_roc_auc"]) for row in records)
    return result


def network_macro(records: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    groups = [aggregate([r for r in records if r["network_name"] == name], mode)
              for name in sorted({r["network_name"] for r in records})]

    def combine(values: list[dict[str, Any]]) -> dict[str, Any]:
        result = {}
        for key in values[0]:
            items = [value[key] for value in values]
            if isinstance(items[0], dict):
                result[key] = combine(items)
            elif key.endswith("count"):
                result[key] = sum(items)
            else:
                result[key] = mean_optional(items)
        return result

    result = {"network_count": len(groups), **combine(groups)}
    result["valid_network_count"] = {
        f"{field}_count": sum(group["valid_sample_count"][f"{field}_count"] > 0 for group in groups)
        for field in metric_fields(mode)
    }
    return result


def add_swanlab_arguments(parser: Any) -> None:
    parser.add_argument("--swanlab-mode", choices=("online", "offline", "local", "disabled"), default="online")
    parser.add_argument("--swanlab-project", default="RESCENE")
    parser.add_argument("--swanlab-experiment-name")


def _namespace(field: str) -> str:
    for stage in ("initial", "refined"):
        prefix = f"{stage}_dynamics_"
        if field.startswith(prefix):
            return f"dynamics/{stage}/{field[len(prefix):]}"
    for stage in ("initial", "refined", "delta"):
        prefix = f"{stage}_"
        if field.startswith(prefix) and field[len(prefix):] in STRUCTURE_FIELDS:
            return f"structure/{stage}/{field[len(prefix):]}"
    if field.startswith("dynamics_") and field.endswith("_delta"):
        name = field.removeprefix("dynamics_").removesuffix("_delta")
        return f"dynamics/delta/{name}"
    if field.endswith("_relative_improvement"):
        name = field.removeprefix("dynamics_").removesuffix("_relative_improvement")
        return f"dynamics/relative_improvement/{name}"
    if field in ("dynamics_bce", "dynamics_mse", "next_step_accuracy"):
        return f"dynamics/legacy/{field}"
    if field.endswith("selected_threshold"):
        return f"structure/{field.split('_', 1)[0]}/selected_threshold"
    return f"refiner/{field}"


def _flatten(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    result = {}
    for key, item in value.items():
        if isinstance(item, dict):
            result.update(_flatten(item, f"{prefix}{key}_"))
        else:
            result[f"{prefix}{key}"] = item
    return result


def _scalar_log(value: dict[str, Any], mode: str, prefix: str = "") -> dict[str, float]:
    flat = _flatten(value)
    result = {}
    for field in metric_fields(mode):
        namespace = _namespace(field)
        if finite(flat.get(field)):
            result[f"{prefix}{namespace}"] = float(flat[field])
        count = flat.get(f"{field}_valid_count", flat.get(f"valid_sample_count_{field}_count"))
        if count is not None:
            result[f"{prefix}valid_sample_count/{namespace}"] = int(count)
        network_count = flat.get(f"valid_network_count_{field}_count")
        if network_count is not None:
            result[f"{prefix}valid_network_count/{namespace}"] = int(network_count)
    for field in ("sample_count", "network_count", "roc_auc_defined_sample_count"):
        if field in flat:
            result[f"{prefix}{field}"] = flat[field]
    return result


def _pyplot() -> Any:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def sample_figures(output_dir: Path, metadata: dict[str, Any], adjacency: Any,
                   initial: Any, refined: Any) -> list[Path]:
    """Representative structural plots from current Eval tensors, after inference."""
    if metadata["network_name"].lower() not in ("celegans", "jazz", "usair97"):
        return []
    from sklearn.metrics import precision_recall_curve
    plt = _pyplot()
    matrices = [tensor.detach().cpu().numpy() for tensor in (adjacency, initial, refined)]
    folder = output_dir / "figures"
    folder.mkdir(exist_ok=True)
    name = f"{metadata['network_name']}_{metadata['dynamics']}"
    paths = []
    upper = np.triu_indices(matrices[0].shape[0], k=1)
    labels = matrices[0][upper]
    fig, ax = plt.subplots(figsize=(6, 5))
    for stage, matrix in zip(("Initial", "Refined"), matrices[1:]):
        precision, recall, _ = precision_recall_curve(labels, matrix[upper])
        ax.plot(recall, precision, label=stage)
    ax.axhline(labels.mean(), color="gray", linestyle="--", label="Random (true density)")
    ax.set(xlabel="Recall", ylabel="Precision", title=name)
    ax.legend()
    path = folder / f"pr_curve_{name}.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, title, matrix in zip(axes, ("True binary adjacency", "Initial soft adjacency", "Refined soft adjacency"), matrices):
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
        ax.set(title=title, xlabel="Canonical node index", ylabel="Canonical node index")
    fig.colorbar(im, ax=axes.tolist(), shrink=0.7)
    fig.suptitle(name)
    path = folder / f"adjacency_{name}.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)
    return paths


def summary_figures(records: list[dict[str, Any]], summary: dict[str, Any],
                    mode: str, output_dir: Path) -> list[Path]:
    from empirical.graph_io import NETWORKS
    from data_loading.structural import DYNAMICS_FIELDS as DISCRETE_ORDER
    from data_loading.structural_continuous import DYNAMICS_FIELDS as CONTINUOUS_ORDER
    plt = _pyplot()
    networks = [name for name in NETWORKS if name in summary["by_network"]]
    dynamics = list(DISCRETE_ORDER if mode == "discrete" else CONTINUOUS_ORDER)
    folder = output_dir / "figures"
    folder.mkdir(exist_ok=True)
    paths = []

    def save(fig: Any, name: str) -> None:
        path = folder / f"{name}.png"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    loss = "bce" if mode == "discrete" else "mse"
    secondary = "accuracy" if mode == "discrete" else "r2"
    heatmaps = (
        ("refined_average_precision", "Refined structural AP", False),
        ("delta_average_precision", "Structural AP: Refined - Initial", True),
        (f"refined_dynamics_{loss}", f"Refined dynamics {loss.upper()}", False),
        (f"refined_dynamics_{secondary}", f"Refined dynamics {secondary}", False),
        (f"dynamics_{loss}_relative_improvement", f"Dynamics {loss.upper()} relative improvement", True),
    )
    for field, title, diverging in heatmaps:
        matrix = np.full((len(networks), len(dynamics)), np.nan)
        for i, network in enumerate(networks):
            for j, dyn in enumerate(dynamics):
                value = mean_optional([r[field] for r in records if r["network_name"] == network and r["dynamics"] == dyn])
                if value is not None:
                    matrix[i, j] = value
        fig, ax = plt.subplots(figsize=(7, max(3, len(networks) * 0.55)))
        cmap = plt.get_cmap("RdBu_r" if diverging else "viridis").copy()
        cmap.set_bad("lightgray")
        limits = {}
        if diverging:
            defined = matrix[np.isfinite(matrix)]
            bound = max(float(np.max(np.abs(defined))), 1e-12) if defined.size else 1.0
            limits = {"vmin": -bound, "vmax": bound}
        im = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, aspect="auto", **limits)
        ax.set_xticks(range(len(dynamics)), dynamics)
        ax.set_yticks(range(len(networks)), networks)
        ax.set_title(title)
        for i in range(len(networks)):
            for j in range(len(dynamics)):
                ax.text(j, i, f"{matrix[i, j]:.3g}" if np.isfinite(matrix[i, j]) else "N/A", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax)
        save(fig, f"heatmap_{field}")

    groups = summary["by_network"]
    x = np.arange(len(networks))
    fig, ax = plt.subplots(figsize=(max(7, len(networks)), 4))
    for offset, stage in ((-0.2, "initial"), (0.2, "refined")):
        ax.bar(x + offset, [groups[n][stage]["average_precision"] if groups[n][stage]["average_precision"] is not None else np.nan for n in networks], 0.4, label=stage)
    ax.plot(x, [groups[n]["initial"]["true_density"] for n in networks], "kx", label="Random (true density)")
    ax.set_xticks(x, networks, rotation=35, ha="right")
    ax.set(ylabel="Macro AP across dynamics", title="Initial / Refined structure by network")
    ax.legend()
    save(fig, "structure_initial_refined_by_network")

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for j, (field, label) in enumerate((("num_nodes", "N"), ("actual_mean_degree", "Mean degree"), ("edge_density", "Edge density"))):
        for i in range(2):
            ax = axes[i, j]
            for n in networks:
                ap = groups[n]["refined"]["average_precision"]
                stats = summary["network_statistics"][n]
                if finite(ap):
                    y = ap - stats["edge_density"] if i else ap
                    ax.scatter(stats[field], y)
                    ax.annotate(n, (stats[field], y), fontsize=7)
            ax.set(xlabel=label, ylabel="AP - edge density" if i else "Refined AP")
    fig.suptitle("Structure recovery and network topology")
    fig.tight_layout()
    save(fig, "performance_vs_topology")

    fields = DYNAMICS_FIELDS[mode]
    fig, axes = plt.subplots(1, len(fields), figsize=(4 * len(fields), 4))
    x = np.arange(len(dynamics))
    for ax, field in zip(axes, fields):
        for offset, stage in ((-0.2, "initial"), (0.2, "refined")):
            values = [summary["by_dynamics"][d][f"{stage}_dynamics"][field] for d in dynamics]
            ax.bar(x + offset, [v if v is not None else np.nan for v in values], 0.4, label=stage)
        ax.set_xticks(x, dynamics, rotation=30)
        ax.set_title(field)
        ax.legend()
    fig.suptitle(f"{mode.title()} one-step prediction: network macro by dynamics")
    fig.tight_layout()
    save(fig, "dynamics_initial_refined_by_dynamics")
    return paths


def publish(records: list[dict[str, Any]], summary: dict[str, Any], mode: str,
            output_dir: Path, options: Any, sample_paths: list[Path]) -> None:
    """Called after CSV/JSON have been saved; all logs use those same values."""
    if options is None or options.swanlab_mode == "disabled":
        return
    import swanlab
    swanlab.init(
        project=options.swanlab_project, group=f"empirical-{mode}",
        experiment_name=options.swanlab_experiment_name or f"empirical-{mode}-{output_dir.name}",
        tags=["empirical", mode, "evaluation"], mode=options.swanlab_mode,
        logdir=str(output_dir / "swanlog"),
        config={
            **summary,
            "sample_axis": "Evaluation sample index; not training convergence",
            "sample_index": [{"network": r["network_name"], "dynamics": r["dynamics"]} for r in records],
            "metric_fields": list(metric_fields(mode)),
        },
    )
    try:
        for step, row in enumerate(records):
            identity = f"per_sample/{row['network_name']}/{row['dynamics']}/"
            swanlab.log({**_scalar_log(row, mode), **_scalar_log(row, mode, identity)}, step=step)
        logs = _scalar_log(summary["overall"], mode, "summary/overall/")
        for group in ("by_network", "by_dynamics", "by_graph_family"):
            for name, value in summary[group].items():
                logs.update(_scalar_log(value, mode, f"summary/{group}/{name}/"))
        swanlab.log(logs, step=len(records))
        paths = sample_paths + summary_figures(records, summary, mode, output_dir)
        for index, path in enumerate(paths):
            swanlab.log({f"figures/{path.stem}": swanlab.Image(str(path), caption=path.stem)}, step=len(records) + 1 + index)
    finally:
        swanlab.finish()
