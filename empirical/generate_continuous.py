"""Generate continuous dynamics using the exact saved empirical discrete graphs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.generate_large_continuous import (
    DATASET_SEED, GRAPH_METADATA_FIELDS, _draw_unique_seed,
)
from data_generation.continuous_dynamics_generation import (
    generate_continuous_dynamics_data, validate_continuous_dynamics_sample,
)
from data_generation import continuous_dynamics_generation as dynamics_protocol
from empirical.generate_discrete import dynamics_seed_schedule as discrete_seed_schedule, validate_discrete_sample
from empirical.graph_io import (
    EMPIRICAL_GRAPH_FIELDS, NETWORKS, check_same_graph, graph_summary,
    load_generation_index, read_json, read_npz, save_generation_index, save_npz,
    validate_empirical_graph, validate_sample_identity,
)

DEFAULT_SOURCE_DIR = PROJECT_ROOT / "empirical" / "data" / "discrete"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "empirical" / "data" / "continuous"


def dynamics_seed_schedule(dataset_seed: int) -> dict:
    rng = np.random.default_rng(dataset_seed)
    used_seeds = set()
    seeds = {}
    for name in NETWORKS:
        parameter_seed = _draw_unique_seed(rng, used_seeds)
        seeds[name] = {
            "spring_trajectory_seed": _draw_unique_seed(rng, used_seeds),
            "mmk_trajectory_seed": _draw_unique_seed(rng, used_seeds),
            "kuramoto_parameter_seed": parameter_seed,
            "kuramoto_trajectory_seed": _draw_unique_seed(rng, used_seeds),
            "cml_trajectory_seed": _draw_unique_seed(rng, used_seeds),
        }
    return seeds


def validate_continuous_sample(data: dict, name: str, dataset_seed: int, seeds: dict) -> None:
    validate_sample_identity(data, name, "large_continuous_v1", dataset_seed, seeds)
    source_graph_dataset = np.asarray(data["source_graph_dataset"])
    if source_graph_dataset.shape != () or str(source_graph_dataset.item()) != "large_discrete_v1":
        raise ValueError(f"{name}: source_graph_dataset must be large_discrete_v1")
    validate_continuous_dynamics_sample(data, data["adjacency"])
    parameter_fields = (
        "spring_internal_dt", "spring_microsteps_per_observation", "spring_observation_dt",
        "spring_interaction_strength", "spring_box_size", "spring_loc_std",
        "spring_vel_norm", "spring_noise_var", "mmk_internal_dt", "mmk_observation_dt",
        "kuramoto_coupling", "kuramoto_frequency_min", "kuramoto_frequency_max",
        "kuramoto_internal_dt", "kuramoto_microsteps_per_observation",
        "kuramoto_observation_dt", "kuramoto_observable", "cml_lambda", "cml_coupling",
    )
    for field in parameter_fields:
        constant = getattr(dynamics_protocol, field.upper())
        dtype = np.str_ if isinstance(constant, str) else np.int64 if isinstance(constant, int) else np.float64
        expected = np.asarray(constant, dtype=dtype)
        value = np.asarray(data[field])
        if value.shape != () or value.dtype != expected.dtype or not np.array_equal(value, expected):
            raise ValueError(f"{name}: incompatible continuous parameter {field}")
    for dynamics in ("spring", "mmk", "kuramoto", "cml"):
        if (not np.array_equal(data[f"{dynamics}_support_indices"], np.arange(100, dtype=np.int64))
                or not np.array_equal(data[f"{dynamics}_query_indices"], np.arange(100, 200, dtype=np.int64))):
            raise ValueError(f"{name}: incompatible {dynamics} support/query pools")


def generate_dataset(source_dir: Path, output_dir: Path, dataset_seed: int,
                     network: str | None = None, resume: bool = False) -> None:
    if dataset_seed < 0 or dataset_seed > np.iinfo(np.int64).max:
        raise ValueError("dataset seed must be a non-negative int64")
    source_manifest = read_json(source_dir / "manifests" / "iid_all_families.json")
    if not isinstance(source_manifest, dict):
        raise ValueError("source manifest must be an object")
    paths = source_manifest.get("test_empirical")
    if (not isinstance(paths, list) or any(not isinstance(path, str) for path in paths)
            or len(paths) != len(set(paths))):
        raise ValueError("source manifest must contain unique test_empirical paths")
    source_paths = {}
    for relative in paths:
        name = Path(relative).stem
        if name not in NETWORKS or relative != f"test_empirical/empirical/{name}.npz":
            raise ValueError(f"invalid source manifest path: {relative}")
        source_paths[name] = source_dir / relative
    selected = [name for name in NETWORKS if name in source_paths and (network is None or name == network)]
    if not selected:
        raise ValueError(f"no source networks for network={network!r}")
    seeds = dynamics_seed_schedule(dataset_seed)
    existing, old_summary = load_generation_index(output_dir, "large_continuous_v1", dataset_seed, resume)
    if not set(existing) <= set(source_paths):
        raise ValueError("existing continuous samples are missing from the discrete source manifest")
    graphs = {}
    source_dataset_seed = None
    source_seeds = None
    for name in NETWORKS:
        if name not in existing and name not in selected:
            continue
        source = read_npz(source_paths[name])
        seed = int(source["dataset_seed"])
        if source_dataset_seed is None:
            source_dataset_seed = seed
            source_seeds = discrete_seed_schedule(seed)
        if seed != source_dataset_seed:
            raise ValueError("discrete source graphs use different dataset seeds")
        validate_discrete_sample(source, name, seed, source_seeds[name])
        graphs[name] = {field: source[field].copy() for field in (*GRAPH_METADATA_FIELDS, *EMPIRICAL_GRAPH_FIELDS)}
    statistics = {}
    for name, path in existing.items():
        try:
            data = read_npz(path)
            validate_continuous_sample(data, name, dataset_seed, seeds[name])
            check_same_graph(data, graphs[name])
            statistics[name] = graph_summary(data)
        except Exception as error:
            raise ValueError(f"invalid existing continuous sample {path}: {error}") from error
    for name, previous in old_summary.get("networks", {}).items():
        current = statistics[name]
        if {k: v for k, v in previous.items() if k != "raw_path"} != {k: v for k, v in current.items() if k != "raw_path"}:
            raise ValueError(f"{name}: existing dataset summary disagrees with sample")

    def save_index():
        save_generation_index(output_dir, "large_continuous_v1", dataset_seed, statistics,
            source_graph_dataset="large_discrete_v1", source_dir=str(source_dir.resolve()))

    if statistics:
        save_index()
    for name in selected:
        if name in existing:
            print(f"Validated, skip empirical continuous: {name}", flush=True)
            continue
        print(f"Generate empirical continuous: {name}", flush=True)
        graph = graphs[name]
        validate_empirical_graph(graph)
        try:
            dynamics = generate_continuous_dynamics_data(graph["adjacency"], **seeds[name])
            validate_continuous_dynamics_sample(dynamics, graph["adjacency"])
        except (ValueError, FloatingPointError, OverflowError) as error:
            # Simulator errors identify the dynamics; traceback handles NumPy errors too.
            dynamics_name = next(
                (dynamics for dynamics in ("spring", "mmk", "kuramoto", "cml")
                 if dynamics in str(error).lower()),
                "continuous_protocol",
            )
            trace = error.__traceback__
            while trace is not None:
                module = trace.tb_frame.f_globals.get("__name__", "").rsplit(".", 1)[-1]
                if module in {"spring", "mmk", "kuramoto", "cml"}:
                    dynamics_name = module
                trace = trace.tb_next
            raise RuntimeError(f"network={name}, dynamics={dynamics_name}: {error}") from error
        data = {
            "dataset_version": "large_continuous_v1", "dataset_seed": np.int64(dataset_seed),
            "source_graph_dataset": "large_discrete_v1", "split": "test_empirical",
            "pair_id": np.int64(-1), "replicate_id": np.int64(0), **graph, **dynamics,
        }
        validate_continuous_sample(data, name, dataset_seed, seeds[name])
        relative = f"test_empirical/empirical/{name}.npz"
        save_npz(output_dir / relative, data)
        statistics[name] = graph_summary(graph)
        save_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", "--data-root", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DATASET_SEED)
    parser.add_argument("--network", choices=NETWORKS)
    parser.add_argument("--resume", action="store_true", help="Validate completed networks and generate only missing ones")
    args = parser.parse_args()
    generate_dataset(args.source_dir, args.output_dir, args.seed, args.network, args.resume)


if __name__ == "__main__":
    main()
