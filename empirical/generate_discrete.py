"""Generate large_discrete_v1 support/query data on canonical empirical LCCs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.generate_large_discrete import DATASET_SEED, _dynamics_seeds
from data_generation.dynamics_generation import generate_dynamics_data, validate_dynamics_sample
from data_generation import dynamics_generation as dynamics_protocol
from empirical.graph_io import (
    DEFAULT_GRAPH_DIR, DEFAULT_RAW_DIR, NETWORKS, find_edge_list,
    check_same_graph, graph_summary, load_generation_index, preprocess_graph,
    read_npz, save_generation_index, save_graph, save_npz, validate_sample_identity,
)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "empirical" / "data" / "discrete"


def dynamics_seed_schedule(dataset_seed: int) -> dict:
    # Draw in the full canonical network order even for a single-network run.
    rng = np.random.default_rng(dataset_seed)
    parameters, trajectories = set(), set()
    return {name: _dynamics_seeds(rng, parameters, trajectories) for name in NETWORKS}


def validate_discrete_sample(data: dict, name: str, dataset_seed: int, seeds: dict) -> None:
    validate_sample_identity(data, name, "large_discrete_v1", dataset_seed, seeds)
    validate_dynamics_sample(data, int(data["num_nodes"]))
    parameters = {
        "threshold_values": (3,), "sis_rhos": (6,),
        "sis_infection_probabilities": (6,), "sis_recovery_probability": (),
        "sis_beta_c": (), "ising_interaction_scales": (6,),
        "ising_coupling_strengths": (6,), "ising_temperatures": (6,),
        "ising_external_fields": (6,),
    }
    for field, shape in parameters.items():
        value = np.asarray(data[field])
        if value.dtype != np.float64 or value.shape != shape:
            raise ValueError(f"{name}: invalid parameter field {field}")
        if field not in {"sis_rhos", "ising_interaction_scales"} and not np.all(np.isfinite(value)):
            raise ValueError(f"{name}: non-finite parameter field {field}")
    for dynamics in ("sis", "ising"):
        if (data[f"{dynamics}_parameter_protocol"].dtype.kind != "U"
                or not np.array_equal(data[f"{dynamics}_parameter_protocol"],
                              ["normalized"] * 3 + ["independent"] * 3)):
            raise ValueError(f"{name}: invalid {dynamics} parameter protocol")
    for field in ("sis_rhos", "ising_interaction_scales"):
        if not np.all(np.isfinite(data[field][:3])) or not np.all(np.isnan(data[field][3:])):
            raise ValueError(f"{name}: invalid normalized/independent parameter field {field}")
    # Reconstruct parameter draws only; never rerun a completed trajectory.
    protocol = dynamics_protocol
    threshold_rng = np.random.default_rng(seeds["threshold_parameter_seed"])
    ising_rng = np.random.default_rng(seeds["ising_parameter_seed"])
    degrees = data["adjacency"].sum(axis=1).astype(np.float64)
    mean_degree = float(np.mean(degrees))
    beta_c = protocol.SIS_RECOVERY_PROBABILITY * mean_degree / float(np.mean(degrees ** 2))
    interaction_scales = np.full(protocol.ISING_CONDITIONS, np.nan, dtype=np.float64)
    interaction_scales[:3] = ising_rng.uniform(
        protocol.ISING_INTERACTION_SCALE_MIN, protocol.ISING_INTERACTION_SCALE_MAX, size=3)
    couplings = np.empty(protocol.ISING_CONDITIONS, dtype=np.float64)
    couplings[:3] = interaction_scales[:3] / mean_degree
    couplings[3:] = ising_rng.uniform(
        protocol.ISING_INDEPENDENT_COUPLING_MIN, protocol.ISING_INDEPENDENT_COUPLING_MAX, size=3)
    expected_parameters = {
        "threshold_values": threshold_rng.uniform(protocol.THRESHOLD_MIN, protocol.THRESHOLD_MAX,
                                                    size=protocol.THRESHOLD_CONDITIONS),
        "sis_rhos": np.asarray((*protocol.SIS_NORMALIZED_RHOS, np.nan, np.nan, np.nan)),
        "sis_infection_probabilities": np.asarray(
            (*(rho * beta_c for rho in protocol.SIS_NORMALIZED_RHOS), *protocol.SIS_INDEPENDENT_BETAS)),
        "sis_recovery_probability": protocol.SIS_RECOVERY_PROBABILITY,
        "sis_beta_c": beta_c,
        "ising_interaction_scales": interaction_scales,
        "ising_coupling_strengths": couplings,
        "ising_temperatures": ising_rng.uniform(protocol.ISING_TEMPERATURE_MIN,
                                                  protocol.ISING_TEMPERATURE_MAX, size=protocol.ISING_CONDITIONS),
        "ising_external_fields": ising_rng.uniform(protocol.ISING_EXTERNAL_FIELD_MIN,
                                                     protocol.ISING_EXTERNAL_FIELD_MAX, size=protocol.ISING_CONDITIONS),
    }
    for field, expected in expected_parameters.items():
        if not np.array_equal(data[field], np.asarray(expected, dtype=np.float64), equal_nan=True):
            raise ValueError(f"{name}: parameter {field} disagrees with current protocol/seeds")
    for dynamics in ("threshold", "voter", "sis", "ising"):
        states = data[f"{dynamics}_states"]
        shape = states.shape[:1] if dynamics == "voter" else states.shape[:2]
        for suffix in ("initial_state_seeds",) if dynamics == "threshold" else ("initial_state_seeds", "dynamics_seeds"):
            if data[f"{dynamics}_{suffix}"].shape != shape:
                raise ValueError(f"{name}: invalid {dynamics}_{suffix} shape")
        support_count = 100 if dynamics == "voter" else getattr(dynamics_protocol, f"{dynamics.upper()}_SUPPORT_PER_CONDITION")
        total_count = states.shape[0] if dynamics == "voter" else states.shape[1]
        if (not np.array_equal(data[f"{dynamics}_support_indices"], np.arange(support_count, dtype=np.int64))
                or not np.array_equal(data[f"{dynamics}_query_indices"], np.arange(support_count, total_count, dtype=np.int64))):
            raise ValueError(f"{name}: incompatible {dynamics} support/query pools")


def generate_dataset(raw_dir: Path, output_dir: Path, graph_dir: Path,
                     dataset_seed: int, network: str | None = None,
                     resume: bool = False) -> None:
    if dataset_seed < 0 or dataset_seed > np.iinfo(np.int64).max:
        raise ValueError("dataset seed must be a non-negative int64")
    selected = [name for name in NETWORKS if network is None or name == network]
    seeds = dynamics_seed_schedule(dataset_seed)
    existing, old_summary = load_generation_index(output_dir, "large_discrete_v1", dataset_seed, resume)
    names = [name for name in NETWORKS if name in existing or name in selected]
    graphs = {name: preprocess_graph(find_edge_list(raw_dir, name), name) for name in names}
    statistics = {}
    # Validate every existing sample before skipping or changing either index.
    for name, path in existing.items():
        try:
            data = read_npz(path)
            validate_discrete_sample(data, name, dataset_seed, seeds[name])
            check_same_graph(data, graphs[name])
            statistics[name] = graph_summary(data)
        except Exception as error:
            raise ValueError(f"invalid existing discrete sample {path}: {error}") from error
    for name, previous in old_summary.get("networks", {}).items():
        current = statistics[name]
        if {k: v for k, v in previous.items() if k != "raw_path"} != {k: v for k, v in current.items() if k != "raw_path"}:
            raise ValueError(f"{name}: existing dataset summary disagrees with sample")
    for name in names:
        save_graph(graph_dir, graphs[name], resume=resume)

    def save_index():
        save_generation_index(output_dir, "large_discrete_v1", dataset_seed, statistics,
            synthetic_placeholders="target_mean_degree, graph_seed, permutation_seed, "
            "ba_attachment_edges, graph_generation_attempt = int64(-1); "
            "ws_rewiring_probability = float64(NaN); wl_hash = not_applicable")

    if statistics:
        save_index()  # Recover valid formal NPZs missing from a stale index.
    for name in selected:
        if name in existing:
            print(f"Validated, skip empirical discrete: {name}", flush=True)
            continue
        print(f"Generate empirical discrete: {name}", flush=True)
        graph = graphs[name]
        if int(graph["num_nodes"]) < 20:
            raise ValueError(f"{name}: K=20 initialization requires at least 20 LCC nodes")
        try:
            dynamics = generate_dynamics_data(graph["adjacency"], **seeds[name])
            validate_dynamics_sample(dynamics, int(graph["num_nodes"]))
        except (ValueError, FloatingPointError, OverflowError) as error:
            raise RuntimeError(f"{name}: discrete dynamics generation failed: {error}") from error
        data = {
            "dataset_version": "large_discrete_v1",
            "dataset_seed": np.int64(dataset_seed),
            "split": "test_empirical",
            "pair_id": np.int64(-1), "replicate_id": np.int64(0),
            **graph, **dynamics,
        }
        validate_discrete_sample(data, name, dataset_seed, seeds[name])
        relative = f"test_empirical/empirical/{name}.npz"
        save_npz(output_dir / relative, data)
        statistics[name] = graph_summary(graph)
        save_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--graph-dir", type=Path, default=DEFAULT_GRAPH_DIR)
    parser.add_argument("--seed", type=int, default=DATASET_SEED)
    parser.add_argument("--network", choices=NETWORKS)
    parser.add_argument("--resume", action="store_true", help="Validate completed networks and generate only missing ones")
    args = parser.parse_args()
    generate_dataset(args.raw_dir, args.output_dir, args.graph_dir, args.seed, args.network, args.resume)


if __name__ == "__main__":
    main()
