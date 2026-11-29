"""Run the paired multi-observer and transfer benchmark."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import platform

import numpy as np

from crossdl.observer import FORECAST_WEIGHT
from crossdl.world import Lens, WorldConfig, action_index
from prime_solution.active import FieldDesign

from .coordinator import ActionCost, Coordinator
from .identification import identification_demo
from .simulator import RELATIVE_SVD_TOLERANCE, SHIFT_AMPLITUDE, FieldModel, TeamScene, fit_model

SOURCE_COMMITS = {
    "CREATION-CONSTRUCTION-CYCLE-2-PRIME": "91bf3f655f70fdc24821dd93e531914dd456beb6",
    "Ali-Al-Habsyi.github.io": "0d0f17c149e93ed54046209737f7a9dd72abc8a2",
    "TESTTEST3001": "5b8bfa84d2d365d245bc96519bb896d3f3956e1a",
}
SEED = 421038
BOOTSTRAPS = 4000
STATIONARY = {
    "stationary_wide": (Lens.WIDE, Lens.WIDE),
    "stationary_focused": (Lens.FOCUSED, Lens.FOCUSED),
    "stationary_wide_focused": (Lens.WIDE, Lens.FOCUSED),
    "stationary_focused_wide": (Lens.FOCUSED, Lens.WIDE),
}
POLICIES = ("joint", "independent", *STATIONARY)


def episode(
    design: FieldDesign, model: FieldModel, seed: int, policy: str,
    *, shifted: bool, colocated: bool, costs: ActionCost,
) -> dict:
    if policy not in POLICIES:
        raise ValueError(f"Unknown team policy {policy!r}")
    scene = TeamScene(design, seed, shifted=shifted, colocated=colocated)
    observer = Coordinator(design, model.mean, model.features)
    return {"scenario_seed": seed, "colocated_start": colocated, **score_episode(scene, observer, policy, costs)}


def score_episode(scene: TeamScene, observer, policy: str, costs: ActionCost) -> dict:
    """Score an observer with the original team benchmark's action and loss rules."""
    design = scene.design
    observer.update(scene.read())
    reconstruction, forecast, fees = [], [], []
    motion = depth = raw = unique = 0
    for _ in range(design.config.horizon):
        positions = scene.positions
        if policy in STATIONARY:
            actions = tuple(action_index(0, lens) for lens in STATIONARY[policy])
        else:
            actions = observer.choose(positions, costs, joint=policy == "joint")
        readings = scene.step(actions)
        raw_count, unique_count = observer.update(readings)
        raw += raw_count
        unique += unique_count
        tick = scene.tick
        reconstruction.append(np.mean((observer.predict(tick) - scene.clean[tick])**2))
        forecast.append(np.mean((observer.predict(tick + 1) - scene.clean[tick + 1])**2))
        fees.append(float(np.mean(costs.per_camera(np.asarray(actions)))))
        motion += sum(before != after for before, after in zip(positions, scene.positions))
        if design.config.dimensions == 3:
            depth += sum(before[0] != after[0] for before, after in zip(positions, scene.positions))
    mse = float(np.mean(reconstruction))
    next_mse = float(np.mean(forecast))
    cost = float(np.mean(fees))
    return {
        "global_mse": mse,
        "forecast_mse": next_mse,
        "mean_action_cost": cost,
        "objective": mse + FORECAST_WEIGHT * next_mse + cost,
        "actual_move_fraction": motion / (2 * design.config.horizon),
        "depth_move_fraction": depth / (2 * design.config.horizon),
        "duplicate_fraction": (raw - unique) / raw,
    }


def paired_improvement(candidate: list[dict], reference: list[dict]) -> dict:
    """Positive values mean that the candidate reduced the paired objective."""
    if not candidate or [r["scenario_seed"] for r in candidate] != [r["scenario_seed"] for r in reference]:
        raise ValueError("Compare identical sequences of test scenarios")
    gain = np.array([b["objective"] - a["objective"] for a, b in zip(candidate, reference)])
    indices = np.random.default_rng(22237).integers(len(gain), size=(BOOTSTRAPS, len(gain)))
    interval = np.quantile(gain[indices].mean(axis=1), [0.025, 0.975])
    return {
        "scenarios": len(gain),
        "mean_improvement": float(gain.mean()),
        "percentile_95_interval": interval.tolist(),
    }


def evaluate(dimension: int, horizon: int, training: list, testing: list[int], costs: ActionCost) -> tuple:
    design = FieldDesign(WorldConfig(dimensions=dimension, horizon=horizon))
    models = {
        name: fit_model(design, seeds, shifted=name == "expanded")
        for name, seeds in zip(("nominal", "expanded"), training)
    }
    ranks = {name: model.features.shape[-1] for name, model in models.items()}
    rows, conditions, transfer = [], {}, {}
    for world in ("nominal", "shifted"):
        evaluations = {}
        for name, model in models.items():
            data = {
                policy: [
                    episode(
                        design, model, seed, policy, shifted=world == "shifted",
                        colocated=index % 2 == 0, costs=costs,
                    )
                    for index, seed in enumerate(testing)
                ]
                for policy in POLICIES
            }
            evaluations[name] = data
            rows.extend(
                {"dimensions": dimension, "world": world, "model": name, "policy": policy, **result}
                for policy, measurements in data.items() for result in measurements
            )
            metrics = {
                policy: {
                    key: float(np.mean([row[key] for row in measurements]))
                    for key in measurements[0] if key not in {"scenario_seed", "colocated_start"}
                }
                for policy, measurements in data.items()
            }
            conditioned = {
                label: paired_improvement(data["joint"][offset::2], data["independent"][offset::2])
                for offset, label in enumerate(("forced_colocated", "independent_start_draw"))
            }
            conditions[f"{world}/{name}"] = {
                "means": metrics,
                "joint_vs_independent": paired_improvement(data["joint"], data["independent"]),
                "joint_vs_independent_by_start": conditioned,
                "joint_vs_fixed_policies": {
                    policy: paired_improvement(data["joint"], data[policy]) for policy in STATIONARY
                },
            }
        transfer[world] = {
            policy: paired_improvement(evaluations["expanded"][policy], evaluations["nominal"][policy])
            for policy in ("joint", "stationary_wide")
        }
    return rows, {"ranks": ranks, "conditions": conditions, "expanded_vs_nominal": transfer}


def run(output: Path, dimensions: list[int], episodes: int, calibration: int, horizon: int) -> None:
    seeds = np.random.default_rng(SEED).choice(2**32, 2 * calibration + episodes, replace=False).tolist()
    training = seeds[:calibration], seeds[calibration:2 * calibration]
    testing = seeds[2 * calibration:]
    costs = ActionCost()
    rows, reports = [], {}
    for dimension in dimensions:
        data, result = evaluate(dimension, horizon, training, testing, costs)
        rows.extend(data)
        reports[f"{dimension}d"] = result
        print(f"Completed {dimension}D", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "source_commits": SOURCE_COMMITS,
        "scenario_seed": SEED,
        "field_grid_size": WorldConfig().size,
        "slip_probability": WorldConfig().slip_probability,
        "horizon": horizon,
        "calibration_seeds": {"nominal": training[0], "expanded": training[1]},
        "test_seeds": testing,
        "co_located_test_seeds": testing[::2],
        "bootstrap_resamples": BOOTSTRAPS,
        "relative_svd_tolerance": RELATIVE_SVD_TOLERANCE,
        "shift_amplitude": SHIFT_AMPLITUDE,
        "forecast_weight": FORECAST_WEIGHT,
        "action_cost_per_camera": asdict(costs),
    }
    (output / "summary.json").write_text(
        json.dumps({"metadata": metadata, "reports": reports}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output / "identification.json").write_text(
        json.dumps(identification_demo(), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dimensions", type=int, choices=(2, 3), nargs="+", default=[2, 3])
    parser.add_argument("--episodes", type=int, default=48)
    parser.add_argument("--calibration", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=10)
    args = parser.parse_args()
    if args.episodes < 2 or args.calibration < 2 or args.horizon < 1:
        parser.error("provide at least two test and training scenarios and a positive horizon")
    if len(set(args.dimensions)) != len(args.dimensions):
        parser.error("dimensions must be unique")
    run(args.output, args.dimensions, args.episodes, args.calibration, args.horizon)


if __name__ == "__main__":
    main()
