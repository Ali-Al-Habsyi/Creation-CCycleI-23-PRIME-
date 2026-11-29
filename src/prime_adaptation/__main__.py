"""Benchmark online model comparison on nominal, calibrated, and unseen field shifts."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import platform

import numpy as np

from crossdl.observer import FORECAST_WEIGHT
from crossdl.world import WorldConfig
from prime_solution.active import FieldDesign
from prime_team.__main__ import BOOTSTRAPS, SOURCE_COMMITS, paired_improvement, score_episode
from prime_team.coordinator import ActionCost, Coordinator
from prime_team.simulator import SHIFT_AMPLITUDE, TeamScene, fit_model

from .mixture import MixtureObserver

SEED = 628139
UNSEEN_FREQUENCIES = (3.35, -1.6, 0.7, 0.51)
MODELS = ("nominal", "expanded", "mixture")
SCENES = ("nominal", "calibrated_shift", "unseen_shift")
POLICIES = ("joint", "stationary_wide")
WEIGHT_FIELDS = ("expanded_weight_tick_0", "expanded_weight_tick_3", "expanded_weight_final")
BASELINE_TEAM = "7b719a24a76a752c0e554bf8aa6f26b6b183772e"


class UnseenScene(TeamScene):
    """Add a different mode to the field, keeping the same camera and noise law."""

    def __init__(self, design: FieldDesign, seed: int, *, colocated: bool):
        super().__init__(design, seed, shifted=False, colocated=colocated)
        config = design.config
        axis = np.arange(config.size) * (2 * np.pi / config.size)
        grid = np.meshgrid(*([axis] * config.dimensions), indexing="ij")
        y, x = grid[-2:]
        z = grid[0] if config.dimensions == 3 else 0.0
        time = np.arange(config.horizon + 2).reshape((-1,) + (1,) * config.dimensions)
        fx, fy, fz, rate = UNSEEN_FREQUENCIES
        phase = np.random.default_rng([seed, 9091]).uniform(0, 2 * np.pi)
        self.delta = SHIFT_AMPLITUDE * np.sin(fx * x + fy * y + fz * z + rate * time + phase)
        self.clean += self.delta.reshape(self.clean.shape)


def evaluate(dimension: int, horizon: int, training: list[list[int]], testing: list[int], costs: ActionCost):
    design = FieldDesign(WorldConfig(dimensions=dimension, horizon=horizon))
    models = tuple(fit_model(design, seeds, shifted=bool(index)) for index, seeds in enumerate(training))
    rows, reports = [], {}
    for scene_name in SCENES:
        for policy in POLICIES:
            by_model = {}
            for name in MODELS:
                trials = []
                for index, seed in enumerate(testing):
                    colocated = index % 2 == 0
                    if scene_name == "unseen_shift":
                        scene = UnseenScene(design, seed, colocated=colocated)
                    else:
                        scene = TeamScene(
                            design, seed, shifted=scene_name == "calibrated_shift", colocated=colocated
                        )
                    if name == "mixture":
                        observer = MixtureObserver(design, models)
                    else:
                        model = models[MODELS.index(name)]
                        observer = Coordinator(design, model.mean, model.features)
                    metrics = score_episode(scene, observer, policy, costs)
                    weights = [None] * len(WEIGHT_FIELDS)
                    if name == "mixture":
                        history = observer.weight_history
                        weights = [history[0][1], history[3][1] if horizon >= 3 else None, history[-1][1]]
                    trials.append({"scenario_seed": seed, "colocated_start": colocated, **metrics,
                                   **dict(zip(WEIGHT_FIELDS, weights))})
                by_model[name] = trials
                rows.extend(
                    {"dimensions": dimension, "scene": scene_name, "policy": policy, "model": name, **row}
                    for row in trials
                )
            means = {
                name: {
                    key: float(np.mean([trial[key] for trial in trials]))
                    for key in trials[0]
                    if key not in {"scenario_seed", "colocated_start", *WEIGHT_FIELDS}
                }
                for name, trials in by_model.items()
            }
            adaptive = by_model["mixture"]
            reports[f"{scene_name}/{policy}"] = {
                "means": means,
                "mixture_vs_fixed_model": {
                    name: paired_improvement(adaptive, by_model[name]) for name in MODELS[:2]
                },
                "mean_expanded_weight": {
                    name: float(np.mean([row[name] for row in adaptive]))
                    for name in WEIGHT_FIELDS if adaptive[0][name] is not None
                },
            }
    return rows, {"ranks": [m.features.shape[-1] for m in models], "conditions": reports}


def run(output: Path, dimensions: list[int], calibration: int, test: int, horizon: int) -> None:
    seeds = np.random.default_rng(SEED).choice(2**32, 2 * calibration + test, replace=False).tolist()
    training = [seeds[:calibration], seeds[calibration:2 * calibration]]
    testing = seeds[2 * calibration:]
    costs = ActionCost()
    rows, reports = [], {}
    for dimension in dimensions:
        records, reports[f"{dimension}d"] = evaluate(dimension, horizon, training, testing, costs)
        rows.extend(records)
        print(f"Completed {dimension}D", flush=True)
    summary = {
        "metadata": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "source_commits": {**SOURCE_COMMITS, "TESTTEST3002": BASELINE_TEAM},
            "random_seed": SEED,
            "training_seeds": dict(zip(MODELS[:2], training)),
            "test_seeds": testing,
            "forced_colocated_seeds": testing[::2],
            "shift_amplitude": SHIFT_AMPLITUDE,
            "unseen_mode_coefficients_xyzt": UNSEEN_FREQUENCIES,
            "horizon": horizon,
            "array_size": WorldConfig().size,
            "motion_slip_probability": WorldConfig().slip_probability,
            "forecast_weight": FORECAST_WEIGHT,
            "cost_per_camera": asdict(costs),
            "initial_model_weights": [0.5, 0.5],
            "bootstrap_resamples": BOOTSTRAPS,
        },
        "reports": reports,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dimensions", nargs="+", type=int, choices=(2, 3), default=[2, 3])
    parser.add_argument("--calibration", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=48)
    parser.add_argument("--horizon", type=int, default=10)
    args = parser.parse_args()
    if min(args.calibration, args.episodes) < 2 or args.horizon < 1:
        parser.error("Use at least two calibration and test episodes and a positive horizon")
    if len(set(args.dimensions)) != len(args.dimensions):
        parser.error("Dimensions must be unique")
    run(args.output, args.dimensions, args.calibration, args.episodes, args.horizon)


if __name__ == "__main__":
    main()
