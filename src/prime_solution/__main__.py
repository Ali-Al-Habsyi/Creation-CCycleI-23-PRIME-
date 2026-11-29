"""Reproduce the original benchmark and run the Prime solution experiments."""

import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import platform
import re

import numpy as np
import torch

from crossdl.experiment import ExperimentConfig, SMOKE_CONFIG, run_experiment
from crossdl.walker import RewardConfig

from .active import FieldDesign, POLICIES, evaluate_policy
from .equilibrium import graph_demo
from .routing import run_routing

UPSTREAM_POLICIES = ("ppo", "random", "stationary_wide", "stationary_focused")
SOURCE_COMMIT = "91bf3f655f70fdc24821dd93e531914dd456beb6"
WEBSITE_COMMIT = "0d0f17c149e93ed54046209737f7a9dd72abc8a2"
BOOTSTRAP_RESAMPLES = 4000


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scenarios(seed: int, config: ExperimentConfig) -> tuple:
    """Recover the original scenario split and verify PPO training did not reuse holdouts."""
    rng = np.random.default_rng(seed)
    count = config.training_episodes + config.validation_episodes + config.test_episodes
    all_seeds = rng.choice(2**32, count, replace=False).tolist()
    train_end = config.training_episodes
    val_end = train_end + config.validation_episodes
    observer_seed, walker_seed, star_seed = rng.integers(2**32, size=3).tolist()
    policy_rng = np.random.default_rng([walker_seed, 2])
    ppo_seeds = set(policy_rng.integers(
        0, 2**32, size=config.ppo_updates * config.ppo_batch_episodes
    ).tolist())
    if ppo_seeds.intersection(all_seeds[train_end:]):
        raise ValueError(f"Upstream PPO training and validation/test scenarios overlap for seed {seed}")
    return (
        all_seeds[:train_end], all_seeds[train_end:val_end], all_seeds[val_end:],
        observer_seed, star_seed,
    )


def paired_gain(candidate: list[dict], baseline: list[dict]) -> dict:
    """Estimate uncertainty by resampling paired independent simulator scenarios."""
    keys = ("experiment_seed", "scenario_seed")
    first = [tuple(row[key] for key in keys) for row in candidate]
    second = [tuple(row[key] for key in keys) for row in baseline]
    if first != second or len(set(first)) != len(first) or not first:
        raise ValueError("Candidate and baseline must share unique paired scenarios")
    differences = np.array([a["return"] - b["return"] for a, b in zip(candidate, baseline)])
    rng = np.random.default_rng(2026)
    indices = rng.integers(len(differences), size=(BOOTSTRAP_RESAMPLES, len(differences)))
    interval = np.quantile(differences[indices].mean(axis=1), [0.025, 0.975])
    return {
        "episodes": len(first),
        "mean_return_gain": float(differences.mean()),
        "percentile_95_interval": interval.tolist(),
    }


def website_returns(path: Path) -> dict:
    """Read the original website's two published policy tables."""
    content = path.read_text(encoding="utf-8")
    panels = re.findall(r'<div class="metric-panel" id="metric-([23])d">(.*?)</div>', content, re.S)
    if sorted(dimension for dimension, _ in panels) != ["2", "3"]:
        raise ValueError("Expected both policy comparison panels from the pinned site")
    scores = {}
    for dimension, panel in panels:
        rows = re.findall(r'<th scope="row">(.*?)</th><td>([^<]+)</td><td>([^<]+)</td>', panel)
        labels = [re.sub(r"<[^>]*>", "", label).strip().lower().replace(" ", "_") for label, *_ in rows]
        if labels != ["ppo", "random_actions", "stationary_wide", "stationary_focused"]:
            raise ValueError("Unexpected website policy table rows")
        for policy, (_, first, second) in zip(UPSTREAM_POLICIES, rows):
            for seed, value in zip((7, 23), (first, second)):
                scores[int(dimension), seed, policy] = float(value.replace("−", "-"))
    return scores


def run(
    output: Path,
    seeds: list[int],
    dimensions: list[int],
    config: ExperimentConfig,
    *,
    upstream: Path | None = None,
    website: Path | None = None,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "upstream").mkdir(exist_ok=True)
    published = website_returns(website) if website else {}
    website_rows, episode_rows, reports = [], [], []
    all_routes = {}
    for dimension in dimensions:
        current = replace(config, world=replace(config.world, dimensions=dimension))
        design = FieldDesign(current.world)
        for seed in seeds:
            label = f"{dimension}d-{seed}"
            filename = f"{label}.json"
            train, validation, test, observer_seed, star_seed = scenarios(seed, current)
            report = (
                json.loads((upstream / filename).read_text(encoding="utf-8"))
                if upstream else run_experiment(seed, current)
            )
            if (report["config"] != asdict(current) or report["seed"] != seed
                    or report["walker"]["trajectory_seed"] != test[0]):
                raise ValueError(f"Upstream report configuration or scenario mismatch for {label}")
            write_json(output / "upstream" / filename, report)

            earlier = {name: values["mean_return"] for name, values in report["walker"]["held_out"].items()}
            for policy, rerun in earlier.items():
                previous = published.get((dimension, seed, policy))
                if previous is not None:
                    website_rows.append({
                        "dimensions": dimension, "experiment_seed": seed, "policy": policy,
                        "website_mean_return": previous, "rerun_mean_return": rerun,
                        "difference": rerun - previous,
                    })
            means = {}
            for policy in POLICIES:
                rows = evaluate_policy(design, test, policy)
                episode_rows.extend(
                    {"dimensions": dimension, "experiment_seed": seed, "policy": policy, **row}
                    for row in rows
                )
                means[policy] = {
                    key: float(np.mean([row[key] for row in rows]))
                    for key in rows[0] if key != "scenario_seed"
                }
            reports.append({
                "dimensions": dimension,
                "experiment_seed": seed,
                "test_episodes": len(test),
                "upstream_mean_returns": earlier,
                "upstream_observer_held_out": report["observer"]["held_out"],
                "new_observer_policy_means": means,
            })
            all_routes[label] = run_routing(
                current, report["observer"]["selected"], train, validation, test,
                observer_seed, star_seed,
            )
            print(f"Completed {label}", flush=True)

    paired = {}
    for dimension in dimensions:
        by_policy = {
            policy: [row for row in episode_rows if row["dimensions"] == dimension and row["policy"] == policy]
            for policy in POLICIES
        }
        if len({row["scenario_seed"] for row in by_policy["rollout"]}) != len(by_policy["rollout"]):
            raise ValueError(f"Repeated test scenario across experiment seeds in {dimension}D")
        paired[f"{dimension}d"] = {
            name: paired_gain(by_policy["rollout"], by_policy[name])
            for name in POLICIES if name != "rollout"
        }
    metadata = {
        "source_commit": SOURCE_COMMIT,
        "website_commit": WEBSITE_COMMIT,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "seeds": seeds,
        "dimensions": dimensions,
        "reward": asdict(RewardConfig()),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    }
    write_json(output / "summary.json", {"metadata": metadata, "runs": reports, "paired": paired})
    write_json(output / "routing.json", all_routes)
    write_json(output / "equilibrium.json", graph_demo())
    write_csv(output / "active-episodes.csv", episode_rows)
    if website_rows:
        write_csv(output / "website-comparison.csv", website_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory for measured results")
    parser.add_argument("--seed", type=int, nargs="+", default=[7, 23], help="Experiment seeds")
    parser.add_argument("--dimensions", type=int, choices=(2, 3), nargs="+", default=[2, 3])
    parser.add_argument("--smoke", action="store_true", help="Use the short upstream configuration")
    parser.add_argument("--upstream", type=Path, help="Reuse baseline reports made in this environment")
    parser.add_argument("--website-html", type=Path, help="Pinned GitHub Pages index.html for the audit")
    args = parser.parse_args()
    if len(set(args.seed)) != len(args.seed) or min(args.seed) < 0:
        parser.error("seeds must be unique and nonnegative")
    if len(set(args.dimensions)) != len(args.dimensions):
        parser.error("dimensions must be unique")
    if args.smoke and args.website_html:
        parser.error("the website audit needs the full benchmark configuration")
    torch.set_num_threads(1)
    run(
        args.output, args.seed, args.dimensions, SMOKE_CONFIG if args.smoke else ExperimentConfig(),
        upstream=args.upstream, website=args.website_html,
    )


if __name__ == "__main__":
    main()
