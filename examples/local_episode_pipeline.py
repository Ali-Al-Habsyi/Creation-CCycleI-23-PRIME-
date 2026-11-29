"""Reproduce an episode-wise CSV data pipeline with masked state measurements."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from pathlib import Path
import csv

import numpy as np
import torch
from torch import Tensor

from creation_prime.benchmark import mean_training
from creation_prime.checkpoint import json_file, save
from creation_prime.dataset import Samples, Splits, load_csv, save_csv, teacher
from creation_prime.metrics import paired_gain, score
from creation_prime.model import Crystal
from creation_prime.observations import condition, hidden_mse, residual_law, whole_node_mask
from creation_prime.schema import Graph
from creation_prime.solve import Clamped, infer
from creation_prime.synchronize import PARTITIONS, ingest, local_columns
from creation_prime.training import Training, train


@dataclass(frozen=True)
class Episodes:
    """A fixture with repeated measurements from each episode-level environment."""

    drives: Tensor
    clean: Tensor
    uncertain_targets: Tensor
    recorded: Tensor

    @property
    def length(self) -> int:
        return self.drives.shape[1]

    @property
    def size(self) -> int:
        return self.drives.shape[0]

    def as_samples(self) -> Samples:
        inputs = self.drives.flatten(0, 1)
        states = self.clean.flatten(0, 1)
        return Samples(inputs, states, torch.ones_like(states, dtype=torch.bool))


def synthetic_episodes(graph: Graph, count: int, ticks: int, seed: int) -> Episodes:
    if min(count, ticks) < 1:
        raise ValueError("Generate a positive number of episodes and ticks")
    rng = torch.Generator().manual_seed(seed)
    environmental_offset = 0.30 * torch.randn(count, 1, graph.drive_width, generator=rng)
    shocks = 0.85 * torch.randn(count, ticks, graph.drive_width, generator=rng)
    drives = environmental_offset + shocks
    simulator = teacher(graph, 17008)
    state = torch.cat([infer(simulator, batch).state for batch in drives.flatten(0, 1).split(192)])
    clean = state.reshape(count, ticks, graph.state_width)
    noisy = clean + 0.002 * torch.randn(clean.shape, generator=rng)
    recorded = torch.rand(clean.shape, generator=rng) >= 0.12
    recorded[:, :, 0] = True
    return Episodes(drives, clean, noisy, recorded)


def write_local_tables(episodes: Episodes, graph: Graph, target: Path, seed: int) -> dict[str, Path]:
    """Emit independent, deliberately differently ordered node tables."""
    target.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    domain_files = {}
    for node in graph.nodes:
        path = target / f"{node.id}.csv"
        domain_files[node.id] = path
        xcolumns, ycolumns = local_columns(node)
        inputs = episodes.drives[:, :, graph.drive_slices[node.id]].tolist()
        outputs = episodes.uncertain_targets[:, :, graph.state_slices[node.id]].tolist()
        masks = episodes.recorded[:, :, graph.state_slices[node.id]].tolist()
        order = rng.permutation(episodes.size * episodes.length)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("episode", "tick", *xcolumns, *ycolumns))
            for row in order:
                episode, tick = divmod(int(row), episodes.length)
                measured = [value if keep else "" for value, keep in zip(outputs[episode][tick], masks[episode][tick])]
                writer.writerow([f"episode-{episode:04}", tick, *inputs[episode][tick], *measured])
    return domain_files


def learning_example(graph: Graph, output: Path, seed: int, *, quick: bool) -> dict:
    if len(graph.nodes) < 2:
        raise ValueError("The local completion example needs at least two data nodes")
    original = synthetic_episodes(graph, 18 if quick else 125, 10, seed)
    destination = output / "workspace"
    files = write_local_tables(original, graph, destination / "domains", seed + 13)
    json_file(destination / "graph.json", asdict(graph))
    json_file(destination / "manifest.json", {"tables": {k: v.relative_to(destination).as_posix() for k, v in files.items()}})
    merged = destination / "wide"
    alignment = ingest(graph, files, merged, seed=seed + 25)
    loaded = Splits(*(load_csv(merged / f"{name}.csv", graph) for name in PARTITIONS))
    torch.manual_seed(seed + 33)
    learner = Crystal(graph)
    settings = (Training(warmup=10, refinement=3, validation_every=5, seed=seed + 33)
                if quick else Training(warmup=320, refinement=60, seed=seed + 33))
    fit = train(learner, loaded, settings)
    save(output / "local-model.pt", learner)

    # Calibration and prediction episodes are generated independently from all fit or selection rows.
    calibration = synthetic_episodes(graph, 7 if quick else 32, 10, seed + 901).as_samples()
    holdout = synthetic_episodes(graph, 8 if quick else 35, 10, seed + 1001).as_samples()
    baseline = infer(learner, holdout.drives).state
    calibration_prediction = infer(learner, calibration.drives).state
    law = residual_law(calibration_prediction, calibration)
    rng = torch.Generator().manual_seed(seed + 99)
    visible = whole_node_mask(graph, len(holdout.drives), 0.35, rng)
    sensor_noise = 0.012
    observed = holdout.targets + sensor_noise * torch.randn(holdout.targets.shape, generator=rng)
    measured = Clamped(torch.where(visible, observed, torch.nan), visible)
    predicted = condition(baseline, law, measured, sensor_noise ** 2)
    save_csv(destination / "calibration.csv", graph, calibration)
    save_csv(destination / "observed.csv", graph, Samples(holdout.drives, observed, visible))
    techniques = {"unconditioned": baseline, "conditional": predicted.mean}
    accuracy = {
        label: hidden_mse(value, holdout, visible, per_scenario=True).double().numpy()
        for label, value in techniques.items()
    }
    # Rows within an episode share an environmental offset. Resample independent episode means.
    ticks = 10
    before = accuracy["unconditioned"].reshape(-1, ticks).mean(axis=1)
    after = accuracy["conditional"].reshape(-1, ticks).mean(axis=1)
    result = {
        "graph": {"name": graph.name, "nodes": len(graph.nodes), "interlinks": len(graph.edges)},
        "seed": seed, "quick": quick, "alignment": alignment,
        "training": {key: fit[key] for key in ("best_step", "validation_mse", "parameters")},
        "alignment_test": score(infer(learner, loaded.test.drives).state, loaded.test, mean_training(loaded.train)),
        "independent_inputs_only": score(baseline, holdout, mean_training(loaded.train)),
        "conditioning": {
            "calibration_rows": len(calibration.drives), "test_rows": len(holdout.drives), "ticks_per_episode": ticks,
            "hidden_mse_unconditioned": float(before.mean()), "hidden_mse_conditional": float(after.mean()),
            "paired_episode_gain": paired_gain(after, before), "measurement_fraction": float(visible.float().mean()),
            "sensor_sigma": sensor_noise,
        },
    }
    json_file(output / "summary.json", result)
    return result


def parser() -> ArgumentParser:
    root = ArgumentParser(description=__doc__)
    root.add_argument("--graph", type=Path, default=Path("examples/heterogeneous.json"))
    root.add_argument("--output", type=Path, required=True)
    root.add_argument("--seed", type=int, default=1270)
    root.add_argument("--quick", action="store_true")
    return root


def main() -> None:
    args = parser().parse_args()
    torch.set_num_threads(1)
    result = learning_example(Graph.load(args.graph), args.output, args.seed, quick=args.quick)
    metric = result["independent_inputs_only"]["normalized_rmse"]
    print(f"Independent heldout NRMSE {metric:.4f}")


if __name__ == "__main__":
    main()
