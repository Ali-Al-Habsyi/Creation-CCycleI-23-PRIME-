"""Reproducible graph inference suites and paired held-out comparisons."""

from dataclasses import asdict, dataclass
from pathlib import Path
import csv
import platform

import numpy as np
import torch
from torch import Tensor, nn

from .checkpoint import json_file, save
from .dataset import Samples, Splits, generator, synthetic
from .metrics import measured_loss, paired_gain, scenario_errors, score
from .model import Crystal
from .solve import infer
from .topology import describe, make_graph
from .training import Training, predict, train


@dataclass(frozen=True)
class Case:
    label: str
    count: int
    pattern: str
    merge: str
    hidden: tuple[int, ...] = ()
    encoders: tuple[str, ...] = ("linear",)
    share: bool = False


CASES = (
    Case("ring3", 3, "ring", "concat"),
    Case("complete5", 5, "complete", "concat", share=True),
    Case("mixed8", 8, "clustered", "mixed", (3,)),
    Case("bidirectional12", 12, "bidirectional", "gated", share=True),
    Case("sensor6", 6, "ring", "concat", encoders=("conv", "gru", "attention")),
    Case("ring32", 32, "ring", "concat", share=True),
)
GOAL_NRMSE = 0.15


def mean_training(train_samples: Samples) -> Tensor:
    values = torch.where(train_samples.mask, train_samples.targets, 0.0)
    return values.sum(dim=0) / train_samples.mask.sum(dim=0).clamp_min(1)


@torch.no_grad()
def ridge(splits: Splits, alpha: float = 0.02) -> Tensor:
    """Fit a dense global linear control on the same training targets."""
    x = splits.train.drives
    affine = torch.cat((torch.ones(len(x), 1), x), dim=1).double()
    test = torch.cat((torch.ones(len(splits.test.drives), 1), splits.test.drives), dim=1).double()
    penalty = alpha * torch.eye(x.shape[1] + 1, dtype=affine.dtype)
    penalty[0, 0] = 0
    predictions = []
    for target, mask in zip(splits.train.targets.T, splits.train.mask.T):
        design = affine[mask]
        normal = design.T @ design + penalty
        if not len(design):
            predictions.append(torch.zeros(len(test), dtype=test.dtype))
            continue
        fit = torch.linalg.solve(normal, design.T @ target[mask].double())
        predictions.append(test @ fit)
    return torch.stack(predictions, dim=1).float()


def dense_control(splits: Splits, seed: int, steps: int) -> Tensor:
    """Fit a parameter-rich direct MLP on every drive coordinate."""
    train_set = splits.train
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(train_set.drives.shape[1], 96), nn.SiLU(),
            nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, train_set.targets.shape[1]), nn.Tanh(),
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.008)
    rng = generator(seed, 20)
    best = None
    best_loss = float("inf")
    for step in range(steps):
        ids = torch.randint(len(train_set.drives), (96,), generator=rng)
        part = train_set.select(ids)
        optimizer.zero_grad()
        loss = measured_loss(model(part.drives), part)
        loss.backward()
        optimizer.step()
        if step % 20 == 0 or step + 1 == steps:
            with torch.no_grad():
                validation_loss = float(measured_loss(model(splits.validation.drives), splits.validation))
                if validation_loss < best_loss:
                    best_loss = validation_loss
                    best = {name: value.clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best)
    with torch.no_grad():
        return model(splits.test.drives)


def local_control(graph, splits: Splits, seed: int, steps: int) -> Tensor:
    """Train one nonlinear drive-only predictor per node, with no messages."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        models = nn.ModuleList(
            nn.Sequential(nn.Linear(node.drive, 16), nn.Tanh(), nn.Linear(16, node.width), nn.Tanh())
            for node in graph.nodes
        )
    optimizer = torch.optim.Adam(models.parameters(), lr=0.012)
    rng = generator(seed, 21)

    def forecast(drives: Tensor) -> Tensor:
        return torch.cat([
            model(drives[:, graph.drive_slices[node.id]]) for node, model in zip(graph.nodes, models)
        ], dim=1)

    for _ in range(steps):
        ids = torch.randint(len(splits.train.drives), (96,), generator=rng)
        batch = splits.train.select(ids)
        optimizer.zero_grad()
        loss = measured_loss(forecast(batch.drives), batch)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return forecast(splits.test.drives)


def run_case(case: Case, seed: int, out: Path, *, quick: bool) -> tuple[dict, list[dict]]:
    graph = make_graph(
        case.count, case.pattern, mode=case.merge, hidden=case.hidden, encoders=case.encoders,
        share=case.share, name=case.label, groups=3,
    )
    return run_graph(graph, seed, out, quick=quick)


def run_graph(
    graph, seed: int, out: Path, *, quick: bool = False, configuration: Training | None = None,
) -> tuple[dict, list[dict]]:
    data = synthetic(
        graph, seed + 3000, seed + 8000,
        sizes=(120, 40, 60) if quick else (880, 160, 320),
    )
    settings = configuration or (
        Training(warmup=12, refinement=4, validation_every=4, seed=seed) if quick else Training(seed=seed)
    )
    torch.manual_seed(seed)
    model = Crystal(graph)
    initial = predict(model, data.test)
    fit = train(model, data, settings)
    train_mean = mean_training(data.train)
    with torch.no_grad():
        solve = infer(model, data.test.drives)
    predictions = {
        "crystal": solve.state,
        "initial": initial,
        "mean": train_mean.expand_as(solve.state),
        "local": local_control(graph, data, seed + 19, 12 if quick else 240),
        "ridge": ridge(data),
        "dense": dense_control(data, seed + 18, 12 if quick else 300),
    }
    all_errors = {name: scenario_errors(values, data.test) for name, values in predictions.items()}
    outcomes = {name: score(values, data.test, train_mean) for name, values in predictions.items()}
    tests = {
        name: paired_gain(all_errors["crystal"], error) for name, error in all_errors.items() if name != "crystal"
    }
    rows = []
    for i in range(len(data.test.drives)):
        rows.append({
            "case": graph.name, "seed": seed, "scenario": i,
            **{name: float(error[i]) for name, error in all_errors.items()},
        })
    stem = f"{graph.name}-{seed}"
    save(out / "checkpoints" / f"{stem}.pt", model)
    json_file(out / "runs" / f"{stem}.json", {
        "graph": describe(graph), "topology": asdict(graph), "training_settings": asdict(settings),
        "scores": outcomes, "paired_mse_reduction": tests, "training": fit,
        "solver": {
            "iterations": solve.iterations,
            "max_residual": float(solve.residual.max()),
            "max_certified_error": float(solve.certified_error.max()),
        },
    })
    overview = {
        "case": graph.name, "seed": seed, **describe(graph),
        "normalized_rmse_goal": GOAL_NRMSE,
        "meets_goal": outcomes["crystal"]["normalized_rmse"] <= GOAL_NRMSE,
        "metrics": outcomes, "paired_mse_reduction": tests,
        "params": {key: fit["parameters"][key] for key in (
            "scalars", "changed_scalars", "nonzero_scalars", "tensors", "changed_tensors"
        )},
        "effective_weights": {key: fit["effective_weights"][key] for key in (
            "scalars", "changed_scalars", "nonzero_scalars", "tensors", "changed_tensors"
        )},
        "selected_validation_step": fit["best_step"],
    }
    print(f"{stem}: NRMSE {outcomes['crystal']['normalized_rmse']:.4f}", flush=True)
    return overview, rows


def benchmark(out: Path, seeds: list[int], cases: list[str], *, quick: bool = False) -> dict:
    lookup = {case.label: case for case in CASES}
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct nonnegative benchmark seeds")
    if not cases or set(cases) - set(lookup) or len(set(cases)) != len(cases):
        raise ValueError(f"Choose unique benchmark cases from {list(lookup)}")
    out.mkdir(parents=True, exist_ok=True)
    records, episodes = [], []
    for name in cases:
        for seed in seeds:
            report, rows = run_case(lookup[name], seed, out, quick=quick)
            records.append(report)
            episodes.extend(rows)
    summary = {
        "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
        "torch_threads": torch.get_num_threads(), "quick": quick, "records": records,
    }
    json_file(out / "summary.json", summary)
    with (out / "test-errors.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, episodes[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(episodes)
    return summary
