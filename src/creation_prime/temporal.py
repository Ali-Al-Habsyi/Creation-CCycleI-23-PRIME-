"""Learn synchronized lagged graph dynamics and forecast without future labels."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .benchmark import mean_training
from .checkpoint import json_file, save
from .dataset import Samples, Splits, generator, teacher
from .metrics import paired_gain, score
from .model import Crystal
from .schema import Graph
from .solve import SolverOptions, infer
from .topology import make_graph
from .training import Training, train


@dataclass(frozen=True)
class Sequences:
    inputs: Tensor
    states: Tensor

    def __post_init__(self) -> None:
        if self.inputs.ndim != 3 or self.states.ndim != 3 or self.inputs.shape[:2] != self.states.shape[:2]:
            raise ValueError("Sequence tensors must share episode and tick coordinates")
        if min(self.inputs.shape) < 1 or self.states.shape[-1] < 1:
            raise ValueError("Empty temporal samples")
        if self.inputs.device != self.states.device or self.inputs.dtype != self.states.dtype:
            raise ValueError("Temporal inputs and states must use matching tensor types")
        if not torch.isfinite(self.inputs).all() or not torch.isfinite(self.states).all():
            raise ValueError("Temporal samples require finite values")


@dataclass(frozen=True)
class Lagged:
    base: Graph
    history: int = 2

    def __post_init__(self) -> None:
        if type(self.history) is not int or self.history < 1:
            raise ValueError("At least one positive integral lag is required")

    def graph(self) -> Graph:
        # Lags are an additional exogenous channel for that tick's coupled fixed point.
        nodes = tuple(
            replace(node, drive=node.drive + self.history * node.width, encoder="linear", steps=1)
            for node in self.base.nodes
        )
        return Graph(nodes, self.base.edges, self.base.name + "-lags", {
            **self.base.metadata, "past_steps": self.history,
        })

    def pack(self, drive: Tensor, past: Tensor) -> Tensor:
        if drive.ndim != 2 or drive.shape[1] != self.base.drive_width:
            raise ValueError("Exogenous temporal input has the wrong width")
        if past.shape != (len(drive), self.history, self.base.state_width):
            raise ValueError("Incoming state history has the wrong layout")
        values = []
        for node in self.base.nodes:
            controls = drive[:, self.base.drive_slices[node.id]]
            lags = past[:, :, self.base.state_slices[node.id]].reshape(len(drive), -1)
            values.extend((controls, lags))
        return torch.cat(values, dim=1)

    def flatten(self, sequence: Sequences) -> Samples:
        if sequence.states.shape[1] <= self.history:
            raise ValueError("A sequence needs at least one prediction beyond its context")
        past = sequence.states
        examples = [
            self.pack(sequence.inputs[:, t], past[:, t - self.history:t])
            for t in range(self.history, past.shape[1])
        ]
        x = torch.stack(examples, dim=1).flatten(0, 1)
        labels = past[:, self.history:].flatten(0, 1)
        return Samples(x, labels, torch.ones_like(labels, dtype=torch.bool))


@torch.no_grad()
def rollout(model: Crystal, layout: Lagged, exogenous: Tensor, context: Tensor) -> Tensor:
    if model.graph != layout.graph():
        raise ValueError("Forecast layout and fitted topology differ")
    if exogenous.ndim != 3 or exogenous.shape[-1] != layout.base.drive_width or not exogenous.shape[1]:
        raise ValueError("Future exogenous trajectory must have a positive length and the declared shape")
    history = context
    stacked = []
    for signal in exogenous.unbind(dim=1):
        drives = layout.pack(signal, history)
        update = infer(model, drives).state
        stacked.append(update)
        history = torch.cat((history[:, 1:], update[:, None]), dim=1)
    return torch.stack(stacked, dim=1)


@torch.no_grad()
def create(layout: Lagged, model: Crystal, seed: int, *, episodes: int, ticks: int) -> Sequences:
    rng = generator(seed, 701)
    if episodes < 1 or ticks <= layout.history:
        raise ValueError("Use positive episode count and more ticks than lags")
    white = torch.randn(episodes, ticks, layout.base.drive_width, generator=rng) * 0.58
    for t in range(1, ticks):
        white[:, t] += 0.40 * white[:, t - 1]
    past = torch.zeros(episodes, layout.history, layout.base.state_width)
    out = []
    for x in white.unbind(dim=1):
        state = infer(model, layout.pack(x, past), SolverOptions(tolerance=3e-6)).state
        out.append(state)
        past = torch.cat((past[:, 1:], state[:, None]), dim=1)
    return Sequences(white, torch.stack(out, dim=1))


def fit_var(samples: Samples, alpha: float = 0.02) -> Tensor:
    x = torch.cat((torch.ones(len(samples.drives), 1), samples.drives), dim=1).double()
    y = samples.targets.double()
    eye = torch.eye(x.shape[1], dtype=x.dtype)
    eye[0, 0] = 0
    return torch.linalg.solve(x.T @ x + alpha * eye, x.T @ y)


def var_forecast(coefficients: Tensor, layout: Lagged, exogenous: Tensor, history: Tensor) -> Tensor:
    forecasts = []
    for signal in exogenous.unbind(dim=1):
        design = layout.pack(signal, history)
        affine = torch.cat((torch.ones(len(design), 1), design), dim=1)
        prediction = (affine.double() @ coefficients).float().clamp(-1, 1)
        forecasts.append(prediction)
        history = torch.cat((history[:, 1:], prediction[:, None]), dim=1)
    return torch.stack(forecasts, dim=1)


def summarize(predictions: dict[str, Tensor], target: Tensor, train_mean: Tensor) -> dict:
    grouped = {}
    raw = {}
    for name, prediction in predictions.items():
        errors = (prediction - target).square().mean(dim=(1, 2)).double().numpy()
        raw[name] = errors
        actual = target.flatten(0, 1)
        samples = Samples(
            torch.zeros(len(actual), 1), actual, torch.ones_like(actual, dtype=torch.bool),
        )
        grouped[name] = {
            **score(prediction.flatten(0, 1), samples, train_mean),
            "mse_by_lead": (prediction - target).square().mean(dim=(0, 2)).tolist(),
            "per_episode_mse": errors.tolist(),
        }
    return {
        "accuracy": grouped,
        "paired_vs_crystal": {
            name: paired_gain(raw["crystal"], error) for name, error in raw.items() if name != "crystal"
        },
    }


def temporal_experiment(out: Path, *, quick: bool = False) -> dict:
    payload = {}
    for count, pattern in ((4, "ring"), (8, "clustered")):
        name = f"{pattern}-{count}"
        layout = Lagged(make_graph(count, pattern, name=name), 2)
        structure = layout.graph()
        seed = 309 + count
        truth = teacher(structure, seed)
        amounts = (12, 4, 8) if quick else (60, 18, 42)
        ticks = 6 if quick else 16
        parts = [
            create(layout, truth, seed + 400 + i, episodes=size, ticks=ticks)
            for i, size in enumerate(amounts)
        ]
        data = Splits(*(layout.flatten(part) for part in parts))
        torch.manual_seed(seed + 991)
        model = Crystal(structure)
        result = train(model, data, Training(
            warmup=14 if quick else 180, refinement=5 if quick else 25,
            validation_every=10 if quick else 20, seed=seed + 795,
        ))
        future = parts[2].inputs[:, layout.history:]
        initial = parts[2].states[:, :layout.history]
        goal = parts[2].states[:, layout.history:]
        fitted = rollout(model, layout, future, initial)
        predictions = {
            "crystal": fitted, "ridge_var": var_forecast(fit_var(data.train), layout, future, initial),
            "persistence": initial[:, -1:, :].expand_as(fitted),
        }
        payload[name] = {
            "seed": seed, "lags": layout.history, "episodes": list(amounts), "lead_steps": ticks - layout.history,
            "training": result, **summarize(predictions, goal, mean_training(data.train)),
        }
        save(out / f"{name}.pt", model)
    json_file(out / "summary.json", payload)
    return payload
