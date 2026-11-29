"""Finite active observation over data nodes with Gaussian uncertainty."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .checkpoint import json_file
from .dataset import teacher
from .metrics import paired_gain
from .schema import Graph
from .solve import infer
from .topology import adjacency, make_graph


@dataclass(frozen=True)
class Belief:
    mean: np.ndarray
    covariance: np.ndarray

    @classmethod
    def from_examples(cls, training: np.ndarray, ridge: float = 0.015) -> "Belief":
        if training.ndim != 2 or min(training.shape) < 2 or ridge <= 0 or not np.isfinite(training).all():
            raise ValueError("Supply a finite nonempty sample matrix and positive covariance ridge")
        covariance = np.cov(training, rowvar=False)
        covariance += ridge * np.eye(training.shape[1]) * np.trace(covariance) / training.shape[1]
        return cls(training.mean(axis=0), covariance)

    def condition(
        self, indices: np.ndarray, noise: float, observed: np.ndarray | None = None,
    ) -> "Belief":
        """Condition on an independent noisy view, or forecast just its covariance."""
        selected = self.covariance[:, indices]
        system = self.covariance[np.ix_(indices, indices)] + noise**2 * np.eye(len(indices))
        gain = np.linalg.solve(system, selected.T).T
        mean = self.mean if observed is None else self.mean + gain @ (observed - self.mean[indices])
        covariance = self.covariance - gain @ selected.T
        covariance = (covariance + covariance.T) / 2
        return Belief(mean, covariance)

    def risk(self, indices: np.ndarray) -> float:
        return float(np.mean(self.covariance.diagonal()[indices]))


@dataclass(frozen=True)
class SensorRules:
    origin: str
    targets: tuple[str, ...]
    noise: float = 0.10
    move_cost: float = 0.0002
    steps: int = 5
    lookahead: int = 2

    def validate(self, graph: Graph) -> None:
        nodes = set(graph.node_by_id)
        if not self.targets or set(self.targets) - nodes or len(set(self.targets)) != len(self.targets):
            raise ValueError("Choose distinct targets declared in the graph")
        if self.origin not in nodes or self.origin in self.targets:
            raise ValueError("The starting node must be observable and outside the targets")
        if not 1 <= self.lookahead <= 4 or not 1 <= self.steps or self.noise <= 0 or self.move_cost < 0:
            raise ValueError("Invalid planning depth, episode budget, or sensor cost")


class Navigator:
    """Choose only observable graph neighbors. Target labels are evaluator-only."""

    def __init__(self, graph: Graph, rules: SensorRules):
        rules.validate(graph)
        self.rules = rules
        self.graph = graph
        self.index = {
            name: np.arange(segment.start, segment.stop)
            for name, segment in graph.state_slices.items()
        }
        self.target = np.concatenate([self.index[name] for name in rules.targets])
        self.options = {
            name: tuple(sorted({name, *choices} - set(rules.targets)))
            for name, choices in adjacency(graph).items() if name not in rules.targets
        }

    def estimate(self, belief: Belief, node: str, sample: np.ndarray | None = None) -> Belief:
        return belief.condition(self.index[node], self.rules.noise, sample)

    def plan(self, position: str, belief: Belief, horizon: int) -> tuple[float, str]:
        """Enumerate the given horizon and minimize forecast terminal risk plus motion fees."""
        if not 1 <= horizon <= self.rules.lookahead:
            raise ValueError("Invalid decision horizon")
        return self._search(position, belief, horizon)

    def _search(self, position: str, belief: Belief, remaining: int) -> tuple[float, str]:
        candidates = []
        for destination in self.options[position]:
            updated = self.estimate(belief, destination)
            charge = self.rules.move_cost * (position != destination)
            tail = self._search(destination, updated, remaining - 1)[0] if remaining > 1 else updated.risk(self.target)
            candidates.append((tail + charge, destination))
        return min(candidates)


def trajectory(
    navigator: Navigator, prior: Belief, truth: np.ndarray, noise: np.ndarray, policy: str,
    rng: np.random.Generator,
) -> tuple[dict, list[dict]]:
    if policy not in {"lookahead", "greedy", "stay", "random", "prior"}:
        raise ValueError("Unknown active sensing policy")
    sensor = navigator.rules
    current, belief = sensor.origin, prior
    motion, trace = 0, []
    for step in range(sensor.steps):
        if policy == "prior":
            chosen = current
        elif policy == "random":
            chosen = str(rng.choice(navigator.options[current]))
        elif policy == "stay":
            chosen = current
        else:
            depth = min(sensor.lookahead, sensor.steps - step) if policy == "lookahead" else 1
            _, chosen = navigator.plan(current, belief, depth)
        if policy != "prior":
            index = navigator.index[chosen]
            belief = navigator.estimate(belief, chosen, truth[index] + noise[step, index])
        motion += chosen != current
        current = chosen
        mse = float(np.mean((belief.mean[navigator.target] - truth[navigator.target])**2))
        trace.append({
            "step": step + 1, "observed": chosen if policy != "prior" else None,
            "belief_risk": belief.risk(navigator.target), "test_mse": mse,
        })
    return {"mse": mse, "motion": motion, "cost": mse + motion * sensor.move_cost}, trace


def _linked_state(graph: Graph, seed: int, rows: Sequence[int]) -> list[np.ndarray]:
    model = teacher(graph, seed)
    topology_rng = np.random.default_rng([seed, 5])
    loading = topology_rng.normal(0, 0.56, size=(4, graph.drive_width))
    splits = []
    for index, n in enumerate(rows):
        rng = np.random.default_rng([seed, 61, index])
        shared = rng.normal(size=(n, 4))
        independent = rng.normal(0, 0.12, size=(n, graph.drive_width))
        x = torch.from_numpy((shared @ loading + independent).astype(np.float32))
        value = infer(model, x).state.double().numpy()
        splits.append(value)
    return splits


def sensing_experiment(out: Path, *, quick: bool = False) -> dict:
    results, episodes = {}, []
    for count, pattern in ((5, "bidirectional"), (9, "clustered"), (15, "clustered")):
        graph = make_graph(count, pattern, width=2, drive=3)
        rules = SensorRules("D1", (f"D{count - 1}", f"D{count}"), steps=3 if quick else 5)
        nav = Navigator(graph, rules)
        training, testing = _linked_state(graph, 86 + count, (250, 8) if quick else (1500, 240))
        prior = Belief.from_examples(training)
        metrics, traces = {}, {}
        noise = np.random.default_rng([count, 281]).normal(
            0, rules.noise, size=(len(testing), rules.steps, graph.state_width),
        )
        for policy in ("lookahead", "greedy", "stay", "random", "prior"):
            rng = np.random.default_rng([count, 17])
            measured = []
            for index, target in enumerate(testing):
                outcome, path = trajectory(nav, prior, target, noise[index], policy, rng)
                measured.append(outcome)
                if not index:
                    traces[policy] = path
                episodes.append({"nodes": count, "policy": policy, "episode": index, **outcome})
            metrics[policy] = measured
        statistics = {}
        lookahead = np.array([row["cost"] for row in metrics["lookahead"]])
        for policy, held in metrics.items():
            values = {key: float(np.mean([row[key] for row in held])) for key in held[0]}
            values["paired_vs_lookahead"] = paired_gain(
                lookahead, np.array([row["cost"] for row in held]),
            )
            statistics[policy] = values
        results[f"{pattern}-{count}"] = {
            "train_scenarios": len(training), "test_scenarios": len(testing), "scored_nodes": rules.targets,
            "steps": rules.steps, "noise": rules.noise, "move_cost": rules.move_cost,
            "test": statistics, "first_scenario_traces": traces,
        }
    json_file(out / "summary.json", results)
    json_file(out / "episodes.json", episodes)
    return results
