"""Validation-only search over bounded topology and interlink hyperparameters."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import math

import torch

from .benchmark import mean_training
from .checkpoint import json_file, save
from .dataset import Splits, synthetic
from .metrics import score
from .model import Crystal
from .schema import Graph
from .topology import make_graph
from .training import Training, predict, train


@dataclass(frozen=True)
class Search:
    budgets: tuple[int, ...] = (35, 65, 95)
    survival_fraction: float = 0.58
    size_cost: float = 2e-7
    seed: int = 14
    learning_rate: float = 0.019

    def __post_init__(self) -> None:
        if not self.budgets or min(self.budgets) < 1 or any(type(n) is not int for n in self.budgets):
            raise ValueError("Each search rung needs a positive step budget")
        if not 0 < self.survival_fraction <= 1 or self.size_cost < 0 or self.learning_rate <= 0:
            raise ValueError("Invalid survival fraction, parameter fee, or learning rate")


def problem_signature(graph: Graph) -> tuple:
    return tuple((node.id, node.width, node.drive) for node in graph.nodes)


def select(graphs: Sequence[Graph], samples: Splits, options: Search) -> tuple[Crystal, dict, dict[str, Crystal]]:
    """Allocate training by validation performance and keep the actual winning weights."""
    if not graphs or len({graph.name for graph in graphs}) != len(graphs):
        raise ValueError("Supply at least one candidate with a distinct name")
    target = problem_signature(graphs[0])
    if any(problem_signature(graph) != target for graph in graphs):
        raise ValueError("Candidate forecasts must address the same ordered cohorts and dimensions")
    models = {}
    for graph in graphs:
        torch.manual_seed(options.seed)
        models[graph.name] = Crystal(graph)
    live = list(models)
    result = []
    for rung, budget in enumerate(options.budgets):
        records = []
        for name in live:
            model = models[name]
            observed = train(model, samples, Training(
                warmup=budget, refinement=0, rate=options.learning_rate,
                seed=options.seed + rung, validation_every=min(budget, 20),
            ))
            count = sum(p.numel() for p in model.parameters())
            objective = observed["validation_mse"] + options.size_cost * count
            records.append({
                "name": name, "budget": budget, "validation_mse": observed["validation_mse"],
                "sizes": {"nodes": len(model.graph.nodes), "edges": len(model.graph.edges), "parameters": count},
                "objective": objective, "selected_step": observed["best_step"],
            })
        ranked = sorted(records, key=lambda row: (row["objective"], row["name"]))
        keep = max(1, math.ceil(len(live) * options.survival_fraction))
        live = [row["name"] for row in ranked[:keep]]
        result.append({"rung": rung + 1, "candidates": ranked, "survivors": live})
    winner = models[live[0]]
    return winner, {
        "winner": winner.graph.name, "settings": asdict(options), "rungs": result,
    }, models


def assembly_experiment(out: Path, *, quick: bool = False) -> dict:
    results = {}
    grids = {
        "sparse": ("ring", "concat", (), False),
        "paired": ("bidirectional", "gated", (), True),
        "clustered": ("clustered", "mixed", (4,), False),
        "dense": ("complete", "concat", (3,), True),
        "local": ("empty", "mean", (), False),
        "star": ("star", "attention", (), False),
    }
    for count, benchmark in ((5, "ring"), (8, "clustered")):
        ground = make_graph(count, benchmark, width=2, name=f"teacher-{count}")
        data = synthetic(ground, count + 27, count + 599, sizes=(100, 32, 42) if quick else (680, 150, 280))
        learners = [
            make_graph(count, pattern, width=2, mode=combiner, hidden=depth,
                       share=sharing, name=label)
            for label, (pattern, combiner, depth, sharing) in grids.items()
        ]
        settings = Search(budgets=(4, 7, 10) if quick else (36, 54, 86), seed=174 + count)
        winning, report, models = select(learners, data, settings)
        forecast = predict(winning, data.test)
        report["held_out_selected"] = score(forecast, data.test, mean_training(data.train))
        report["held_out_candidates_after_their_own_budget"] = {
            label: score(predict(model, data.test), data.test, mean_training(data.train))
            for label, model in models.items()
        }
        report["teacher_family"] = benchmark
        report["test_samples"] = len(data.test.drives)
        results[str(count)] = report
        save(out / f"winner-{count}.pt", winning)
    json_file(out / "summary.json", results)
    return results
