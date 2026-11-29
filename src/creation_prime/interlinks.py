"""Learn typed directional translations and select multi-hop routes on validation data."""

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from .checkpoint import json_file
from .dataset import generator
from .layers import activation
from .schema import Edge, Graph
from .topology import make_graph


@dataclass(frozen=True)
class View:
    data: Tensor
    observed: Tensor

    def __post_init__(self) -> None:
        if self.data.ndim != 2 or not self.data.numel() or self.data.shape != self.observed.shape:
            raise ValueError("A domain needs a nonempty values matrix and an aligned mask")
        if self.observed.dtype != torch.bool or not torch.isfinite(self.data[self.observed]).all():
            raise ValueError("Domain labels require a boolean mask and finite observed values")


@dataclass(frozen=True)
class TranslationSplit:
    train: dict[str, View]
    validation: dict[str, View]
    test: dict[str, View]

    def check(self, graph: Graph) -> None:
        for phase in (self.train, self.validation, self.test):
            if set(phase) != set(graph.node_by_id) or len({len(view.data) for view in phase.values()}) != 1:
                raise ValueError("Domain arrays must use the graph names and synchronized row counts")
            for name, view in phase.items():
                if view.data.shape[1] != graph.node_by_id[name].width:
                    raise ValueError(f"Domain {name} has an incompatible width")


@dataclass(frozen=True)
class Route:
    source: str
    target: str
    edges: tuple[str, ...]
    nodes: tuple[str, ...]

    def label(self) -> str:
        return " → ".join(self.nodes) + " [" + ", ".join(self.edges) + "]"


def available_routes(
    graph: Graph, source: str, target: str, *, hops: int = 5, cap: int = 150,
) -> list[Route]:
    """Enumerate shortest-first simple routes, preserving parallel edge identities."""
    if source == target or source not in graph.node_by_id or target not in graph.node_by_id:
        raise ValueError("Choose distinct known route endpoints")
    if hops < 1 or cap < 1:
        raise ValueError("Route bounds must be positive")
    outgoing = {node.id: [] for node in graph.nodes}
    for edge in sorted(graph.edges, key=lambda arc: arc.id):
        outgoing[edge.source].append(edge)
    visiting = deque([((source,), ())])
    finished = []
    # Limit explored prefixes as well as completed routes in dense graphs.
    prefixes = 0
    prefix_limit = max(100, cap * len(graph.nodes) * hops * 10)
    while visiting and len(finished) < cap and prefixes < prefix_limit:
        nodes, edges = visiting.popleft()
        prefixes += 1
        if nodes[-1] == target:
            finished.append(Route(source, target, edges, nodes))
            continue
        if len(edges) == hops:
            continue
        for edge in outgoing[nodes[-1]]:
            if edge.target not in nodes and len(visiting) < prefix_limit:
                visiting.append((nodes + (edge.target,), edges + (edge.id,)))
    return finished


def standardization(training: View) -> tuple[Tensor, Tensor]:
    count = training.observed.sum(dim=0)
    if (count == 0).any():
        raise ValueError("Every domain coordinate needs some training labels")
    mean = torch.where(training.observed, training.data, 0.0).sum(dim=0) / count
    centered = torch.where(training.observed, training.data - mean, 0.0)
    spread = (centered.square().sum(dim=0) / count).sqrt().clamp_min(1e-5)
    return mean, spread


class Translators(nn.Module):
    """Directed regressors use training-only standardization and a common graph interface."""

    def __init__(self, graph: Graph, training: dict[str, View], seed: int):
        super().__init__()
        self.graph = graph
        self.links = nn.ModuleDict()
        specs = {}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for edge in graph.edges:
                shape = (
                    graph.node_by_id[edge.source].width,
                    graph.node_by_id[edge.target].width,
                    edge.hidden, edge.activation,
                )
                name = self.key(edge)
                if name in specs and specs[name] != shape:
                    raise ValueError(f"Shared translation {name!r} has incompatible endpoint widths")
                if name in specs:
                    continue
                specs[name] = shape
                start, end, widths, function = shape
                sizes = (start, *(widths or (max(12, start + end),)), end)
                operations = []
                for index, (a, b) in enumerate(zip(sizes, sizes[1:])):
                    operations.append(nn.Linear(a, b))
                    if index + 2 < len(sizes):
                        operations.append(activation(function))
                self.links[name] = nn.Sequential(*operations)
        for node in graph.nodes:
            mean, spread = standardization(training[node.id])
            self.register_buffer(f"mean_{node.id}", mean)
            self.register_buffer(f"scale_{node.id}", spread)

    @staticmethod
    def key(edge: Edge) -> str:
        return f"shared_{edge.share}" if edge.share else f"edge_{edge.id}"

    def mean(self, name: str) -> Tensor:
        return getattr(self, f"mean_{name}")

    def normalized(self, name: str, data: Tensor) -> Tensor:
        return (data - self.mean(name)) / getattr(self, f"scale_{name}")

    def observed_scale(self, name: str, data: Tensor) -> Tensor:
        return self.mean(name) + data * getattr(self, f"scale_{name}")

    def follow(self, path: Route, inputs: Tensor) -> Tensor:
        if len(path.nodes) != len(path.edges) + 1 or path.nodes[0] != path.source or path.nodes[-1] != path.target:
            raise ValueError("Route shape and endpoints disagree")
        if inputs.ndim != 2 or inputs.shape[1] != self.graph.node_by_id[path.source].width:
            raise ValueError("Inputs do not match the source data domain")
        prediction = self.normalized(path.source, inputs)
        for i, id_ in enumerate(path.edges):
            edge = self.graph.edge_by_id[id_]
            if (edge.source, edge.target) != (path.nodes[i], path.nodes[i + 1]):
                raise ValueError("Route contains a discontinuity")
            prediction = self.links[self.key(edge)](prediction)
        return self.observed_scale(path.target, prediction)

    def fit(self, samples: dict[str, View], *, steps: int, seed: int, batch: int = 96) -> list[float]:
        if min(steps, batch) < 1 or not self.graph.edges:
            raise ValueError("Training needs at least one interlink and positive step and batch counts")
        available = {}
        scaled = {
            key: torch.where(view.observed, self.normalized(key, view.data), 0.0)
            for key, view in samples.items()
        }
        for edge in self.graph.edges:
            source = samples[edge.source].observed.all(dim=-1)
            target = samples[edge.target].observed.any(dim=-1)
            rows = torch.nonzero(source & target, as_tuple=False).flatten()
            if not len(rows):
                raise ValueError(f"Interlink {edge.id} has no paired training rows")
            available[edge.id] = rows
        rng = generator(seed, 93)
        optimizer = torch.optim.Adam(self.parameters(), lr=0.01)
        losses = []
        for step in range(steps):
            optimizer.zero_grad()
            per_edge = []
            for edge in self.graph.edges:
                population = available[edge.id]
                rows = population[torch.randint(len(population), (min(batch, len(population)),), generator=rng)]
                estimate = self.links[self.key(edge)](scaled[edge.source][rows])
                observed = samples[edge.target].observed[rows]
                per_edge.append((estimate[observed] - scaled[edge.target][rows][observed]).square().mean())
            objective = torch.stack(per_edge).mean()
            objective.backward()
            optimizer.step()
            if step % 10 == 0 or step + 1 == steps:
                losses.append(float(objective.detach()))
        self.eval()
        return losses


@torch.no_grad()
def path_error(model: Translators, route: Route, sample: dict[str, View]) -> float:
    start, goal = sample[route.source], sample[route.target]
    selected = start.observed.all(dim=-1) & goal.observed.any(dim=-1)
    if not selected.any():
        raise ValueError("No complete inputs to evaluate this route")
    estimate = model.follow(route, start.data[selected])
    observed = goal.observed[selected]
    return float((estimate[observed] - goal.data[selected][observed]).square().mean())


def evaluate_routes(model: Translators, data: TranslationSplit, questions: list[tuple[str, str]]) -> list[dict]:
    data.check(model.graph)
    answers = []
    for source, target in questions:
        options = available_routes(model.graph, source, target)
        if not options:
            answers.append({"source": source, "target": target, "available": False})
            continue
        validation = [(path_error(model, route, data.validation), route) for route in options]
        best, elected = min(validation, key=lambda value: (value[0], len(value[1].edges), value[1].edges))
        available = data.test[source].observed.all(dim=-1)
        labels = data.test[target].data[available]
        measured = data.test[target].observed[available]
        mean = model.mean(target).expand_as(labels)
        controls = {route.label(): path_error(model, route, data.test) for route in options if len(route.edges) == 1}
        answers.append({
            "source": source, "target": target, "available": True, "paths": len(options),
            "chosen": asdict(elected), "validation": best, "test_mse": path_error(model, elected, data.test),
            "direct_test_mse": controls, "train_mean_mse": float((mean[measured] - labels[measured]).square().mean()),
            "validation_mse_by_route": {route.label(): loss for loss, route in validation},
        })
    return answers


def multiview(graph: Graph, *, seed: int, quick: bool) -> TranslationSplit:
    rng = generator(seed, 1)
    matrices = {node.id: torch.randn(3, node.width, generator=rng) for node in graph.nodes}
    offsets = {node.id: 0.15 * torch.randn(node.width, generator=rng) for node in graph.nodes}
    partitions = []
    for phase, count in enumerate((240, 80, 100) if quick else (1600, 380, 560)):
        examples = generator(seed, 20 + phase)
        latent = torch.randn(count, 3, generator=examples)
        batch = {}
        for node in graph.nodes:
            noise = torch.randn(count, node.width, generator=examples) * 0.035
            values = torch.tanh(latent @ matrices[node.id] + offsets[node.id]) + noise
            mask = torch.rand(count, node.width, generator=examples) > (0.04 if phase == 0 else 0.0)
            batch[node.id] = View(values, mask)
        partitions.append(batch)
    return TranslationSplit(*partitions)


def route_experiment(out: Path, *, quick: bool = False) -> dict:
    reports = {}
    for count in (5, 9, 15):
        graph = make_graph(count, "bidirectional", width=4, hidden=(16,))
        data = multiview(graph, seed=19 + count, quick=quick)
        model = Translators(graph, data.train, seed=811 + count)
        initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        history = model.fit(data.train, steps=12 if quick else 170, seed=92)
        total = sum(parameter.numel() for parameter in model.parameters())
        moved = sum(
            int(((parameter.detach() - initial[name]).abs() > 1e-8).sum())
            for name, parameter in model.named_parameters()
        )
        nonzero = sum(int((parameter.detach().abs() > 1e-8).sum()) for parameter in model.parameters())
        questions = [(f"D{i}", f"D{j}") for i, j in ((1, 2), (1, 3), (1, 4), (2, 5))]
        reports[f"nodes-{count}"] = {
            "nodes": count, "links": len(graph.edges),
            "train_samples": len(data.train["D1"].data),
            "validation_samples": len(data.validation["D1"].data),
            "test_samples": len(data.test["D1"].data),
            "optimization_mse": history, "changed_scalars": moved, "nonzero_scalars": nonzero, "scalars": total,
            "inquiries": evaluate_routes(model, data, questions),
        }
        out.mkdir(parents=True, exist_ok=True)
        torch.save({name: param.detach().cpu() for name, param in model.state_dict().items()}, out / f"translators-{count}.pt")
        graph.save(out / f"topology-{count}.json")
    json_file(out / "summary.json", reports)
    return reports
