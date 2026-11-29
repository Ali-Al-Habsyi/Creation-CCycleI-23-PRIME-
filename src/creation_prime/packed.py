"""Batch equal-shaped interlink stacks into fewer tensor kernels."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from .checkpoint import json_file
from .layers import Blend, BoundedLinear
from .model import Crystal
from .schema import Edge, Graph
from .solve import SolverOptions, equilibrium, infer
from .topology import make_graph


@dataclass(frozen=True)
class LinkGroup:
    activation: str
    edges: tuple[Edge, ...]
    layers: int


def group_links(graph: Graph) -> tuple[LinkGroup, ...]:
    """Compile a stable execution plan without modifying the model or the graph."""
    groups = {}
    for edge in graph.edges:
        signature = (
            graph.node_by_id[edge.source].width, edge.hidden, edge.width, edge.activation,
        )
        groups.setdefault(signature, []).append(edge)
    return tuple(
        LinkGroup(function, tuple(edges), len(hidden) + 1)
        for (_, hidden, _, function), edges in groups.items()
    )


class PackedCrystal(Crystal):
    """Uses the same parameters, certificates, serialization, and checkpoints as Crystal."""

    def __init__(self, graph: Graph):
        super().__init__(graph)
        self.groups = group_links(graph)

    def map_messages(self, values: Tensor) -> dict[str, Tensor]:
        messages = {}
        for group in self.groups:
            keys = [self.edge_uses[link.id] for link in group.edges]
            sources = [self.graph.state_slices[link.source] for link in group.edges]
            blocks = [self.edge_blocks[key].layers for key in keys]
            current = torch.stack([values[:, source] for source in sources], dim=0)
            for index in range(group.layers):
                components = [block[index * 2] for block in blocks]
                weights = torch.stack([item.effective_weight() for item in components], dim=0)
                biases = torch.stack([item.bias for item in components], dim=0)
                transformed = torch.bmm(current, weights.transpose(1, 2)) + biases[:, None]
                if group.activation == "identity":
                    current = transformed
                elif group.activation == "tanh":
                    current = torch.tanh(transformed)
                elif group.activation == "relu":
                    current = F.relu(transformed)
                elif group.activation == "softsign":
                    current = F.softsign(transformed)
                else:
                    balance = torch.sigmoid(torch.stack([block[index * 2 + 1].logit for block in blocks]))
                    balance = balance[:, None, None]
                    current = balance * torch.tanh(transformed) + (1 - balance) * F.softsign(transformed)
            messages.update(zip((link.id for link in group.edges), current.unbind(0)))
        return messages


def packed_from(model: Crystal) -> PackedCrystal:
    param = next(model.parameters())
    result = PackedCrystal(model.graph).to(device=param.device, dtype=param.dtype)
    result.load_state_dict(model.state_dict())
    result.train(model.training)
    return result


@torch.no_grad()
def time_inference(model: Crystal, batches: list[Tensor], repeats: int) -> tuple[list[float], list[int]]:
    for drive in batches:
        infer(model, drive)
    measurements, refinements = [], []
    for _ in range(repeats):
        start = time.perf_counter()
        steps = 0
        for drive in batches:
            steps += infer(model, drive).iterations
        measurements.append(time.perf_counter() - start)
        refinements.append(steps)
    return measurements, refinements


def backend_equivalence(model: Crystal, drives: Tensor) -> dict:
    packed = packed_from(model)
    with torch.no_grad():
        explicit = infer(model, drives)
        vectorized = infer(packed, drives)
    vector_error = float((explicit.state - vectorized.state).abs().max())
    baseline = equilibrium(model, drives).square().mean()
    candidate = equilibrium(packed, drives).square().mean()
    a = dict(zip(dict(model.named_parameters()), torch.autograd.grad(baseline, tuple(model.parameters()))))
    b = dict(zip(dict(packed.named_parameters()), torch.autograd.grad(candidate, tuple(packed.parameters()))))
    return {
        "max_prediction_error": vector_error,
        "max_gradient_error": max(float((a[name] - b[name]).abs().max()) for name in a),
        "explicit_certified_error": float(explicit.certified_error.max()),
        "packed_certified_error": float(vectorized.certified_error.max()),
    }


def packing_experiment(out: Path, *, quick: bool = False) -> dict:
    """Measure the execution choices without changing learned graph semantics."""
    cases = [(12, "ring"), (24, "clustered"), (64, "bidirectional"), (128, "ring")]
    results = {}
    for count, pattern in cases[:1] if quick else cases:
        torch.manual_seed(70 + count)
        graph = make_graph(count, pattern, width=3, drive=4, hidden=(4,), groups=4, share=True)
        model = Crystal(graph).eval()
        packed = packed_from(model)
        batches = [torch.randn(32, graph.drive_width) for _ in range(3)]
        repeats = 3 if quick else 7
        a, iterations_a = time_inference(model, batches, repeats)
        b, iterations_b = time_inference(packed, batches, repeats)
        results[f"{pattern}-{count}"] = {
            "nodes": count, "interlinks": len(graph.edges), "groups": len(packed.groups),
            "equivalence": backend_equivalence(model, batches[0][:4]),
            "median_seconds_explicit": float(np.median(a)),
            "median_seconds_packed": float(np.median(b)),
            "seconds_explicit": a, "seconds_packed": b,
            "iterations_explicit": iterations_a, "iterations_packed": iterations_b,
            "cpu_threads": torch.get_num_threads(),
        }
    json_file(out / "summary.json", results)
    return results
