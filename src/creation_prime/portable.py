"""Serialize a fitted crystal as finite, dependency-free inference instructions."""

from pathlib import Path
import json

import torch
from torch import nn

from .checkpoint import load, stage
from .layers import Blend, BoundedLinear, BoundedStack, SensorAttention, TemporalConv, TemporalGRU
from .model import Crystal, InterlinkTree

FORMAT = 1


def linear(layer: nn.Linear) -> dict:
    return {"weight": layer.weight.tolist(), "bias": layer.bias.tolist() if layer.bias is not None else None}


def stacked(stack: BoundedStack) -> list[dict]:
    layers = []
    activation_ids = {nn.Identity: "identity", nn.Tanh: "tanh", nn.ReLU: "relu", nn.Softsign: "softsign", Blend: "blend"}
    for layer, activation in zip(stack.layers[::2], stack.layers[1::2]):
        if not isinstance(layer, BoundedLinear) or type(activation) not in activation_ids:
            raise ValueError("The checkpoint includes an unsupported interlink activation or layer")
        entry = {"weight": layer.effective_weight().tolist(), "bias": layer.bias.tolist(),
                 "activation": activation_ids[type(activation)]}
        if isinstance(activation, Blend):
            entry["blend"] = float(activation.logit.sigmoid())
        layers.append(entry)
    return layers


def tree(module: InterlinkTree) -> dict:
    branch = module.branch
    if branch.edge is not None:
        definition = {"edge": branch.edge}
    else:
        definition = {"merge": branch.op, "children": [tree(child) for child in module.subtrees]}
        if module.gates is not None:
            definition["weights"] = module.gates.softmax(dim=0).tolist()
        if module.attn is not None:
            definition["attention"] = linear(module.attn)
    if isinstance(module.projection, BoundedStack):
        definition["project"] = stacked(module.projection)
    return definition


def sensor(module: nn.Module) -> dict:
    if isinstance(module, nn.Linear):
        return {"kind": "linear", "affine": linear(module)}
    if isinstance(module, nn.Sequential):
        return {"kind": "mlp", "input": linear(module[0]), "output": linear(module[2])}
    shared = {"channels": module.channels, "steps": module.steps, "output": linear(module.project)}
    if isinstance(module, TemporalConv):
        return {**shared, "kind": "conv", "kernel": module.convolve.weight.tolist(),
                "bias": module.convolve.bias.tolist()}
    if isinstance(module, TemporalGRU):
        layers = module.recurrent
        return {**shared, "kind": "gru",
                "pass": {"weight": layers.weight_ih_l0.tolist(), "bias": layers.bias_ih_l0.tolist()},
                "recur": {"weight": layers.weight_hh_l0.tolist(), "bias": layers.bias_hh_l0.tolist()}}
    if isinstance(module, SensorAttention):
        return {**shared, "kind": "attention", "positions": module.positions.tolist(),
                **{name: linear(getattr(module, name)) for name in ("embed", "query", "key", "value")}}
    raise ValueError(f"Unsupported sensor encoder {type(module).__name__}")


@torch.no_grad()
def export_model(model: Crystal) -> dict:
    """Compile the loaded weights, including their applied row limits and parameter sharing."""
    graph = model.graph
    nodes = []
    for node in graph.nodes:
        key = f"node_{node.id}"
        spec = {"id": node.id, "state_width": node.width, "drive_width": node.drive,
                "encoder": sensor(model.drives[key])}
        if key in model.trees:
            spec["tree"] = tree(model.trees[key])
            spec["integrator"] = stacked(model.integrators[key])
        nodes.append(spec)
    return {
        "format": FORMAT, "name": graph.name, "bound": graph.contraction,
        "drive_width": graph.drive_width, "state_width": graph.state_width,
        "nodes": nodes,
        "links": [{"id": edge.id, "source": edge.source, "target": edge.target,
                   "block": model.edge_uses[edge.id]} for edge in graph.edges],
        "blocks": {name: stacked(block) for name, block in model.edge_blocks.items()},
    }


def write_model(checkpoint: Path, destination: Path) -> dict:
    # Evaluate row normalizations in the same precision as the portable runtime.
    program = export_model(load(checkpoint).double())
    with stage(destination) as temporary:
        temporary.write_text(json.dumps(program, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    return program
