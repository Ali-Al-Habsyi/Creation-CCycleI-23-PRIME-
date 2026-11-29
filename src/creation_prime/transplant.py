"""Align trained readouts to surviving channels in edited concatenation trees."""

from collections import defaultdict
from dataclasses import dataclass

import torch

from .layers import BoundedLinear, BoundedStack
from .model import Crystal
from .schema import Branch, Edge, Graph, Node
from .transfigure import copy_compatible


@dataclass(frozen=True)
class Channel:
    edge: Edge
    source_width: int
    coordinate: int
    occurrence: int


def transparent_links(branch: Branch) -> tuple[str, ...] | None:
    """Return the order in which unprojected edge features reach the readout."""
    if branch.width is not None:
        return None
    if branch.edge is not None:
        return (branch.edge,)
    if branch.op != "concat" and len(branch.children) != 1:
        return None
    nested = tuple(transparent_links(child) for child in branch.children)
    if any(leaf is None for leaf in nested):
        return None
    return tuple(link for group in nested for link in group)


def channels(graph: Graph, node: Node) -> tuple[Channel, ...] | None:
    if node.tree is None or (order := transparent_links(node.tree)) is None:
        return None
    visits = defaultdict(int)
    result = []
    for identity in order:
        edge = graph.edge_by_id[identity]
        source_width = graph.node_by_id[edge.source].width
        result.extend(
            Channel(edge, source_width, coordinate, visits[identity]) for coordinate in range(edge.width)
        )
        visits[identity] += 1
    return tuple(result)


def readout_signature(node: Node) -> tuple:
    return node.width, node.hidden, node.activation, node.limit


@torch.no_grad()
def align_readout(
    old: BoundedStack, new: BoundedStack, source_columns: tuple[int, ...], destination_columns: tuple[int, ...],
) -> None:
    """Place surviving effective weights at their new positions and zero new columns."""
    original, replacement = old.layers[0], new.layers[0]
    if not isinstance(original, BoundedLinear) or not isinstance(replacement, BoundedLinear):
        raise TypeError("Expected bounded affine layers at the start of the readout")
    taken = original.effective_weight()[:, source_columns].to(replacement.weight)
    replacement.weight.zero_()
    replacement.weight[:, destination_columns] = taken
    replacement.bias.copy_(original.bias)
    for prior_layer, next_layer in zip(old.layers[1:], new.layers[1:]):
        next_layer.load_state_dict(prior_layer.state_dict())


@torch.no_grad()
def transplant(source: Crystal, destination: Crystal, *, preserve_channels: bool = True) -> dict:
    """Carry exact submodules and remap changed readouts using incoming interlink identity.

    Unprojected concatenations, including transparent unary groups, have explicit
    channel identities. Trees with a genuinely different merge or branch projection
    retain the strict whole-module transfer behavior.
    """
    copied = copy_compatible(source, destination)
    partial = []
    if preserve_channels:
        for node in destination.graph.nodes:
            origin = source.graph.node_by_id.get(node.id)
            key = f"node_{node.id}"
            if origin is None or key not in source.integrators or key not in destination.integrators:
                continue
            if f"integrators.{key}.layers.0.weight" in copied["copied_tensors"]:
                continue
            if readout_signature(origin) != readout_signature(node):
                continue
            before, after = channels(source.graph, origin), channels(destination.graph, node)
            if before is None or after is None:
                continue
            by_identity = {item: column for column, item in enumerate(before)}
            matches = [(by_identity[item], j) for j, item in enumerate(after) if item in by_identity]
            if not matches:
                continue
            source_columns, destination_columns = zip(*matches)
            origin_stack, destination_stack = source.integrators[key], destination.integrators[key]
            align_readout(origin_stack, destination_stack, source_columns, destination_columns)
            reserved = sorted(set(range(len(after))) - set(destination_columns))
            partial.append({
                "node": node.id, "retained_columns": list(destination_columns), "source_columns": list(source_columns),
                "new_columns": reserved, "old_width": len(before), "new_width": len(after),
                "copied_weight_scalars": len(matches) * destination_stack.layers[0].weight.shape[0],
            })
    aligned_readouts = tuple(f"integrators.node_{row['node']}." for row in partial)
    return {
        "method": "channel-aligned" if preserve_channels else "strict",
        "copied_tensors": copied["copied_tensors"], "partial_readouts": partial,
        "fresh_tensors": [key for key in copied["fresh_tensors"] if not key.startswith(aligned_readouts)],
        "contraction_bound": destination.graph.contraction,
    }
