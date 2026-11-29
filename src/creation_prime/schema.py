"""Validated, immutable specifications for heterogeneous neural interlinks."""

from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any
from collections.abc import Mapping
import json
import math
import re

ACTIVATIONS = frozenset(("identity", "tanh", "relu", "softsign", "blend"))
OPERATIONS = frozenset(("concat", "sum", "mean", "gated", "attention"))
ENCODERS = frozenset(("linear", "mlp", "conv", "gru", "attention"))
NAME = re.compile(r"[A-Za-z0-9_-]+\Z")


def check_name(value: str, category: str) -> None:
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise ValueError(f"{category} names need letters, digits, hyphens, or underscores")


def check_positive_int(value: int, category: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{category} must be a positive integer")


def check_limit(value: float) -> None:
    if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError("A layer-stack Lipschitz limit must be in (0, 1]")


def check_activation(value: str) -> None:
    if value not in ACTIVATIONS:
        raise ValueError(f"Unknown activation {value!r}. Choose from {sorted(ACTIVATIONS)}")


def check_widths(widths: tuple[int, ...]) -> None:
    for width in widths:
        check_positive_int(width, "Hidden width")


def require_keys(data: Mapping, required: set[str], optional: set[str], name: str) -> None:
    missing = required - set(data)
    extra = set(data) - required - optional
    if missing or extra:
        raise ValueError(f"{name} fields: missing {sorted(missing)}, unknown {sorted(extra)}")


@dataclass(frozen=True)
class Branch:
    """An interlink reference or a merging operation with an optional learned stack."""

    edge: str | None = None
    op: str | None = None
    children: tuple["Branch", ...] = ()
    width: int | None = None
    hidden: tuple[int, ...] = ()
    activation: str = "tanh"
    limit: float = 0.98

    def __post_init__(self) -> None:
        if self.edge is not None:
            check_name(self.edge, "Edge")
            if self.op is not None or self.children:
                raise ValueError("An interlink leaf cannot also be a merge")
        elif self.op not in OPERATIONS or not self.children:
            raise ValueError("A merge needs a supported operation and at least one child")
        if self.width is not None:
            check_positive_int(self.width, "Branch width")
        elif self.hidden:
            raise ValueError("A branch must specify an output width before adding hidden layers")
        check_widths(self.hidden)
        check_activation(self.activation)
        check_limit(self.limit)

    @classmethod
    def read(cls, obj: Any) -> "Branch":
        if isinstance(obj, str):
            return cls(edge=obj)
        if not isinstance(obj, Mapping):
            raise ValueError("A tree branch must be an object or an interlink name")
        require_keys(obj, set(), {"edge", "op", "children", "width", "hidden", "activation", "limit"}, "Branch")
        values = dict(obj)
        values["children"] = tuple(cls.read(child) for child in obj.get("children", ()))
        values["hidden"] = tuple(obj.get("hidden", ()))
        return cls(**values)

    @property
    def leaves(self) -> tuple[str, ...]:
        if self.edge is not None:
            return (self.edge,)
        return tuple(name for child in self.children for name in child.leaves)


@dataclass(frozen=True)
class Edge:
    id: str
    source: str
    target: str
    width: int
    hidden: tuple[int, ...] = ()
    activation: str = "tanh"
    limit: float = 0.98
    share: str | None = None

    def __post_init__(self) -> None:
        for value in (self.id, self.source, self.target):
            check_name(value, "Interlink")
        if self.share is not None:
            check_name(self.share, "Shared parameter")
        check_positive_int(self.width, "Interlink width")
        check_widths(self.hidden)
        check_activation(self.activation)
        check_limit(self.limit)

    @classmethod
    def read(cls, obj: Mapping) -> "Edge":
        require_keys(
            obj, {"id", "source", "target", "width"},
            {"hidden", "activation", "limit", "share"}, "Interlink",
        )
        return cls(**{**obj, "hidden": tuple(obj.get("hidden", ()))})


@dataclass(frozen=True)
class Node:
    id: str
    width: int
    drive: int
    tree: Branch | None = None
    hidden: tuple[int, ...] = ()
    activation: str = "tanh"
    limit: float = 0.82
    encoder: str = "linear"
    steps: int = 1
    encoder_width: int = 8

    def __post_init__(self) -> None:
        check_name(self.id, "Node")
        for value, name in (
            (self.width, "Node width"), (self.drive, "Drive width"),
            (self.steps, "Sensor steps"), (self.encoder_width, "Encoder width"),
        ):
            check_positive_int(value, name)
        check_widths(self.hidden)
        check_activation(self.activation)
        check_limit(self.limit)
        if self.encoder not in ENCODERS or self.drive % self.steps:
            raise ValueError("The encoder must be supported and the drive divisible by sensor steps")

    @classmethod
    def read(cls, obj: Mapping) -> "Node":
        require_keys(
            obj, {"id", "width", "drive"},
            {"tree", "hidden", "activation", "limit", "encoder", "steps", "encoder_width"},
            "Node",
        )
        return cls(**{
            **obj,
            "tree": Branch.read(obj["tree"]) if obj.get("tree") is not None else None,
            "hidden": tuple(obj.get("hidden", ())),
        })


@dataclass(frozen=True)
class Graph:
    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...] = ()
    name: str = "crystal"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_name(self.name, "Graph")
        if not self.nodes:
            raise ValueError("A graph needs at least one data node")
        if len(self.node_by_id) != len(self.nodes) or len(self.edge_by_id) != len(self.edges):
            raise ValueError("Node names and interlink names must each be unique")
        shared = {}
        for edge in self.edges:
            if edge.source not in self.node_by_id or edge.target not in self.node_by_id:
                raise ValueError(f"Unknown endpoint in interlink {edge.id!r}")
            shape = (
                self.node_by_id[edge.source].width, edge.width, edge.hidden, edge.activation, edge.limit,
            )
            if edge.share is not None and shared.setdefault(edge.share, shape) != shape:
                raise ValueError(f"Interlinks in shared group {edge.share!r} have incompatible stacks")
        for node in self.nodes:
            leaves = node.tree.leaves if node.tree is not None else ()
            incoming = {edge.id for edge in self.edges if edge.target == node.id}
            if set(leaves) != incoming:
                raise ValueError(f"Tree at {node.id!r} uses {sorted(set(leaves))}, expected {sorted(incoming)}")
            if node.tree is not None:
                width, bound = self.branch_shape(node.tree)
                if not width or node.limit * bound >= 1:
                    raise ValueError(f"Node {node.id!r} has a global contraction budget of at least one")

    @cached_property
    def node_by_id(self) -> dict[str, Node]:
        return {node.id: node for node in self.nodes}

    @cached_property
    def edge_by_id(self) -> dict[str, Edge]:
        return {edge.id: edge for edge in self.edges}

    @cached_property
    def state_width(self) -> int:
        return sum(node.width for node in self.nodes)

    @cached_property
    def drive_width(self) -> int:
        return sum(node.drive for node in self.nodes)

    @cached_property
    def contraction(self) -> float:
        return max(self.node_bounds.values())

    @cached_property
    def node_bounds(self) -> dict[str, float]:
        return {
            node.id: node.limit * self.branch_shape(node.tree)[1] if node.tree else 0.0
            for node in self.nodes
        }

    @cached_property
    def state_slices(self) -> dict[str, slice]:
        offset = 0
        result = {}
        for node in self.nodes:
            result[node.id] = slice(offset, offset + node.width)
            offset += node.width
        return result

    @cached_property
    def drive_slices(self) -> dict[str, slice]:
        offset = 0
        result = {}
        for node in self.nodes:
            result[node.id] = slice(offset, offset + node.drive)
            offset += node.drive
        return result

    def branch_shape(self, branch: Branch) -> tuple[int, float]:
        if branch.edge is not None:
            edge = self.edge_by_id[branch.edge]
            width, bound = edge.width, edge.limit
        else:
            widths, caps = zip(*(self.branch_shape(child) for child in branch.children))
            if branch.op == "concat":
                width, bound = sum(widths), max(caps)
            else:
                if len(set(widths)) != 1:
                    raise ValueError(f"{branch.op!r} requires equal child widths; set branch projections first")
                width = widths[0]
                bound = sum(caps) if branch.op == "sum" else max(caps)
        if branch.width is not None:
            return branch.width, bound * branch.limit
        return width, bound

    @classmethod
    def read(cls, obj: Mapping) -> "Graph":
        require_keys(obj, {"nodes"}, {"edges", "name", "metadata"}, "Graph")
        return cls(
            tuple(Node.read(node) for node in obj["nodes"]),
            tuple(Edge.read(edge) for edge in obj.get("edges", ())),
            obj.get("name", "crystal"), obj.get("metadata", {}),
        )

    @classmethod
    def load(cls, path: Path) -> "Graph":
        return cls.read(json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2, allow_nan=False) + "\n", encoding="utf-8")
