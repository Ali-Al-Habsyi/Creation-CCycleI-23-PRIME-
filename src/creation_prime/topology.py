"""Construct, inspect, and promote finite directed data graphs."""

from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import replace
from itertools import permutations, product
import random

from .schema import Branch, Edge, Graph, Node, check_positive_int

PATTERNS = ("ring", "bidirectional", "complete", "star", "clustered", "dag", "empty")


def pairs(count: int, pattern: str, groups: int = 2) -> tuple[tuple[int, int], ...]:
    check_positive_int(count, "Data-node count")
    check_positive_int(groups, "Cluster count")
    if pattern not in PATTERNS:
        raise ValueError(f"Unknown topology {pattern!r}")
    vertices = range(count)
    if count == 1 or pattern == "empty":
        return ()
    cycle = {(i, (i + 1) % count) for i in vertices}
    if pattern == "ring":
        selected = cycle
    elif pattern == "bidirectional":
        selected = cycle | {(b, a) for a, b in cycle}
    elif pattern == "complete":
        selected = set(permutations(vertices, 2))
    elif pattern == "star":
        selected = {(a, b) for a, b in permutations(vertices, 2) if a == 0 or b == 0}
    elif pattern == "dag":
        selected = {(a, b) for a, b in permutations(vertices, 2) if a < b and b - a < 3}
    else:
        cohort = [i * min(count, groups) // count for i in vertices]
        selected = cycle | {(a, b) for a, b in permutations(vertices, 2) if cohort[a] == cohort[b]}
    return tuple(sorted(selected))


def tree_for(edges: Iterable[Edge], mode: str) -> Branch | None:
    incoming = tuple(edges)
    if not incoming:
        return None
    leaves = tuple(Branch(edge=edge.id) for edge in incoming)
    if len(leaves) == 1:
        return leaves[0]
    if mode == "mixed":
        # Preserve equal widths in the weighted root. Each branch can apply its own transform.
        left = Branch(op="mean", children=leaves[::2], width=incoming[0].width)
        right = Branch(op="concat", children=leaves[1::2], width=incoming[0].width)
        return Branch(op="attention", children=(left, right))
    return Branch(op=mode, children=leaves)


def make_graph(
    count: int, pattern: str, *, width: int = 2, drive: int = 3, mode: str = "concat",
    hidden: tuple[int, ...] = (), encoders: tuple[str, ...] = ("linear",), groups: int = 3,
    share: bool = False, name: str | None = None,
) -> Graph:
    check_positive_int(count, "Data-node count")
    if not encoders:
        raise ValueError("Supply at least one drive encoder")
    node_ids = [f"D{i + 1}" for i in range(count)]
    edges = tuple(
        Edge(f"e{a + 1}_{b + 1}", node_ids[a], node_ids[b], width,
             hidden=hidden, share="shared" if share else None)
        for a, b in pairs(count, pattern, groups)
    )
    nodes = []
    for i, node_id in enumerate(node_ids):
        incoming = [edge for edge in edges if edge.target == node_id]
        encoder = encoders[i % len(encoders)]
        limit = 0.82 / max(1, len(incoming)) if mode == "sum" else 0.82
        nodes.append(Node(
            node_id, width, drive, tree_for(incoming, mode), limit=limit,
            encoder=encoder, steps=drive if encoder in {"gru", "conv", "attention"} else 1,
        ))
    return Graph(tuple(nodes), edges, name or f"{pattern}-{count}", {"pattern": pattern, "aggregation": mode})


def promoted_graph(graph: Graph, mode: str, *, width: int = 2, drive: int = 3, cap: int = 2_000) -> Graph:
    """Create one data node per directed interlink, using incidence or complete connectivity."""
    if mode not in {"line", "complete"}:
        raise ValueError("Choose line or complete interlink promotion")
    edges = graph.edges
    if not edges:
        raise ValueError("An empty edge set has no data nodes to promote")
    if mode == "complete":
        n_links = len(edges) * (len(edges) - 1)
    else:
        degree = Counter(edge.source for edge in edges)
        n_links = sum(degree[edge.target] - (edge.source == edge.target) for edge in edges)
    if n_links > cap:
        raise ValueError(f"Promotion would create {n_links} links, above the requested cap {cap}")
    if mode == "complete":
        linkage = permutations(range(len(edges)), 2)
    else:
        starting = {}
        for i, edge in enumerate(edges):
            starting.setdefault(edge.source, []).append(i)
        linkage = (
            (i, j) for i, edge in enumerate(edges) for j in starting.get(edge.target, ()) if i != j
        )
    promoted = tuple(
        Edge(f"p{i}_{j}", f"P{i}", f"P{j}", width)
        for i, j in linkage
    )
    inbound = {f"P{i}": [] for i in range(len(edges))}
    for edge in promoted:
        inbound[edge.target].append(edge)
    nodes = tuple(
        Node(name, width, drive, tree_for(incoming, "mean"))
        for name, incoming in inbound.items()
    )
    origin = {node.id: edge.id for node, edge in zip(nodes, edges)}
    return Graph(nodes, promoted, f"{graph.name}-{mode}", {"parents": origin, "promotion": mode})


def with_routes(graph: Graph, keep: Iterable[str], *, mode: str = "concat") -> Graph:
    """Rebuild merge trees for a subgraph while keeping node and interlink identities."""
    selected = set(keep)
    if selected - set(graph.edge_by_id):
        raise ValueError("Subgraph contains an unknown edge")
    edges = tuple(edge for edge in graph.edges if edge.id in selected)
    nodes = tuple(
        replace(node, tree=tree_for((edge for edge in edges if edge.target == node.id), mode))
        for node in graph.nodes
    )
    return Graph(nodes, edges, graph.name, {**graph.metadata, "aggregation": mode})


def adjacency(graph: Graph) -> dict[str, tuple[str, ...]]:
    children = {node.id: set() for node in graph.nodes}
    for edge in graph.edges:
        children[edge.source].add(edge.target)
    return {node: tuple(sorted(arcs)) for node, arcs in children.items()}


def reachable(graph: Graph, origin: str) -> set[str]:
    arcs = adjacency(graph)
    if origin not in arcs:
        raise ValueError(f"Unknown node {origin!r}")
    seen = {origin}
    queue = deque([origin])
    while queue:
        for target in arcs[queue.popleft()]:
            if target not in seen:
                seen.add(target)
                queue.append(target)
    return seen


def describe(graph: Graph) -> dict:
    n = len(graph.nodes)
    inbound = Counter(edge.target for edge in graph.edges)
    outbound = Counter(edge.source for edge in graph.edges)
    return {
        "name": graph.name, "data_nodes": n, "edges": len(graph.edges),
        "state_width": graph.state_width, "drive_width": graph.drive_width,
        "node_bounds": graph.node_bounds, "contraction_bound": graph.contraction,
        "strongly_connected": all(len(reachable(graph, node.id)) == n for node in graph.nodes),
        "in_degree": {node.id: inbound[node.id] for node in graph.nodes},
        "out_degree": {node.id: outbound[node.id] for node in graph.nodes},
    }
