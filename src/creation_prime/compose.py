"""Compose multiple finite clusters with explicit cross-cluster dependencies."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import permutations

from .schema import Branch, Edge, Graph, check_name
from .topology import make_graph


@dataclass(frozen=True)
class Bridge:
    id: str
    source_cluster: str
    source_node: str
    target_cluster: str
    target_node: str
    width: int
    hidden: tuple[int, ...] = ()
    limit: float = 0.65


def _namespaced_branch(branch: Branch, edges: Mapping[str, str]) -> Branch:
    if branch.edge is not None:
        return replace(branch, edge=edges[branch.edge])
    return replace(branch, children=tuple(_namespaced_branch(child, edges) for child in branch.children))


def compose(clusters: Mapping[str, Graph], bridges: Sequence[Bridge], *, name: str = "composed") -> Graph:
    if not clusters:
        raise ValueError("Supply at least one cluster")
    nodes, edges, groups = [], [], {}
    for label, graph in clusters.items():
        check_name(label, "Cluster")
        node_ids = {node.id: f"{label}__{node.id}" for node in graph.nodes}
        edge_ids = {edge.id: f"{label}__{edge.id}" for edge in graph.edges}
        groups[label] = node_ids
        for edge in graph.edges:
            group = f"{label}__{edge.share}" if edge.share else None
            edges.append(replace(
                edge, id=edge_ids[edge.id], source=node_ids[edge.source],
                target=node_ids[edge.target], share=group,
            ))
        for node in graph.nodes:
            tree = _namespaced_branch(node.tree, edge_ids) if node.tree else None
            nodes.append(replace(node, id=node_ids[node.id], tree=tree))

    incoming = {}
    for bridge in bridges:
        try:
            source = groups[bridge.source_cluster][bridge.source_node]
            target = groups[bridge.target_cluster][bridge.target_node]
        except KeyError as error:
            raise ValueError(f"Bridge {bridge.id!r} has an unknown endpoint") from error
        incoming.setdefault(target, []).append(Branch(edge=f"bridge__{bridge.id}"))
        edges.append(Edge(f"bridge__{bridge.id}", source, target, bridge.width, bridge.hidden, limit=bridge.limit))
    combined = []
    for node in nodes:
        extra = tuple(incoming.get(node.id, ()))
        if extra:
            children = (node.tree, *extra) if node.tree else extra
            tree = children[0] if len(children) == 1 else Branch(op="concat", children=children)
            node = replace(node, tree=tree)
        combined.append(node)
    return Graph(tuple(combined), tuple(edges), name, {"clusters": groups, "bridges": len(bridges)})


def tetrahedron() -> Graph:
    """A finite graph with the four role labels and directed couplings in the notes."""
    views = {
        "LEM1": make_graph(2, "ring", width=2, drive=3),
        "LOOM": make_graph(3, "ring", width=2, drive=3, encoders=("conv", "linear", "gru")),
        "LAGIM": make_graph(2, "bidirectional", width=3, drive=4),
        "LEM2": make_graph(2, "ring", width=2, drive=3, encoders=("attention", "mlp")),
    }
    links = [
        Bridge(f"{a}_{b}", a, "D1", b, "D1", 2, limit=0.55)
        for a, b in permutations(views, 2)
    ]
    return compose(views, links, name="tetrahedron")
