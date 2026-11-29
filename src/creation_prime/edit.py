"""Apply validated graph edits and compare architecture changes."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

from .schema import Branch, Edge, Graph, Node, require_keys


@dataclass(frozen=True)
class Edit:
    drop_nodes: tuple[str, ...] = ()
    drop_links: tuple[str, ...] = ()
    add_nodes: tuple[Node, ...] = ()
    add_links: tuple[Edge, ...] = ()
    set_trees: tuple[tuple[str, Branch | None], ...] = ()

    @classmethod
    def read(cls, payload: Mapping) -> "Edit":
        require_keys(payload, set(), {"drop_nodes", "drop_links", "add_nodes", "add_links", "set_trees"}, "Edit")
        return cls(
            tuple(payload.get("drop_nodes", ())), tuple(payload.get("drop_links", ())),
            tuple(Node.read(value) for value in payload.get("add_nodes", ())),
            tuple(Edge.read(value) for value in payload.get("add_links", ())),
            tuple(
                (node, Branch.read(branch) if branch is not None else None)
                for node, branch in payload.get("set_trees", {}).items()
            ),
        )


def _prune(branch: Branch | None, valid: set[str]) -> Branch | None:
    if branch is None:
        return None
    if branch.edge is not None:
        return branch if branch.edge in valid else None
    children = tuple(child for leaf in branch.children if (child := _prune(leaf, valid)) is not None)
    if not children:
        return None
    return replace(branch, children=children)


def apply(graph: Graph, edit: Edit, name: str | None = None) -> Graph:
    """Apply one edit to a candidate. Invalid edits leave the starting graph intact."""
    removed_nodes, removed_links = set(edit.drop_nodes), set(edit.drop_links)
    if removed_nodes - set(graph.node_by_id) or removed_links - set(graph.edge_by_id):
        raise ValueError("Cannot remove an unknown data node or interlink")
    nodes = [node for node in graph.nodes if node.id not in removed_nodes] + list(edit.add_nodes)
    by_node = {node.id: node for node in nodes}
    if len(by_node) != len(nodes):
        raise ValueError("Node additions conflict with an existing identity")
    allowed = set(by_node)
    remaining = [
        edge for edge in graph.edges if edge.id not in removed_links
        and edge.source not in removed_nodes and edge.target not in removed_nodes
    ]
    edges = remaining + list(edit.add_links)
    incoming = {node.id: [] for node in nodes}
    for edge in edges:
        if edge.source not in allowed or edge.target not in allowed:
            raise ValueError(f"Interlink {edge.id!r} has an unknown endpoint after edit")
        incoming[edge.target].append(edge.id)
    fixed_tree = dict(edit.set_trees)
    if len(fixed_tree) != len(edit.set_trees) or set(fixed_tree) - allowed:
        raise ValueError("Explicit replacement trees must address distinct existing nodes")

    rebuilt = []
    for node in nodes:
        if node.id in fixed_tree:
            tree = fixed_tree[node.id]
        else:
            ids = set(incoming[node.id])
            tree = _prune(node.tree, ids)
            known = set(tree.leaves) if tree else set()
            extra = tuple(Branch(edge=key) for key in incoming[node.id] if key not in known)
            if extra:
                options = ((tree,) if tree else ()) + extra
                tree = options[0] if len(options) == 1 else Branch(op="concat", children=options)
        rebuilt.append(replace(node, tree=tree))

    return Graph(tuple(rebuilt), tuple(edges), name or graph.name, dict(graph.metadata))


def changes(before: Graph, after: Graph) -> dict:
    """Describe identities, semantic modifications, and size changes."""
    nodes_a, nodes_b = before.node_by_id, after.node_by_id
    edges_a, edges_b = before.edge_by_id, after.edge_by_id
    return {
        "before_nodes": len(nodes_a), "after_nodes": len(nodes_b),
        "before_links": len(edges_a), "after_links": len(edges_b),
        "created_nodes": sorted(nodes_b.keys() - nodes_a.keys()),
        "deleted_nodes": sorted(nodes_a.keys() - nodes_b.keys()),
        "created_links": sorted(edges_b.keys() - edges_a.keys()),
        "deleted_links": sorted(edges_a.keys() - edges_b.keys()),
        "modified_nodes": sorted(key for key in nodes_a.keys() & nodes_b.keys() if nodes_a[key] != nodes_b[key]),
        "modified_links": sorted(key for key in edges_a.keys() & edges_b.keys() if edges_a[key] != edges_b[key]),
    }
