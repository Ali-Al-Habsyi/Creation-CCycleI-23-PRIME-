"""Tree-structured simultaneous equations with graph-wide contraction bounds."""

from collections.abc import Mapping

import torch
from torch import Tensor, nn

from .layers import BoundedStack, encoder
from .schema import Branch, Graph


class InterlinkTree(nn.Module):
    """Compose interlink messages according to the receiving node's tree."""

    def __init__(self, branch: Branch, graph: Graph, drive_width: int):
        super().__init__()
        self.branch = branch
        self.subtrees = nn.ModuleList(
            InterlinkTree(child, graph, drive_width) for child in branch.children
        )
        width = (
            graph.edge_by_id[branch.edge].width
            if branch.edge is not None
            else sum(child.width for child in self.subtrees) if branch.op == "concat"
            else self.subtrees[0].width
        )
        self.width = branch.width if branch.width is not None else width
        self.projection = (
            BoundedStack(width, self.width, branch.hidden, branch.activation, branch.limit)
            if branch.width is not None else nn.Identity()
        )
        count = len(self.subtrees)
        self.gates = nn.Parameter(torch.randn(count) * 0.1) if branch.op == "gated" and count > 1 else None
        self.attn = nn.Linear(drive_width, count) if branch.op == "attention" and count > 1 else None

    def forward(self, messages: Mapping[str, Tensor], drive: Tensor) -> Tensor:
        if self.branch.edge is not None:
            return self.projection(messages[self.branch.edge])
        values = [child(messages, drive) for child in self.subtrees]
        if len(values) == 1:
            combined = values[0]
        elif self.branch.op == "concat":
            combined = torch.cat(values, dim=-1)
        else:
            stacked = torch.stack(values, dim=1)
            if self.gates is not None:
                weights = torch.softmax(self.gates, dim=-1)
                combined = torch.einsum("bkd,k->bd", stacked, weights)
            elif self.attn is not None:
                weights = torch.softmax(self.attn(drive), dim=-1)
                combined = torch.einsum("bkd,bk->bd", stacked, weights)
            elif self.branch.op == "sum":
                combined = stacked.sum(dim=1)
            else:
                combined = stacked.mean(dim=1)
        return self.projection(combined)


class Crystal(nn.Module):
    """A finite SDNC with per-node drives and reusable, trainable interlinks."""

    def __init__(self, graph: Graph):
        super().__init__()
        self.graph = graph
        self.edge_blocks = nn.ModuleDict()
        self.edge_uses = {}
        for edge in graph.edges:
            key = f"shared_{edge.share}" if edge.share else f"edge_{edge.id}"
            if key not in self.edge_blocks:
                self.edge_blocks[key] = BoundedStack(
                    graph.node_by_id[edge.source].width, edge.width,
                    edge.hidden, edge.activation, edge.limit,
                )
            self.edge_uses[edge.id] = key

        self.drives = nn.ModuleDict()
        self.trees = nn.ModuleDict()
        self.integrators = nn.ModuleDict()
        for node in graph.nodes:
            key = f"node_{node.id}"
            self.drives[key] = encoder(node)
            if node.tree is not None:
                tree = InterlinkTree(node.tree, graph, node.drive)
                self.trees[key] = tree
                self.integrators[key] = BoundedStack(
                    tree.width, node.width, node.hidden, node.activation, node.limit,
                )

    def _check_drives(self, drives: Tensor) -> None:
        if drives.ndim != 2 or drives.shape[1] != self.graph.drive_width:
            raise ValueError(f"Expected a batch of {self.graph.drive_width} drive coordinates")

    def prepare(self, drives: Tensor) -> dict[str, Tensor]:
        """Cache exogenous encoding across repeated evaluations of the same map."""
        self._check_drives(drives)
        return {
            node.id: self.drives[f"node_{node.id}"](drives[:, self.graph.drive_slices[node.id]])
            for node in self.graph.nodes
        }

    def map_messages(self, values: Tensor) -> dict[str, Tensor]:
        return {
            edge.id: self.edge_blocks[self.edge_uses[edge.id]](
                values[:, self.graph.state_slices[edge.source]]
            )
            for edge in self.graph.edges
        }

    def apply_map(self, values: Tensor, drives: Tensor, prepared: Mapping[str, Tensor]) -> Tensor:
        messages = self.map_messages(values)
        outputs = []
        for node in self.graph.nodes:
            key = f"node_{node.id}"
            result = prepared[node.id]
            if key in self.trees:
                context = drives[:, self.graph.drive_slices[node.id]]
                signal = self.trees[key](messages, context)
                result = result + self.integrators[key](signal)
            outputs.append(torch.tanh(result))
        return torch.cat(outputs, dim=-1)

    def forward(self, values: Tensor, drives: Tensor) -> Tensor:
        if values.ndim != 2 or values.shape != (len(drives), self.graph.state_width):
            raise ValueError(f"Expected a batch of {self.graph.state_width} state coordinates")
        return self.apply_map(values, drives, self.prepare(drives))
