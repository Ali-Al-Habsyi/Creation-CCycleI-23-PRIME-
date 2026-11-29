import contextlib
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from creation_prime.checkpoint import load, save
from creation_prime.cli import main
from creation_prime.edit import Edit, apply
from creation_prime.model import Crystal
from creation_prime.schema import Branch, Edge, Graph, Node
from creation_prime.solve import SolverOptions, infer
from creation_prime.topology import make_graph
from creation_prime.transplant import channels, transplant


class TransplantTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(108)
        self.graph = make_graph(5, "bidirectional", name="donor")
        self.donor = Crystal(self.graph).double()
        # Saturation makes this distinguish actual runtime weights from raw parameters.
        with torch.no_grad():
            for stack in self.donor.integrators.values():
                stack.layers[0].weight.mul_(80)
        self.options = SolverOptions(tolerance=1e-11)

    def test_channel_reorder_preserves_map_with_changed_node_order(self):
        reordered = tuple(replace(node, tree=replace(node.tree, children=node.tree.children[::-1]))
                          for node in reversed(self.graph.nodes))
        other = Graph(reordered, self.graph.edges, "permuted")
        migrated = Crystal(other).double()
        receipt = transplant(self.donor, migrated)
        self.assertEqual(len(receipt["partial_readouts"]), len(other.nodes))
        original_drives = torch.randn(8, self.graph.drive_width, dtype=torch.float64)
        input_order = torch.cat([original_drives[:, self.graph.drive_slices[node.id]] for node in other.nodes], dim=1)
        left = infer(self.donor, original_drives, self.options).state
        right = infer(migrated, input_order, self.options).state
        expected = torch.cat([left[:, self.graph.state_slices[node.id]] for node in other.nodes], dim=1)
        torch.testing.assert_close(right, expected, atol=1e-12, rtol=0)

    def test_expansion_keeps_old_predictions_before_learning(self):
        other = apply(self.graph, Edit(
            add_nodes=(Node("extra", 3, 4),),
            add_links=(Edge("incoming", "D2", "extra", 2), Edge("outgoing", "extra", "D2", 2)),
        ), "expanded")
        migrated = Crystal(other).double()
        receipt = transplant(self.donor, migrated)
        self.assertEqual(receipt["partial_readouts"][0]["new_columns"], [4, 5])
        first = migrated.integrators["node_D2"].layers[0]
        self.assertTrue(torch.equal(first.weight[:, 4:], torch.zeros_like(first.weight[:, 4:])))
        self.assertLess(receipt["contraction_bound"], 1)
        inputs = torch.randn(12, other.drive_width, dtype=torch.float64)
        left = infer(self.donor, inputs[:, :self.graph.drive_width], self.options).state
        right = infer(migrated, inputs, self.options).state[:, :self.graph.state_width]
        torch.testing.assert_close(right, left, atol=1e-12, rtol=0)

    def test_drop_preserves_only_surviving_effective_coefficients(self):
        node = self.graph.node_by_id["D2"]
        removed = node.tree.leaves[0]
        existing_slice = [i for i, channel in enumerate(channels(self.graph, node)) if channel.edge.id != removed]
        other = apply(self.graph, Edit(drop_links=(removed,)), "pruned")
        migrated = Crystal(other).double()
        receipt = transplant(self.donor, migrated)
        self.assertEqual(receipt["partial_readouts"][0]["source_columns"], existing_slice)
        prior = self.donor.integrators["node_D2"].layers[0]
        updated = migrated.integrators["node_D2"].layers[0]
        torch.testing.assert_close(updated.weight, prior.effective_weight()[:, existing_slice], atol=1e-15, rtol=0)
        torch.testing.assert_close(updated.bias, prior.bias)

    def test_channel_identity_accounts_for_duplicate_leaves(self):
        node = self.graph.node_by_id["D2"]
        repeat = Branch(op="concat", children=(node.tree, node.tree.children[1]))
        other = Graph(tuple(replace(n, tree=repeat) if n.id == node.id else n for n in self.graph.nodes), self.graph.edges)
        coordinate = channels(other, other.node_by_id["D2"])
        self.assertEqual(len(coordinate), 6)
        self.assertEqual({item.occurrence for item in coordinate if item.edge.id == repeat.children[1].edge}, {0, 1})

    def test_different_merges_are_not_transplanted_by_channel(self):
        receiver = self.graph.node_by_id["D2"]
        merge = replace(receiver, tree=replace(receiver.tree, op="sum"), limit=.35)
        other = Graph(tuple(merge if node.id == merge.id else node for node in self.graph.nodes), self.graph.edges)
        replacement = Crystal(other).double()
        unchanged = replacement.integrators["node_D2"].layers[0].weight.detach().clone()
        receipt = transplant(self.donor, replacement)
        self.assertFalse(receipt["partial_readouts"])
        torch.testing.assert_close(replacement.integrators["node_D2"].layers[0].weight, unchanged)

    def test_public_cli_writes_a_usable_checkpoint(self):
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(StringIO()):
            root = Path(temporary)
            other = apply(self.graph, Edit(add_links=(Edge("parallel", "D1", "D2", 2),)), "new")
            other.save(root / "graph.json")
            save(root / "before.pt", self.donor)
            main(["transplant", str(root / "before.pt"), str(root / "graph.json"), "--output", str(root / "after.pt"),
                  "--report", str(root / "audit.json")])
            self.assertEqual(load(root / "after.pt").graph, other)
            receipt = json.loads((root / "audit.json").read_text())
            self.assertEqual(receipt["change"]["created_links"], ["parallel"])
            self.assertEqual(receipt["initialization"]["partial_readouts"][0]["node"], "D2")


if __name__ == "__main__":
    unittest.main()
