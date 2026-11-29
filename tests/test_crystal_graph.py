import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from creation_prime.compose import Bridge, compose, tetrahedron
from creation_prime.edit import Edit, apply, changes
from creation_prime.model import Crystal
from creation_prime.schema import Branch, Edge, Graph, Node
from creation_prime.solve import infer
from creation_prime.topology import describe, make_graph, pairs, promoted_graph, reachable

ROOT = Path(__file__).resolve().parents[1]


class GraphTests(unittest.TestCase):
    def test_usual_family_sizes_and_single_node(self):
        for count in (1, 2, 5, 32, 64):
            with self.subTest(count=count):
                graph = make_graph(count, "ring")
                self.assertEqual(len(graph.nodes), count)
                self.assertEqual(len(graph.edges), 0 if count == 1 else count)
                self.assertEqual(graph.state_width, count * 2)
                self.assertEqual(len(reachable(graph, "D1")), count)
                self.assertLess(graph.contraction, 1)
        self.assertEqual(len(pairs(5, "complete")), 5 * 4)
        self.assertEqual(len(pairs(6, "star")), 10)

    def test_recursive_projection_and_shared_weights(self):
        graph = Graph.load(ROOT / "examples" / "heterogeneous.json")
        self.assertEqual(graph.state_width, 7)
        self.assertEqual(graph.drive_width, 16)
        self.assertEqual(graph.branch_shape(graph.node_by_id["ocean"].tree)[0], 6)
        self.assertEqual(graph.branch_shape(graph.node_by_id["atmosphere"].tree)[0], 2)
        model = Crystal(graph)
        self.assertEqual(len(model.edge_blocks), len(graph.edges) - 1)
        self.assertEqual(
            model.edge_uses["ocean_atmosphere"], model.edge_uses["grid_atmosphere"],
        )
        result = infer(model, torch.randn(4, 16))
        self.assertEqual(result.state.shape, (4, 7))
        self.assertLessEqual(float(result.certified_error.max()), 1e-5)

    def test_wrong_target_and_unknown_link_rejected(self):
        a = Node("a", 2, 2, Branch(edge="link"))
        b = Node("b", 2, 2)
        with self.assertRaisesRegex(ValueError, "Tree"):
            Graph((a, b), (Edge("link", "a", "b", 2),))
        with self.assertRaisesRegex(ValueError, "Unknown endpoint"):
            Graph((a, b), (Edge("link", "absent", "a", 2),))

    def test_tree_sum_certificate_accounts_for_repeated_leaf(self):
        node = Node(
            "D1", 2, 2,
            Branch(op="sum", children=(Branch(edge="self"), Branch(edge="self"))),
            limit=0.62,
        )
        with self.assertRaisesRegex(ValueError, "contraction"):
            Graph((node,), (Edge("self", "D1", "D1", 2),))
        graph = Graph((node,), (Edge("self", "D1", "D1", 2, limit=0.6),))
        self.assertAlmostEqual(graph.contraction, 2 * 0.6 * 0.62)

    def test_merge_width_mismatch_requires_projection(self):
        source = Node("a", 2, 1)
        node = Node("b", 2, 1, Branch(op="mean", children=(Branch(edge="a1"), Branch(edge="a2"))))
        edges = Edge("a1", "a", "b", 1), Edge("a2", "a", "b", 2)
        with self.assertRaisesRegex(ValueError, "equal child widths"):
            Graph((source, node), edges)

    def test_mismatched_parameter_sharing_is_rejected(self):
        first = Node("a", 1, 1, Branch(edge="ba"))
        second = Node("b", 2, 2, Branch(edge="ab"))
        edges = Edge("ab", "a", "b", 1, share="w"), Edge("ba", "b", "a", 1, share="w")
        with self.assertRaisesRegex(ValueError, "incompatible stacks"):
            Graph((first, second), edges)

    def test_serialization_has_no_implicit_defaults_loss(self):
        graph = Graph.load(ROOT / "examples" / "heterogeneous.json")
        with TemporaryDirectory() as root:
            target = Path(root) / "graph.json"
            graph.save(target)
            self.assertEqual(Graph.load(target), graph)
            payload = json.loads(target.read_text())
            payload["nodes"][0]["typo"] = 4
            with self.assertRaisesRegex(ValueError, "unknown"):
                Graph.read(payload)

    def test_promotions_represent_each_directed_edge_as_one_node(self):
        start = make_graph(4, "complete")
        line = promoted_graph(start, "line")
        complete = promoted_graph(start, "complete")
        self.assertEqual(len(line.nodes), 12)
        self.assertEqual(len(line.edges), 36)
        self.assertEqual(len(complete.edges), 132)
        with self.assertRaisesRegex(ValueError, "above the requested cap"):
            promoted_graph(start, "complete", cap=15)

    def test_tetrahedron_conserves_each_roles_data_order(self):
        graph = tetrahedron()
        details = describe(graph)
        self.assertEqual(details["data_nodes"], 9)
        self.assertEqual(graph.metadata["bridges"], 12)
        self.assertEqual(set(graph.metadata["clusters"]), {"LEM1", "LOOM", "LAGIM", "LEM2"})
        result = infer(Crystal(graph), torch.randn(2, graph.drive_width))
        self.assertEqual(result.state.shape[-1], 20)
        with self.assertRaisesRegex(ValueError, "unknown endpoint"):
            compose({"A": make_graph(2, "ring")}, [Bridge("missing", "A", "D1", "B", "D1", 2)])

    def test_growth_edits_keep_original_graph_and_prune_orphan_leaves(self):
        graph = Graph.load(ROOT / "examples" / "heterogeneous.json")
        payload = json.loads((ROOT / "examples" / "extend-cycle.json").read_text())
        new = apply(graph, Edit.read(payload), "expanded")
        self.assertEqual(changes(graph, new)["created_nodes"], ["station"])
        self.assertEqual(len(new.edges), len(graph.edges) + 2)
        back = apply(new, Edit(drop_nodes=("station",)))
        self.assertEqual(set(back.edge_by_id), set(graph.edge_by_id))
        self.assertNotIn("station", graph.node_by_id)
        self.assertFalse(any("station" in leaf for leaf in back.node_by_id["ocean"].tree.leaves))
        with self.assertRaisesRegex(ValueError, "unknown"):
            apply(new, Edit(drop_links=("nonexistent",)))


if __name__ == "__main__":
    unittest.main()
