"""Partial observation semantics and end-to-end local CSV regression tests."""

from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import unittest

import torch

from creation_prime.checkpoint import json_file, save
from creation_prime.cli import main
from creation_prime.dataset import Samples, columns, load_csv, load_measurements, save_csv, synthetic, teacher
from creation_prime.observations import condition, hidden_mse, paired_covariance, residual_law, whole_node_mask
from creation_prime.solve import Clamped, infer
from creation_prime.synchronize import align, choose_splits, ingest, read_domain
from creation_prime.topology import make_graph


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


class ConditioningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_pairwise_covariance_uses_means_for_common_rows(self):
        data = torch.tensor([[1, 5], [2, 7], [3, 9], [23, torch.nan]], dtype=torch.float64)
        observed = torch.isfinite(data)
        bias, covariance, counts = paired_covariance(data, observed)
        torch.testing.assert_close(bias, torch.tensor([7.25, 7.0], dtype=data.dtype))
        self.assertAlmostEqual(float(covariance[0, 1]), 2.0)
        self.assertAlmostEqual(float(covariance[1, 0]), 2.0)
        torch.testing.assert_close(counts, torch.tensor([[4, 3], [3, 3]]))

    def test_incomplete_calibration_projects_indefinite_covariance(self):
        raw = torch.tensor([
            [-1.0, -1.0, float("nan")], [1.0, 1.0, float("nan")],
            [-1.0, float("nan"), -1.0], [1.0, float("nan"), 1.0],
            [float("nan"), -1.0, 1.0], [float("nan"), 1.0, -1.0],
        ])
        observed = Samples(torch.ones(6, 1), raw, torch.isfinite(raw))
        _, before, _ = paired_covariance(raw.double(), observed.mask)
        self.assertLess(float(torch.linalg.eigvalsh(before).min()), 0)
        law = residual_law(torch.zeros_like(raw), observed, shrinkage=0.0, variance_floor=0.01)
        self.assertGreaterEqual(float(torch.linalg.eigvalsh(law.covariance).min()), 0.00999)
        with self.assertRaisesRegex(ValueError, "finite predictions"):
            residual_law(raw, observed)

    def test_conditioning_matches_scalar_normal_reference(self):
        residuals = torch.tensor([[-2.0, -4.0], [0.0, 0.0], [2.0, 4.0]])
        reference = Samples(torch.ones(3, 1), residuals, torch.ones_like(residuals, dtype=torch.bool))
        law = residual_law(torch.zeros_like(residuals), reference, shrinkage=0.25)
        prior = torch.tensor([[1.0, 6.0], [1.0, 6.0], [1.0, 6.0]])
        values = torch.tensor([[4.0, torch.nan], [torch.nan, 2.0], [torch.nan, torch.nan]])
        measured = Clamped(values, torch.isfinite(values))
        posterior = condition(prior, law, measured, torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(posterior.mean, torch.tensor([[3.4, 9.6], [-0.5, 2.0], [1.0, 6.0]]))
        torch.testing.assert_close(posterior.variance, torch.tensor([[0.8, 8.8], [1.75, 0.0], [4.0, 16.0]]))

    def test_observation_order_and_noisy_coordinates_are_supported(self):
        graph = make_graph(4, "ring", width=2)
        draws = synthetic(graph, 23, 24, sizes=(40, 10, 12))
        baseline = infer(teacher(graph, 21), draws.train.drives).state
        law = residual_law(baseline, draws.train)
        query = infer(teacher(graph, 21), draws.test.drives).state
        mask = whole_node_mask(graph, len(query), 0.50, torch.Generator().manual_seed(3))
        measured = Clamped(torch.where(mask, draws.test.targets, torch.nan), mask)
        original = condition(query, law, measured, 0.0025)
        mirror = condition(query.flip(0), law, Clamped(measured.values.flip(0), mask.flip(0)), 0.0025)
        torch.testing.assert_close(original.mean, mirror.mean.flip(0))
        torch.testing.assert_close(original.variance, mirror.variance.flip(0))
        self.assertTrue((original.variance > 0).all())
        self.assertTrue((original.variance <= law.covariance.diagonal().float() + 1e-7).all())

    def test_whole_node_masks_follow_heterogeneous_state_widths(self):
        source = make_graph(5, "empty", width=2)
        graph = replace(source, nodes=tuple(replace(node, width=i + 1) for i, node in enumerate(source.nodes)))
        mask = whole_node_mask(graph, 17, 0.40, torch.Generator().manual_seed(4))
        by_node = []
        for node in graph.nodes:
            part = mask[:, graph.state_slices[node.id]]
            self.assertTrue((part == part[:, :1]).all())
            by_node.append(part[:, 0])
        self.assertTrue((torch.stack(by_node).sum(dim=0) == 2).all())
        with self.assertRaises(ValueError):
            whole_node_mask(graph, 4, 1.0, torch.Generator())

    def test_error_cannot_be_improved_by_replacing_visible_coordinates(self):
        labels = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, torch.nan]])
        samples = Samples(torch.ones(2, 1), labels, torch.isfinite(labels))
        shown = torch.tensor([[True, False, False], [False, True, False]])
        low = torch.zeros_like(labels)
        high = torch.where(shown, torch.full_like(labels, 1000), low)
        torch.testing.assert_close(hidden_mse(low, samples, shown), hidden_mse(high, samples, shown))
        torch.testing.assert_close(hidden_mse(low, samples, shown, per_scenario=True), torch.tensor([6.5, 16.0]))
        with self.assertRaisesRegex(ValueError, "eligible unobserved"):
            hidden_mse(low, samples, torch.ones_like(shown))


class LocalCsvTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.graph = make_graph(2, "bidirectional", drive=1, width=1)
        self.model = teacher(self.graph, 50)

    def table(self, filename, rows):
        path = self.root / filename
        write_csv(path, ("episode", "tick", "input.0", "state.0"), rows)
        return path

    def fixture(self, *, omit_last=False):
        head = [(episode, tick, 0.2 * tick, 0.01 * (tick + 1)) for episode in "abcde" for tick in range(4)]
        tail = [(e, tick, tick / 3, "" if tick % 2 else 0.1) for e, tick, *_ in head]
        return {"D1": self.table("domain1.csv", list(reversed(head)) + [head[2]]),
                "D2": self.table("domain2.csv", tail[:-1] if omit_last else tail)}

    def test_join_preserves_key_order_mask_and_duplicate_audit(self):
        paths = self.fixture()
        aligned = align(self.graph, {n.id: read_domain(paths[n.id], n) for n in self.graph.nodes})
        self.assertEqual(aligned.quality["matched_keys"], 20)
        self.assertEqual(aligned.quality["domains"]["D1"]["duplicates"], 1)
        self.assertEqual(aligned.quality["measured_fraction_by_coordinate"], [1.0, 0.5])
        self.assertEqual(aligned.keys[1].tick, 1)
        self.assertFalse(bool(aligned.data.mask[1, 1]))
        torch.testing.assert_close(aligned.data.drives[1], torch.tensor([0.2, 1 / 3]))

    def test_inner_join_audits_records_removed_and_strict_rejects(self):
        paths = self.fixture(omit_last=True)
        tables = {n.id: read_domain(paths[n.id], n) for n in self.graph.nodes}
        with self.assertRaisesRegex(ValueError, "unmatched keys"):
            align(self.graph, tables)
        good = align(self.graph, tables, join="inner")
        self.assertEqual(len(good.keys), 19)
        self.assertEqual(good.quality["domains"]["D1"]["unmatched_rows"], 1)
        self.assertEqual(good.quality["domains"]["D2"]["unmatched_rows"], 0)

    def test_conflicting_duplicate_values_are_rejected(self):
        path = self.table("overlap.csv", [("a", 0, 1.0, 1.0), ("a", 0, 1.0, 2.0)])
        with self.assertRaisesRegex(ValueError, "conflicting values"):
            read_domain(path, self.graph.nodes[0])

    def test_explicit_assignments_require_every_group_exactly_once(self):
        paths = self.fixture()
        tables = {n.id: read_domain(paths[n.id], n) for n in self.graph.nodes}
        aligned = align(self.graph, tables)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            choose_splits(aligned, assignment={"train": ["a", "b", "c"], "validation": ["c"], "test": ["d", "e"]},
                          seed=8, validation=0.2, test=0.2)
        good = choose_splits(aligned, assignment=None, seed=8, validation=0.2, test=0.2)
        self.assertEqual(set.union(*good.values()), set("abcde"))
        self.assertEqual(sum(map(len, good.values())), 5)

    def test_written_splits_preserve_all_rows_and_align_keys(self):
        output = self.root / "aligned"
        summary = ingest(self.graph, self.fixture(), output, assignment={
            "train": ["a", "c", "e"], "validation": ["b"], "test": ["d"],
        })
        self.assertEqual(summary["partitions"]["train"]["rows"], 12)
        self.assertEqual(summary["partitions"]["test"]["groups"], ["d"])
        test = load_csv(output / "test.csv", self.graph)
        with (output / "test-keys.csv").open(encoding="utf-8") as file:
            keys = list(csv.DictReader(file))
        self.assertEqual([row["episode"] for row in keys], ["d"] * 4)
        self.assertEqual(test.mask[:, 1].tolist(), [True, False, True, False])

    def test_cli_synchronizes_relative_manifest_paths(self):
        from dataclasses import asdict

        manifest = self.root / "manifest.json"
        graph_path = self.root / "graph.json"
        json_file(graph_path, asdict(self.graph))
        files = {k: v.name for k, v in self.fixture().items()}
        json_file(manifest, {"tables": files})
        with redirect_stdout(StringIO()):
            main(["synchronize", str(graph_path), str(manifest), "--output", str(self.root / "wide")])
        self.assertTrue((self.root / "wide/alignment.json").is_file())
        self.assertTrue((self.root / "wide/train-keys.csv").is_file())

    def test_local_completion_allows_scenarios_without_measurements(self):
        state = self.root / "model.pt"
        calibration = self.root / "calibration.csv"
        inputs = self.root / "measurements.csv"
        output = self.root / "complete.csv"
        save(state, self.model)
        draws = synthetic(self.graph, 4, 5, sizes=(20, 10, 8))
        save_csv(calibration, self.graph, draws.train)
        x, y = columns(self.graph)
        write_csv(inputs, x + y, [[0.25, 0.8, "0.7", ""], [0.8, 0.2, "", ""]])
        drives, observed = load_measurements(inputs, self.graph)
        self.assertEqual(observed.mask.tolist(), [[True, False], [False, False]])
        with self.assertRaisesRegex(ValueError, "at least one measured"):
            load_csv(inputs, self.graph)
        with redirect_stdout(StringIO()):
            main(["complete", str(state), str(calibration), str(inputs), "--output", str(output), "--batch", "1"])
        with output.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), len(drives))
        self.assertAlmostEqual(float(rows[0][y[0]]), 0.7, places=6)
        self.assertEqual(float(rows[0][f"{y[0]}.variance"]), 0.0)
        self.assertGreater(float(rows[1][f"{y[0]}.variance"]), 0.0)

    def test_clamped_command_preserves_exact_state_and_solves_blank_rows(self):
        state = self.root / "model.pt"
        source = self.root / "measurements.csv"
        output = self.root / "predict.csv"
        save(state, self.model)
        x, y = columns(self.graph)
        write_csv(source, x + y, [[0.2, 0.3, 0.95, ""], [0.2, 0.3, "", ""]])
        with redirect_stdout(StringIO()):
            main(["predict", str(state), str(source), "--clamp", "--solver", "anderson", "--output", str(output)])
        with output.open(encoding="utf-8") as stream:
            observed, unobserved = list(csv.DictReader(stream))
        self.assertAlmostEqual(float(observed[y[0]]), 0.95, places=6)
        baseline = infer(self.model, torch.tensor([[0.2, 0.3]])).state
        self.assertAlmostEqual(float(unobserved[y[0]]), float(baseline[0, 0]), places=5)


if __name__ == "__main__":
    unittest.main()
