from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import numpy as np
import torch

from creation_prime.assembly import Search, select
from creation_prime.cli import main
from creation_prime.dataset import synthetic, teacher
from creation_prime.identification import CyclicMap, fit, support_metrics
from creation_prime.interlinks import Translators, available_routes, evaluate_routes, multiview
from creation_prime.model import Crystal
from creation_prime.regimes import RegimeFilter, filtered_q_action
from creation_prime.sensing import Belief, Navigator, SensorRules
from creation_prime.temporal import Lagged, create, rollout
from creation_prime.topology import make_graph
from creation_prime.transfigure import copy_compatible


class StudyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_regime_filter_uses_history_and_no_missing_truth(self):
        filt = RegimeFilter(3, 0.09, 0.82)
        hints = np.array([[0, 0], [1, 0], [2, 2]])
        history = filt.history(hints)
        np.testing.assert_allclose(history.sum(axis=2), 1)
        self.assertGreater(history[0, 1, 0], history[1, 1, 0])
        self.assertGreater(history[2, 1, 2], history[2, 0, 2])

    def test_unvisited_q_entries_use_the_calibrated_fallback(self):
        q = np.zeros((3, 2, 2))
        q[1, 0] = [10, 0]
        counts = np.zeros_like(q)
        counts[1, 0] = [3, 0]
        choice = filtered_q_action(q, counts, np.array([1]), np.array([0]), np.array([1]))
        self.assertEqual(int(choice[0]), 1)
        counts[1, 0, 1] = 2
        choice = filtered_q_action(q, counts, np.array([1]), np.array([0]), np.array([1]))
        self.assertEqual(int(choice[0]), 0)

    def test_routes_return_a_valid_nonadjacent_path(self):
        graph = make_graph(6, "bidirectional", width=4)
        routes = available_routes(graph, "D1", "D4", hops=4, cap=12)
        self.assertEqual(len(routes), 2)
        self.assertTrue(all(len(path.edges) == 3 for path in routes))
        self.assertFalse(available_routes(graph, "D1", "D4", hops=2))
        self.assertEqual(len(available_routes(graph, "D1", "D4", hops=6, cap=1)), 1)

    def test_links_can_train_on_masked_domains_and_score_candidate_routes(self):
        graph = make_graph(5, "bidirectional", width=4)
        data = multiview(graph, seed=41, quick=True)
        fitter = Translators(graph, data.train, seed=7)
        history = fitter.fit(data.train, steps=25, seed=66)
        self.assertLess(history[-1], history[0])
        result = evaluate_routes(fitter, data, [("D1", "D4")])[0]
        self.assertTrue(result["available"])
        self.assertIn("validation_mse_by_route", result)

    def test_design_prior_accounts_for_correlated_sensor(self):
        covariance = np.array([[1.0, 0.1], [0.1, 0.5]])
        prior = Belief(np.array([0.0, 1.0]), covariance)
        first = prior.condition(np.array([0]), 0.2, np.array([1.2]))
        self.assertGreater(first.mean[1], prior.mean[1])
        self.assertLess(first.risk(np.array([1])), prior.risk(np.array([1])))
        np.testing.assert_allclose(
            first.covariance, prior.condition(np.array([0]), 0.2).covariance,
        )

    def test_active_plans_never_acquire_label_of_target_domain(self):
        graph = make_graph(4, "complete", width=1)
        nav = Navigator(graph, SensorRules("D1", ("D4",), steps=2))
        covariance = np.eye(4)
        covariance[2, 3] = covariance[3, 2] = 0.9
        belief = Belief(np.zeros(4), covariance)
        expected, best = nav.plan("D1", belief, 1)
        self.assertEqual(best, "D3")
        self.assertNotIn("D4", nav.options[best])
        self.assertLess(expected, 0.3)

    def test_sparse_identification_scores_and_observational_contract(self):
        rng = np.random.default_rng(2)
        true_map = CyclicMap(
            np.array([[0.0, 0.3], [-0.24, 0.0]]),
            np.array([[0.75, 0.2], [0.15, -0.5]]),
            np.array([0.08, 0.03]),
        )
        calibration = rng.normal(size=(300, 2))
        estimate = fit(calibration, true_map.predict(calibration), alpha=0.0)
        np.testing.assert_allclose(estimate.links, true_map.links, atol=1e-6)
        self.assertEqual(support_metrics(estimate.links, true_map.links, 0.03)["f1"], 1.0)
        with self.assertRaisesRegex(ValueError, "full column rank"):
            fit(np.zeros((10, 2)), np.zeros((10, 2)), alpha=0.0)

    def test_transfer_keeps_only_compatible_shapes_and_semantics(self):
        prior = Crystal(make_graph(4, "ring"))
        next_ = Crystal(make_graph(4, "complete"))
        report = copy_compatible(prior, next_)
        self.assertGreater(len(report["copied_tensors"]), 0)
        self.assertTrue(all(not key.startswith("integrators.") for key in report["copied_tensors"]))
        weights = next_.state_dict()
        for key in report["copied_tensors"]:
            torch.testing.assert_close(weights[key], prior.state_dict()[key])

    def test_recursive_forecast_recovers_teacher_using_only_initialized_history(self):
        layout = Lagged(make_graph(3, "ring"), 2)
        model = teacher(layout.graph(), 4)
        scene = create(layout, model, 7, episodes=6, ticks=8)
        forecast = rollout(model, layout, scene.inputs[:, 2:], scene.states[:, :2])
        torch.testing.assert_close(forecast, scene.states[:, 2:], rtol=0, atol=2e-5)
        self.assertEqual(layout.flatten(scene).drives.shape[0], 36)

    def test_architecture_search_cannot_mix_target_sizes(self):
        a = make_graph(3, "ring", name="small")
        b = make_graph(5, "ring", name="large")
        data = synthetic(a, 4, 99, sizes=(30, 12, 12))
        with self.assertRaisesRegex(ValueError, "same ordered"):
            select([a, b], data, Search(budgets=(1, 2)))

    def test_end_to_end_file_entrypoints(self):
        with TemporaryDirectory() as root:
            work = Path(root)
            main(["configure", "--nodes", "3", "--pattern", "ring", "--output", str(work / "topology.json")])
            main(["generate", str(work / "topology.json"), "--output", str(work), "--train-rows", "50",
                  "--validation-rows", "14", "--test-rows", "20"])
            main(["fit", str(work / "topology.json"), "--train", str(work / "train.csv"),
                  "--validation", str(work / "validation.csv"), "--test", str(work / "test.csv"),
                  "--warmup", "12", "--refinement", "4", "--report", str(work / "fit.json"),
                  "--output", str(work / "model.pt")])
            main(["predict", str(work / "model.pt"), str(work / "test.csv"),
                  "--solver", "anderson", "--output", str(work / "values.csv")])
            self.assertEqual(len((work / "values.csv").read_text().splitlines()), 21)


if __name__ == "__main__":
    unittest.main()
