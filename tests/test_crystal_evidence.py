"""Numerical controls for reported model, uncertainty, and policy comparisons."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import unittest

import numpy as np
import torch

from creation_prime.dataset import Samples, synthetic, teacher
from creation_prime.deep_switch import QSettings, Replay, learn
from creation_prime.higher_order import estimate_coefficients, lift_experiment
from creation_prime.packed import backend_equivalence, group_links, packed_from
from creation_prime.planning import BeliefPlanner
from creation_prime.regimes import RegimeFilter, filter_actions
from creation_prime.schema import Graph
from creation_prime.solve import Clamped, infer
from creation_prime.topology import make_graph
from creation_prime.uncertainty import assess, coordinate_scale, split_rectangle, wilson
from creation_prime.verification import holm, ratio_interval, rows, sign_flip


class PackedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_packed_backends_agree_on_all_supported_activations(self):
        reference = make_graph(5, "complete", mode="attention", hidden=(3, 2))
        activations = ("identity", "tanh", "relu", "softsign", "blend")
        edges = tuple(replace(edge, activation=activations[i % len(activations)])
                      for i, edge in enumerate(reference.edges))
        graph = replace(reference, edges=edges)
        self.assertEqual(len(group_links(graph)), len(activations))
        model = teacher(graph, 25)
        shifted = synthetic(graph, 9, 5, sizes=(8, 3, 5)).test.drives
        result = backend_equivalence(model, shifted)
        self.assertLess(result["max_prediction_error"], 2e-6)
        self.assertLess(result["max_gradient_error"], 2e-6)

    def test_packed_backend_preserves_clamps_and_shared_parameters(self):
        graph = make_graph(5, "complete", mode="mean", hidden=(3,), share=True)
        model = teacher(graph, 8).double()
        backend = packed_from(model)
        self.assertEqual(len(backend.groups), 1)
        self.assertEqual(tuple(model.state_dict()), tuple(backend.state_dict()))
        self.assertEqual(sum(p.numel() for p in model.parameters()), sum(p.numel() for p in backend.parameters()))
        drives = torch.randn(7, model.graph.drive_width, dtype=torch.float64)
        observed = torch.full((7, model.graph.state_width), float("nan"), dtype=drives.dtype)
        observed[::2, 3] = 0.6
        clamp = Clamped(observed, torch.isfinite(observed))
        a = infer(model, drives, clamped=clamp)
        b = infer(backend, drives, clamped=clamp)
        torch.testing.assert_close(a.state, b.state, rtol=0, atol=1e-13)
        self.assertEqual(b.state[0, 3].item(), 0.6)

    def test_packed_backend_with_isolated_nodes(self):
        graph = make_graph(2, "empty", width=1, drive=2)
        model = teacher(graph, 10)
        self.assertEqual(group_links(graph), ())
        drives = torch.ones(4, graph.drive_width)
        torch.testing.assert_close(infer(model, drives).state, infer(packed_from(model), drives).state)


class ConformalTests(unittest.TestCase):
    def sample(self, values, mask=None):
        target = torch.tensor(values, dtype=torch.float32)
        return Samples(torch.zeros(len(target), 2), target,
                       torch.ones_like(target, dtype=torch.bool) if mask is None else torch.tensor(mask))

    def test_finite_sample_rank_and_unbounded_case(self):
        data = self.sample([[0.0, 1.0], [2.0, 3.0], [3.0, 1.0], [4.0, 0.0]])
        guess = torch.zeros_like(data.targets)
        scale = torch.tensor([2.0, 1.0])
        interval = split_rectangle(guess, data, scale, alpha=0.40)
        self.assertEqual(interval.factor, 2.0)
        lower, upper = interval.bounds(torch.tensor([[1.0, 5.0]]))
        torch.testing.assert_close(lower, torch.tensor([[-3.0, 3.0]]))
        torch.testing.assert_close(upper, torch.tensor([[5.0, 7.0]]))
        self.assertEqual(split_rectangle(guess, data, scale, alpha=0.10).factor, float("inf"))

    def test_marginal_coverage_does_not_substitute_for_joint_coverage(self):
        graph = make_graph(2, "empty", width=1, drive=1)
        model = teacher(graph, 4)
        calibration = self.sample([[0.0, 0.5], [0.5, 0.1], [0.1, -0.5], [-0.5, 0.0]])
        region = split_rectangle(torch.zeros_like(calibration.targets), calibration, torch.ones(2), 0.25)
        truth = self.sample([[0.7, 0.0], [0.0, -0.7], [0.2, 0.2], [0.1, 0.2]])
        coverage = assess(region, torch.zeros_like(truth.targets), truth, model)
        self.assertEqual(coverage["simultaneous_coverage"], 0.5)
        self.assertEqual(coverage["per_domain_marginal_coverage"], {"D1": 0.75, "D2": 0.75})
        self.assertEqual(coverage["mean_full_width"], 1.0)

    def test_coordinate_scale_handles_missing_and_constant_training_state(self):
        sample = self.sample([[2.0, 1.0], [-2.0, 1.0], [99.0, 1.0]], [[True, True], [True, True], [False, True]])
        torch.testing.assert_close(coordinate_scale(sample), torch.tensor([2.0, 1e-5]))
        with self.assertRaisesRegex(ValueError, "complete aligned"):
            split_rectangle(torch.ones_like(sample.targets), sample, torch.ones(2), 0.6)
        lo, hi = wilson(8, 10)
        self.assertLess(lo, 0.8)
        self.assertGreater(hi, 0.8)


class AdaptiveInferenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_one_step_plan_equals_filtered_minimum_cost(self):
        filt = RegimeFilter(3, 0.1, 0.85)
        risks = np.array([[0.1, 0.7, 1.2], [0.7, 0.1, 0.8], [0.3, 0.7, 0.1]])
        planner = BeliefPlanner(filt, risks, 0.15, 0.96)
        history = filt.history(np.array([[1, 1], [0, 0], [1, 2], [2, 1]]))
        current = np.array([2, 1, 2, 0])
        belief = history[:, -1]
        np.testing.assert_array_equal(planner.choose(belief, current, 1), filter_actions(belief, risks, current, 0.15))
        possibilities, posterior = planner.outcomes(belief)
        np.testing.assert_allclose(possibilities.sum(axis=1), 1)
        np.testing.assert_allclose(posterior.sum(axis=2), 1)
        np.testing.assert_allclose(np.einsum("bo,bor->br", possibilities, posterior), belief @ filt.transitions)

    def test_multi_step_plan_optimizes_each_possible_next_hint(self):
        filt = RegimeFilter(2, 0.2, 0.80)
        risk = np.array([[0.0, 1.5], [0.9, 0.0]])
        planner = BeliefPlanner(filt, risk, 0.27, 0.9)
        belief = np.array([[0.38, 0.62]])
        expected = np.zeros((2, 2))
        for current in range(2):
            for choice in range(2):
                cost = belief[0] @ risk[:, choice] + 0.27 * (current != choice)
                for hint in range(2):
                    joint = (belief[0] @ filt.transitions) * filt.emissions[:, hint]
                    next_cost = min(joint @ risk[:, another] + joint.sum() * 0.27 * (choice != another)
                                    for another in range(2))
                    cost += 0.9 * next_cost
                expected[current, choice] = cost
        np.testing.assert_allclose(planner.costs(belief, 2)[0], expected)
        with self.assertRaisesRegex(ValueError, "normalized finite"):
            planner.costs(np.array([[0.25, 0.25]]), 2)

    def test_terminal_replay_does_not_bootstrap(self):
        replay = Replay.from_numpy(np.array([[[0.3, 0.7]]]), np.array([[1]]), np.eye(2), 0.2, 0.85)
        current, action, reward, later, discount = replay.draw(36, torch.Generator().manual_seed(0))
        old = current[:, 2:4].argmax(dim=1)
        torch.testing.assert_close(reward, -(action == 1).float() - 0.2 * (action != old))
        torch.testing.assert_close(discount, torch.zeros_like(discount))
        torch.testing.assert_close(later[:, -1], torch.zeros_like(later[:, -1]))

    def test_fitted_q_learns_action_preferences_in_observable_replay(self):
        filt = RegimeFilter(2, 0.02, 0.95)
        sequences = np.tile(np.array([[0, 0, 0], [1, 1, 1]]), (30, 1))
        beliefs = filt.history(sequences)
        replay = Replay.from_numpy(beliefs, sequences, np.array([[0.1, 1], [1, 0.1]]), 0.01, 0.88)
        fitted, audit = learn(replay, QSettings(updates=110, batch=64, seed=11, target_update=20))
        selected = fitted.choose(beliefs[:2, -1], np.array([1, 0]), 2, 3)
        np.testing.assert_array_equal(selected, np.array([0, 1]))
        self.assertEqual(audit["parameter_audit"]["changed_scalars"], audit["parameter_audit"]["scalars"])

    def test_lifted_coefficients_match_known_linear_system(self):
        rng = np.random.default_rng(72)
        design = rng.normal(size=(4, 5, 15, 3))
        true_weights = rng.normal(size=(4, 5, 3))
        targets = np.einsum("eltd,eld->elt", design, true_weights)
        estimated = estimate_coefficients(design, targets, penalty=1e-8)
        np.testing.assert_allclose(estimated, true_weights, rtol=0, atol=1e-8)
        with self.assertRaises(ValueError):
            estimate_coefficients(design, targets[:, :, :-1])

    def test_lift_scores_held_out_episodes_and_writes_observation_trace(self):
        with TemporaryDirectory() as directory:
            target = Path(directory)
            result = lift_experiment(target, quick=True)
            evidence = result["base-4"]
            self.assertGreater(evidence["lifted_nodes"], evidence["original_nodes"])
            self.assertGreater(evidence["test_networks"], 0)
            self.assertLess(evidence["metrics"]["active"]["prediction_mse"], evidence["metrics"]["prior"]["prediction_mse"])
            self.assertTrue((target / "episodes.json").is_file())


class StatisticalEvidenceTests(unittest.TestCase):
    def test_holm_preserves_order_and_controls_all_nulls(self):
        np.testing.assert_allclose(holm([0.04, 0.002, 0.011, 1.0]), [0.08, 0.008, 0.033, 1.0])
        with self.assertRaises(ValueError):
            holm([0.002, -0.1])

    def test_paired_bootstrap_resamples_the_same_indices_for_both_methods(self):
        baseline = np.logspace(-5, 5, num=250)
        metric, interval = ratio_interval(baseline * 0.16, baseline, draws=500)
        self.assertAlmostEqual(metric, 0.4)
        np.testing.assert_allclose(interval, [0.4, 0.4], atol=1e-14)
        self.assertLess(sign_flip(baseline * 0.16, baseline, draws=750), 0.01)
        self.assertGreater(sign_flip(baseline, baseline * 0.16, draws=750), 0.9)
        self.assertEqual(sign_flip(baseline, baseline, draws=30), 1.0)

    def test_scenario_loading_rejects_repeated_or_missing_rows(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "episodes.csv"
            for key_rows, error in (([0, 0], "Repeated"), ([0, 2], "Missing")):
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("case", "seed", "scenario", "crystal", "mean", "ridge", "local", "dense"))
                    writer.writerows(("test", 3, i, 1e-5, 0.2, 0.3, 0.5, 0.1) for i in key_rows)
                with self.assertRaisesRegex(ValueError, error):
                    rows(path)


if __name__ == "__main__":
    unittest.main()
