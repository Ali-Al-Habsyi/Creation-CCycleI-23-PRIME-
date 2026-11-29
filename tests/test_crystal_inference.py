from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from creation_prime.accelerate import anderson
from creation_prime.checkpoint import load, save
from creation_prime.dataset import Samples, load_csv, save_csv, synthetic
from creation_prime.diagnostics import (
    direct_adjoint, gradient_check, rayleigh_iteration, sampled_adjoint, truncated_adjoint,
)
from creation_prime.metrics import audit, measured_loss, paired_gain, score
from creation_prime.model import Crystal
from creation_prime.solve import Clamped, SolverOptions, equilibrium, infer
from creation_prime.topology import make_graph
from creation_prime.training import Training, predict, train


class NumericTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(137)
        torch.set_num_threads(1)
        self.graph = make_graph(4, "bidirectional", mode="gated")
        self.model = Crystal(self.graph)
        self.drive = torch.randn(7, self.graph.drive_width)

    def test_contraction_certificate_contains_reference_solution(self):
        result = infer(self.model, self.drive, SolverOptions(tolerance=2e-4))
        ref = infer(self.model.double(), self.drive.double(), SolverOptions(tolerance=1e-12))
        difference = (result.state.double() - ref.state).abs().max(dim=1).values
        self.assertTrue(torch.all(difference <= result.certified_error.double() + 2e-7))

    def test_clamped_and_accelerated_solvers_agree(self):
        fixed = torch.full((len(self.drive), self.graph.state_width), 0.15)
        mask = torch.zeros_like(fixed, dtype=torch.bool)
        mask[:, 2:5] = True
        clamped = Clamped(fixed, mask)
        baseline = infer(self.model, self.drive, clamped=clamped)
        faster = anderson(self.model, self.drive, clamped=clamped)
        torch.testing.assert_close(baseline.state, faster.state, rtol=0, atol=2e-5)
        torch.testing.assert_close(faster.state[mask], fixed[mask])
        self.assertLessEqual(faster.trace[-1]["max_certified_error"], 1e-5)
        self.assertGreaterEqual(faster.evaluations, faster.steps + 1)

    def test_adjoint_of_shared_channels_matches_difference_and_unroll(self):
        model = Crystal(make_graph(4, "complete", share=True, mode="mixed", hidden=(3,))).double()
        drive = torch.randn(1, model.graph.drive_width, dtype=torch.float64)
        checked = gradient_check(model, drive, picks=8)
        self.assertLess(checked["max_implicit_vs_unrolled_error"], 1e-8)
        self.assertLess(checked["max_central_difference_error"], 1e-6)

    def test_observed_state_is_constant_for_model_backprop(self):
        fixed = torch.ones(len(self.drive), self.graph.state_width)
        mask = torch.ones_like(fixed, dtype=torch.bool)
        fit = equilibrium(self.model, self.drive, clamped=Clamped(fixed, mask))
        fit.square().sum().backward()
        torch.testing.assert_close(fit, fixed)
        self.assertTrue(all(float(parameter.grad.abs().sum()) == 0 for parameter in self.model.parameters()))

    def test_induced_norm_tail_and_negative_walk_weights(self):
        matrix = np.array([[0.0, -0.15], [0.24, 0.02]])
        gradient = np.array([0.70, -0.9])
        exact = direct_adjoint(matrix, gradient)
        approx, bound = truncated_adjoint(matrix, gradient, depth=4)
        self.assertLessEqual(np.linalg.norm(approx - exact, ord=1), bound)
        monte_carlo, standard = sampled_adjoint(matrix, gradient, samples=7000, seed=71)
        self.assertTrue((abs(monte_carlo - exact) < 5 * standard + 1e-3).all())

    def test_rayleigh_uses_actual_eigenpair_residual(self):
        matrix = np.array([[0.72, 0.1], [0.0, 0.15]])
        estimate = rayleigh_iteration(matrix, np.array([1.0, 0.4]), shift=0.65)
        self.assertTrue(estimate.converged)
        self.assertAlmostEqual(estimate.value.real, 0.72, places=8)
        self.assertLess(estimate.residual, 1e-10)

    def test_masked_nan_never_affects_gradient(self):
        samples = Samples(
            torch.zeros(1, 1), torch.tensor([[0.2, float("nan")]]), torch.tensor([[True, False]]),
        )
        estimate = torch.tensor([[0.3, 90.0]], requires_grad=True)
        measured_loss(estimate, samples).backward()
        torch.testing.assert_close(estimate.grad, torch.tensor([[0.2, 0.0]]))

    def test_roundtrip_does_not_change_float_precision(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "fit.pt"
            self.model.double()
            save(path, self.model)
            restored = load(path)
            after = infer(restored, self.drive.double()).state
            original = infer(self.model, self.drive.double()).state
            torch.testing.assert_close(after, original, atol=0, rtol=0)
            self.assertTrue(all(p.dtype == torch.float64 for p in restored.parameters()))

    def test_partial_csv_roundtrip_and_no_targets_read(self):
        y = torch.randn(len(self.drive), self.graph.state_width)
        mask = torch.ones_like(y, dtype=torch.bool)
        mask[3, 2] = False
        with TemporaryDirectory() as root:
            path = Path(root) / "data.csv"
            save_csv(path, self.graph, Samples(self.drive, y, mask))
            loaded = load_csv(path, self.graph)
            torch.testing.assert_close(loaded.drives, self.drive)
            torch.testing.assert_close(loaded.targets[mask], y[mask])
            torch.testing.assert_close(loaded.mask, mask)
            torch.testing.assert_close(load_csv(path, self.graph, with_targets=False), self.drive)

    def test_training_checkpoint_uses_validation_and_moves_parameters(self):
        graph = make_graph(3, "ring")
        data = synthetic(graph, 413, 11, sizes=(180, 40, 75))
        model = Crystal(graph)
        baseline = float(measured_loss(predict(model, data.test), data.test))
        outcome = train(model, data, Training(warmup=44, refinement=8, validation_every=11))
        after = float(measured_loss(predict(model, data.test), data.test))
        self.assertLess(after, baseline * 0.25)
        self.assertGreater(outcome["best_step"], 0)
        self.assertEqual(outcome["parameters"]["changed_scalars"], outcome["parameters"]["scalars"])

    def test_constant_targets_have_an_explicit_undefined_normalized_score(self):
        truth = torch.ones(4, 2)
        sample = Samples(torch.zeros(4, 1), truth, torch.ones_like(truth, dtype=torch.bool))
        result = score(truth, sample, truth[0])
        self.assertEqual(result["mse"], 0)
        self.assertIsNone(result["normalized_rmse"])

    def test_paired_inference_uses_scenario_differences(self):
        values = np.linspace(0, 0.2, 20)
        result = paired_gain(values, values + 0.5, draws=246)
        self.assertAlmostEqual(result["mean_mse_reduction"], 0.5)
        np.testing.assert_allclose(result["interval95"], [0.5, 0.5])
        with self.assertRaises(ValueError):
            paired_gain(values, values[:2])


if __name__ == "__main__":
    unittest.main()
