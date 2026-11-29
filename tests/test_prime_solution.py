import unittest

import numpy as np
import torch

from crossdl.walker import RewardConfig
from crossdl.world import FieldWorld, Lens, WorldConfig, action_index
from prime_solution.active import INTERFERENCE_MAX, NOISE_SCALE, FieldDesign, FourierObserver, evaluate_policy
from prime_solution.equilibrium import fit_observed_tanh, graph_demo, schur_state, solve_linear, solve_tanh
from prime_solution.routing import routes, validation_routes


class ObservationTests(unittest.TestCase):
    def test_information_updates_match_one_batch_with_heterogeneous_noise(self):
        config = WorldConfig(dimensions=3, horizon=2, slip_probability=0)
        world = FieldWorld(config, seed=71)
        design = FieldDesign(config)
        observer = FourierObserver(design)
        prior = observer.precision.copy()
        all_basis, all_readings = [], []
        for reading in (world.observe(), world.step(action_index(6, Lens.FOCUSED))):
            observer.observe(reading)
            window = design.window(reading.position)
            pixels = reading.pixels.reshape(4, -1)[:, window.valid]
            keep = pixels[1].astype(bool)
            scale = NOISE_SCALE[reading.lens] * INTERFERENCE_MAX * pixels[3, keep]
            all_basis.extend(design.field_basis[(reading.tick, *window.cells)][keep] / scale[:, None])
            all_readings.extend(pixels[0, keep] / scale)
        basis = np.asarray(all_basis)
        fitted = np.linalg.solve(prior + basis.T @ basis, basis.T @ np.asarray(all_readings))
        window = design.window(reading.position)
        patch, forecast = observer.predict()
        np.testing.assert_allclose(
            patch.ravel()[window.valid],
            design.field_basis[(reading.tick, *window.cells)] @ fitted,
            atol=2e-7,
        )
        self.assertAlmostEqual(
            forecast, design.field_basis[(reading.tick + 1, *reading.position)] @ fitted, places=6
        )
        with self.assertRaises(ValueError):
            observer.observe(reading)

    def test_planner_accounts_for_slips_and_terminal_horizon(self):
        config = WorldConfig(horizon=1, slip_probability=1)
        world = FieldWorld(config, seed=3)
        observer = FourierObserver(FieldDesign(config))
        observer.observe(world.observe())
        reward = RewardConfig()
        costs = observer.action_costs(reward, lookahead=True)
        np.testing.assert_allclose(costs, observer.action_costs(reward, lookahead=False))
        for motion in range(1, len(config.motions)):
            for lens in Lens:
                self.assertAlmostEqual(costs[action_index(motion, lens)] - costs[int(lens)], reward.move_cost)
        observer.observe(world.step(observer.choose(reward, lookahead=True)))
        with self.assertRaises(ValueError):
            observer.choose(reward, lookahead=True)

    def test_paired_rollouts_are_deterministic(self):
        design = FieldDesign(WorldConfig(horizon=3))
        first = evaluate_policy(design, [7, 23], "rollout")
        self.assertEqual(first, evaluate_policy(design, [7, 23], "rollout"))
        self.assertEqual([row["scenario_seed"] for row in first], [7, 23])
        self.assertTrue(all(np.isfinite(row["return"]) for row in first))


class EquilibriumTests(unittest.TestCase):
    def test_linear_cycle_and_elimination(self):
        # Unique linear equilibrium can exist outside the contraction regime.
        weights = np.array([[0, 2], [2, 0]])
        drive = np.array([0.5, -0.2])
        state = solve_linear(weights, drive)
        np.testing.assert_allclose(state, weights @ state + drive)
        np.testing.assert_allclose(schur_state(weights, drive, (1,)), state[[1]])
        with self.assertRaises(ValueError):
            solve_tanh(weights, drive)
        with self.assertRaises(np.linalg.LinAlgError):
            solve_linear(np.array([[0, 1], [1, 0]]), drive)

    def test_weight_recovery_requires_identifiability(self):
        states = np.zeros((3, 2))
        with self.assertRaisesRegex(ValueError, "identify row"):
            fit_observed_tanh(states, np.zeros_like(states), [[False, True], [False, False]])

    def test_gradients_and_walk_bound(self):
        demo = graph_demo()
        self.assertLess(demo["schur_agreement_inf"], 1e-12)
        self.assertLess(demo["nonlinear_error_bound_inf"], 1e-12)
        self.assertLess(demo["weights_gradient_max_error"], 1e-7)
        self.assertLess(demo["drive_gradient_max_error"], 1e-7)
        for entry in demo["walks"]:
            self.assertLessEqual(entry["adjoint_error_l1"], entry["tail_bound_l1"])
        self.assertLess(demo["walks"][-1]["adjoint_error_l1"], 1e-8)
        recovery = demo["full_state_weight_recovery"]
        self.assertLess(recovery["max_weight_error"], 1e-8)
        self.assertLess(recovery["test_state_rmse"], 1e-8)


class RoutingTests(unittest.TestCase):
    def test_all_simple_paths_enumerated(self):
        result = routes(("D1", "D2", "D3", "D4", "D5"), "D1", "D5")
        self.assertEqual(len(result), 16)
        self.assertEqual(len(set(result)), 16)
        self.assertTrue(all(len(set(path)) == len(path) for path in result))

    def test_test_targets_do_not_select_the_route(self):
        class MockStar:
            def predict(self, path, values):
                return torch.ones_like(values) * int(len(path) > 2)

        validation = {f"D{i}": torch.ones(3, 1) for i in range(1, 6)}
        testing = {f"D{i}": torch.zeros(3, 1) for i in range(1, 6)}
        result = validation_routes(MockStar(), validation, testing)
        self.assertEqual(result["D1"]["selected"], ("D1", "D2", "D5"))
        self.assertEqual(result["D1"]["test_direct_mse"], 0.0)
        self.assertEqual(result["D1"]["test_selected_mse"], 1.0)


if __name__ == "__main__":
    unittest.main()
