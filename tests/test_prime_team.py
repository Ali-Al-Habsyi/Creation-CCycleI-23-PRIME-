import unittest

import numpy as np

from crossdl.world import Lens, WorldConfig, action_index
from prime_solution.active import FieldDesign
from prime_team.coordinator import ActionCost, Coordinator, joint_precision
from prime_team.identification import identification_demo, recover_weights
from prime_team.simulator import TeamScene, fit_model


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.design = FieldDesign(WorldConfig(horizon=2, slip_probability=1))
        self.model = fit_model(self.design, list(range(10, 20)), shifted=False)

    def observer(self):
        return Coordinator(self.design, self.model.mean, self.model.features)

    def test_shared_readings_are_fused_once(self):
        scene = TeamScene(self.design, 2, shifted=False, colocated=True)
        a, b = scene.read()
        np.testing.assert_array_equal(a.pixels, b.pixels)
        first = self.observer()
        both = self.observer()
        single_raw, single_unique = first.update((a,))
        team_raw, team_unique = both.update((a, b))
        self.assertEqual(single_raw, single_unique)
        self.assertEqual(team_raw, 2 * team_unique)
        np.testing.assert_array_equal(first.precision, both.precision)
        np.testing.assert_array_equal(first.information, both.information)
        with self.assertRaises(ValueError):
            both.update((a, b))

    def test_mixed_lens_cells_contribute_separate_information(self):
        scene = TeamScene(self.design, 3, shifted=False, colocated=True)
        a, b = scene.step((action_index(0, Lens.WIDE), action_index(0, Lens.FOCUSED)))
        observer = self.observer()
        total, unique = observer.update((a, b))
        self.assertEqual(total, unique)
        separate = self.observer()
        separate.update((a,))
        self.assertGreater(np.trace(observer.precision), np.trace(separate.precision))

    def test_pair_information_matches_a_brute_force_union(self):
        left = np.array([[1, 0, 1], [1, 1, 0]], dtype=bool)
        right = np.array([[0, 0, 1], [0, 1, 1]], dtype=bool)
        contributions = np.array([[2., 1.], [3., 1.], [5., 1.]])
        result = joint_precision(left, right, contributions)
        expected = np.array([[contributions[a | b].sum(axis=0) for b in right] for a in left])
        np.testing.assert_array_equal(result, expected)

    def test_motion_fees_with_certain_slip(self):
        scene = TeamScene(self.design, 2, shifted=False, colocated=True)
        observer = self.observer()
        observer.update(scene.read())
        costs = ActionCost()
        joint, individual = observer.action_scores(scene.positions, costs)
        for lens in Lens:
            stay = action_index(0, lens)
            move = action_index(1, lens)
            np.testing.assert_allclose(joint[move, :] - joint[stay, :], costs.move / 2)
            self.assertAlmostEqual(individual[0][move] - individual[0][stay], costs.move / 2)
        pair = observer.choose(scene.positions, costs, joint=True)
        self.assertEqual(joint[pair], joint.min())

    def test_learning_discovers_nominal_and_expanded_rank(self):
        nominal = self.model
        expanded = fit_model(self.design, list(range(10, 30)), shifted=True)
        self.assertEqual(nominal.features.shape[-1], 6)
        self.assertEqual(expanded.features.shape[-1], 8)
        nominal_scene = TeamScene(self.design, 83, shifted=False, colocated=False)
        h = nominal.features.reshape(-1, 6)
        response = (nominal_scene.clean - nominal.mean).ravel()
        recovered = h @ np.linalg.lstsq(h, response, rcond=None)[0]
        np.testing.assert_allclose(response, recovered, atol=1e-7)

    def test_shift_changes_signal_only_on_visible_cells(self):
        clean = TeamScene(self.design, 7, shifted=False, colocated=True)
        moved = TeamScene(self.design, 7, shifted=True, colocated=True)
        base, _ = clean.step((action_index(0, Lens.FOCUSED), 0))
        shifted, _ = moved.step((action_index(0, Lens.FOCUSED), 0))
        np.testing.assert_array_equal(base.pixels[1:], shifted.pixels[1:])
        mask = base.pixels[1].astype(bool)
        self.assertTrue(np.any(base.pixels[0][mask] != shifted.pixels[0][mask]))
        np.testing.assert_array_equal(base.pixels[0][~mask], shifted.pixels[0][~mask])


class IdentificationTests(unittest.TestCase):
    def test_partial_observation_examples(self):
        result = identification_demo()
        self.assertLess(result["sparse_topology"]["max_weight_error"], 1e-10)
        self.assertLess(result["sparse_topology"]["held_out_output_rmse"], 1e-10)
        counterexample = result["dense_counterexample"]
        self.assertAlmostEqual(counterexample["weight_change_l2"], 0.1)
        self.assertLess(counterexample["max_transfer_change"], 1e-12)
        self.assertLess(counterexample["new_maximum_absolute_row_sum"], 1)

    def test_unidentifiable_column_is_rejected(self):
        drives = np.eye(3)
        observed = drives[:, :1]
        edges = np.ones((3, 3), dtype=bool)
        np.fill_diagonal(edges, False)
        with self.assertRaisesRegex(ValueError, "edges leaving source"):
            recover_weights(drives, observed, np.eye(3)[:1], edges)
        with self.assertRaisesRegex(ValueError, "input excitation"):
            recover_weights(drives[:2], observed[:2], np.eye(3)[:1], edges)


if __name__ == "__main__":
    unittest.main()
