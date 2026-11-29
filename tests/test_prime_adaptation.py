import unittest

import numpy as np

from crossdl.world import WorldConfig
from prime_adaptation.__main__ import UnseenScene
from prime_adaptation.mixture import MixtureObserver
from prime_solution.active import FieldDesign
from prime_team.coordinator import Coordinator
from prime_team.evidence import predictive_log_density
from prime_team.simulator import FieldModel, TeamScene


class PredictiveEvidenceTests(unittest.TestCase):
    def test_latent_evidence_matches_dense_gaussian(self):
        rng = np.random.default_rng(71)
        square = rng.normal(size=(4, 4))
        precision = np.eye(4) + square.T @ square
        center = rng.normal(size=4)
        information = precision @ center
        design = rng.normal(size=(19, 4))
        variance = rng.uniform(0.01, 0.3, size=len(design))
        scale = np.sqrt(variance)
        reading = rng.normal(size=len(design))
        whitened = design / scale[:, None]
        posterior = precision + whitened.T @ whitened
        reduced = predictive_log_density(
            precision, information, posterior, whitened, reading / scale, scale
        )

        covariance = np.diag(variance) + design @ np.linalg.solve(precision, design.T)
        residual = reading - design @ center
        dense = -0.5 * (
            len(design) * np.log(2 * np.pi) + np.linalg.slogdet(covariance)[1]
            + residual @ np.linalg.solve(covariance, residual)
        )
        self.assertAlmostEqual(reduced, dense, places=9)

    def test_same_measurement_is_not_scored_twice(self):
        design = FieldDesign(WorldConfig(horizon=2))
        scene = TeamScene(design, 19, shifted=False, colocated=True)
        frames, cells = design.config.horizon + 2, design.config.size**2
        model = FieldModel(np.zeros((frames, cells)), np.ones((frames, cells, 1)) / 6)
        alternative = FieldModel(model.mean + 0.5, model.features)
        sample, duplicate = scene.read()
        single, pair = (MixtureObserver(design, (model, alternative)) for _ in range(2))
        single.update((sample,))
        raw, unique = pair.update((sample, duplicate))
        self.assertEqual(raw, unique * 2)
        np.testing.assert_array_equal(single.weights, pair.weights)
        self.assertAlmostEqual(pair.weights.sum(), 1.0)
        np.testing.assert_array_equal(single.predict(1), pair.predict(1))

    def test_identical_components_match_single_observer(self):
        design = FieldDesign(WorldConfig(horizon=2))
        scene = TeamScene(design, 21, shifted=False, colocated=False)
        frames, cells = design.config.horizon + 2, design.config.size**2
        model = FieldModel(np.zeros((frames, cells)), np.ones((frames, cells, 1)) / 6)
        mixture = MixtureObserver(design, (model, model))
        single = Coordinator(design, model.mean, model.features)
        for reading in (scene.read(), scene.step((0, 1)), scene.step((1, 0))):
            single.update(reading)
            mixture.update(reading)
            np.testing.assert_allclose(mixture.weights, [0.5, 0.5])
            np.testing.assert_allclose(mixture.predict(mixture.components[0].tick), single.predict(single.tick))

    def test_unseen_disturbance_preserves_sensing_protocol(self):
        design = FieldDesign(WorldConfig(horizon=2, dimensions=3))
        nominal = TeamScene(design, 32, shifted=False, colocated=False)
        unseen = UnseenScene(design, 32, colocated=False)
        a, _ = nominal.step((7, 2))
        b, _ = unseen.step((7, 2))
        self.assertEqual(a.position, b.position)
        self.assertEqual(a.lens, b.lens)
        np.testing.assert_array_equal(a.pixels[1:], b.pixels[1:])
        visible = a.pixels[1].astype(bool)
        self.assertTrue(np.any(a.pixels[0, visible] != b.pixels[0, visible]))
        np.testing.assert_array_equal(a.pixels[0, ~visible], b.pixels[0, ~visible])


if __name__ == "__main__":
    unittest.main()
