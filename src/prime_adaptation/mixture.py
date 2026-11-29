"""Sequential Bayesian weights over calibrated Gaussian field models."""

import numpy as np

from crossdl.world import Observation
from prime_solution.active import FieldDesign
from prime_team.coordinator import ActionCost, Coordinator
from prime_team.simulator import FieldModel


class MixtureObserver:
    """Maintain each component posterior and weight it by predictive evidence."""

    def __init__(self, design: FieldDesign, models: tuple[FieldModel, ...]):
        if not models:
            raise ValueError("Supply at least one calibrated field model")
        self.components = tuple(Coordinator(design, m.mean, m.features) for m in models)
        self.log_weights = np.full(len(models), -np.log(len(models)))
        self.weight_history: list[list[float]] = []

    @property
    def weights(self) -> np.ndarray:
        return np.exp(self.log_weights)

    def update(self, readings: tuple[Observation, ...]) -> tuple[int, int]:
        batch = self.components[0].measurements(readings)
        evidence = np.array([c.assimilate(batch, evidence=True) for c in self.components])
        next_weights = self.log_weights + evidence
        self.log_weights = next_weights - np.logaddexp.reduce(next_weights)
        self.weight_history.append(self.weights.tolist())
        return batch.raw_count, batch.unique_count

    def predict(self, tick: int) -> np.ndarray:
        return self.weights @ np.stack([component.predict(tick) for component in self.components])

    def choose(
        self, positions: tuple[tuple[int, ...], tuple[int, ...]], costs: ActionCost, *, joint: bool
    ) -> tuple[int, int]:
        candidates = [component.action_scores(positions, costs) for component in self.components]
        weights = self.weights
        if joint:
            score = np.tensordot(weights, np.stack([value[0] for value in candidates]), axes=1)
            first, second = np.unravel_index(np.argmin(score), score.shape)
            return int(first), int(second)
        scores = np.tensordot(weights, np.array([value[1] for value in candidates]), axes=1)
        return int(np.argmin(scores[0])), int(np.argmin(scores[1]))
