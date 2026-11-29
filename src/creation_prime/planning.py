"""Short-horizon exact belief-tree planning for architecture switching."""

from dataclasses import dataclass

import numpy as np

from .regimes import RegimeFilter


@dataclass(frozen=True)
class BeliefPlanner:
    filter: RegimeFilter
    calibration_loss: np.ndarray
    fee: float
    discount: float

    def __post_init__(self) -> None:
        n = self.filter.classes
        if self.calibration_loss.shape != (n, n) or not np.isfinite(self.calibration_loss).all():
            raise ValueError("Supply a finite loss for each regime and candidate")
        if self.fee < 0 or not 0 < self.discount <= 1:
            raise ValueError("Use nonnegative switching fees and a discount in (0, 1]")

    @property
    def switching(self) -> np.ndarray:
        labels = np.arange(self.filter.classes)
        return self.fee * (labels[:, None] != labels[None, :])

    def outcomes(self, belief: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict all public next hints and the corresponding posterior distributions."""
        forecast = belief @ self.filter.transitions
        joint = forecast[:, :, None] * self.filter.emissions[None]
        probability = joint.sum(axis=1)
        posterior = np.moveaxis(joint / probability[:, None, :], 1, 2)
        return probability, posterior

    def costs(self, belief: np.ndarray, horizon: int) -> np.ndarray:
        if type(horizon) is not int or not 1 <= horizon <= 4:
            raise ValueError("Enumerated planning supports horizons one to four")
        if belief.ndim != 2 or belief.shape[-1] != self.filter.classes or not len(belief):
            raise ValueError("Supply a batch of beliefs over regimes")
        if not np.isfinite(belief).all() or (belief < 0).any() or not np.allclose(belief.sum(axis=1), 1):
            raise ValueError("Expected normalized finite probabilities")
        return self._solve(belief, horizon, self.switching)

    def _solve(self, belief: np.ndarray, horizon: int, switches: np.ndarray) -> np.ndarray:
        n = self.filter.classes
        instant = belief @ self.calibration_loss
        if horizon == 1:
            return instant[:, None, :] + switches
        probability, successor = self.outcomes(belief)
        next_cost = self._solve(successor.reshape(-1, n), horizon - 1, switches)
        # At each public hint choose the best action conditional on the last architecture.
        continuation = next_cost.min(axis=2).reshape(len(belief), n, n)
        expected = np.einsum("bo,boa->ba", probability, continuation)
        return (instant + self.discount * expected)[:, None, :] + switches

    def choose(self, belief: np.ndarray, current: np.ndarray, horizon: int) -> np.ndarray:
        if current.shape != (len(belief),) or not ((current >= 0) & (current < self.filter.classes)).all():
            raise ValueError("The last architecture must be defined for every episode")
        values = self.costs(belief, horizon)
        return values[np.arange(len(current)), current].argmin(axis=-1)
