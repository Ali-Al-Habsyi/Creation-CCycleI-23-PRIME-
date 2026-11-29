"""Bayesian regime filtering and memory for topology switching."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RegimeFilter:
    classes: int
    transition_probability: float
    hint_reliability: float

    def __post_init__(self) -> None:
        if self.classes < 2 or not 0 <= self.transition_probability < 1 or not 0 < self.hint_reliability < 1:
            raise ValueError("Invalid regime filter specification")

    @property
    def transitions(self) -> np.ndarray:
        change = self.transition_probability
        matrix = np.full((self.classes, self.classes), change / (self.classes - 1))
        np.fill_diagonal(matrix, 1 - change)
        return matrix

    @property
    def emissions(self) -> np.ndarray:
        probability = self.hint_reliability
        matrix = np.full((self.classes, self.classes), (1 - probability) / (self.classes - 1))
        np.fill_diagonal(matrix, probability)
        return matrix

    def history(self, hints: np.ndarray) -> np.ndarray:
        """Filter parallel observation sequences without seeing the hidden regimes."""
        hints = np.asarray(hints)
        if (hints.ndim != 2 or not hints.size or not np.issubdtype(hints.dtype, np.integer)
                or (hints < 0).any() or (hints >= self.classes).any()):
            raise ValueError("Hints must be a nonempty matrix of valid regime indices")
        out = np.empty((*hints.shape, self.classes))
        previous = np.full((len(hints), self.classes), 1 / self.classes)
        transitions = self.transitions
        emissions = self.emissions
        for tick, hint in enumerate(hints.T):
            predicted = previous @ transitions
            corrected = predicted * emissions[:, hint].T
            previous = corrected / corrected.sum(axis=1, keepdims=True)
            out[:, tick] = previous
        return out


def belief_symbols(probabilities: np.ndarray) -> np.ndarray:
    """Quantize certainty while preserving which regime has the largest probability."""
    thresholds = (0.60, 0.82, 0.95)
    certainty = np.searchsorted(thresholds, probabilities.max(axis=-1), side="right")
    return 4 * probabilities.argmax(axis=-1) + certainty


def filter_actions(probability: np.ndarray, loss_table: np.ndarray, current: np.ndarray, fee: float) -> np.ndarray:
    expected = probability @ loss_table
    costs = fee * (np.arange(loss_table.shape[1]) != current[:, None])
    return np.argmin(expected + costs, axis=-1)


def train_filtered_q(
    regimes: np.ndarray, probabilities: np.ndarray, matrix: np.ndarray,
    *, fee: float, discount: float, rate: float, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Q on filter-provided belief bins with the same simulated calibration rewards."""
    rng = np.random.default_rng(seed)
    states = belief_symbols(probabilities)
    k = matrix.shape[0]
    q = np.zeros((4 * k, k, k))
    counts = np.zeros_like(q, dtype=int)
    for i, (truth, observed) in enumerate(zip(regimes, states)):
        current = int(rng.integers(k))
        exploration = 0.07 + 0.32 * (1 - i / len(regimes))
        for tick, (label, state) in enumerate(zip(truth, observed)):
            action = int(rng.integers(k)) if rng.random() < exploration else int(q[state, current].argmax())
            reward = -matrix[label, action] - fee * (current != action)
            next_q = q[observed[tick + 1], action].max() if tick + 1 < len(truth) else 0.0
            q[state, current, action] += rate * (reward + discount * next_q - q[state, current, action])
            counts[state, current, action] += 1
            current = action
    return q, counts


def filtered_q_action(
    q: np.ndarray, counts: np.ndarray, symbols: np.ndarray, current: np.ndarray, fallback: np.ndarray,
) -> np.ndarray:
    """Use calibrated decisions when all candidate actions were sampled for the current bin."""
    enough_data = (counts[symbols, current] > 0).all(axis=-1)
    proposed = q[symbols, current].argmax(axis=-1)
    return np.where(enough_data, proposed, fallback)
