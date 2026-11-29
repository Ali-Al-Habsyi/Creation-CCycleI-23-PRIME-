"""Learn sparse cyclic interlinks from synchronized, fully observed data."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .checkpoint import json_file
from .topology import pairs


@dataclass(frozen=True)
class CyclicMap:
    links: np.ndarray
    drives: np.ndarray
    bias: np.ndarray

    @property
    def row_norm(self) -> float:
        return float(np.linalg.norm(self.links, ord=np.inf))

    def predict(self, inputs: np.ndarray, tolerance: float = 1e-10) -> np.ndarray:
        if inputs.ndim != 2 or inputs.shape[1] != self.drives.shape[1]:
            raise ValueError("Observation drives have the wrong width")
        q = self.row_norm
        if q >= 1:
            raise ValueError("Inference requires a contractive coefficient matrix")
        base = inputs @ self.drives.T + self.bias
        current = np.zeros_like(base)
        for _ in range(800):
            state = np.tanh(base + current @ self.links.T)
            if np.max(np.abs(state - current)) <= tolerance * (1 - q):
                return current
            current = state
        raise RuntimeError("Unconverged identified model")


def project_rows(weights: np.ndarray, rate: float) -> np.ndarray:
    """Radially enforce an infinity-norm bound without creating new edges."""
    sizes = np.abs(weights).sum(axis=1, keepdims=True)
    return weights * (rate / np.maximum(sizes, rate))


def fit(
    x: np.ndarray, states: np.ndarray, *, alpha: float, limit: float = 0.86,
    steps: int = 2400, support: np.ndarray | None = None,
) -> CyclicMap:
    """Fit a one-layer equilibrium. States must be measured during calibration."""
    if (x.ndim != 2 or states.ndim != 2 or len(x) != len(states)
            or min(len(x), x.shape[1], states.shape[1], steps) < 1):
        raise ValueError("Drives and states must be nonempty aligned sample matrices")
    if alpha < 0 or not 0 < limit < 1 or not np.isfinite(x).all() or not (abs(states) < 1).all():
        raise ValueError("Need finite inputs, interior tanh states, and valid penalty and limit")
    width = states.shape[1]
    allowed = ~np.eye(width, dtype=bool) if support is None else np.asarray(support, dtype=bool)
    if allowed.shape != (width, width):
        raise ValueError("Support matrix does not match the state width")
    affine = np.column_stack((np.ones(len(x)), x))
    if np.linalg.matrix_rank(affine) != affine.shape[1]:
        raise ValueError("Calibration drives and intercept need full column rank")
    basis, _ = np.linalg.qr(affine)
    target = np.arctanh(states)
    evidence = states - basis @ (basis.T @ states)
    outcome = target - basis @ (basis.T @ target)
    correlation = evidence.T @ outcome / len(x)
    gram = evidence.T @ evidence / len(x)
    curvature = float(np.linalg.eigvalsh(gram)[-1])
    weights = np.zeros((width, width))

    if curvature > 1e-12:
        current = weights.copy()
        factor = 1.0
        for _ in range(steps):
            proposal = current - (gram @ current - correlation) / curvature
            next_ = np.sign(proposal) * np.maximum(0, np.abs(proposal) - alpha / curvature)
            next_ *= allowed.T
            if np.max(np.abs(next_ - weights)) < 1e-10:
                weights = next_
                break
            next_factor = (1 + np.sqrt(1 + 4 * factor**2)) / 2
            current = next_ + (factor - 1) / next_factor * (next_ - weights)
            weights, factor = next_, next_factor
    links = project_rows(weights.T, limit)
    coefficients, *_ = np.linalg.lstsq(affine, target - states @ links.T, rcond=None)
    return CyclicMap(links, coefficients[1:].T, coefficients[0])


def _train_data(count: int, pattern: str, seed: int) -> tuple[CyclicMap, list[tuple[np.ndarray, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    ninputs = 3
    links = np.zeros((count, count))
    for source, target in pairs(count, pattern):
        links[target, source] = rng.uniform(0.20, 0.68) * rng.choice((-1.0, 1.0))
    links = project_rows(links, 0.70)
    drives = rng.normal(0, 0.58, size=(count, ninputs))
    bias = rng.normal(0, 0.12, size=count)
    system = CyclicMap(links, drives, bias)
    choices = []
    for idx, amount in enumerate((950, 260, 430)):
        bucket = np.random.default_rng([seed, idx, 777])
        x = bucket.normal(0, 0.64, size=(amount, ninputs))
        states = system.predict(x)
        if idx == 0:
            states = np.clip(states + bucket.normal(0, 0.0012, size=states.shape), -0.999, 0.999)
        choices.append((x, states))
    return system, choices


def support_metrics(estimate: np.ndarray, actual: np.ndarray, cutoff: float) -> dict:
    proposed = np.abs(estimate) > cutoff
    truth = np.abs(actual) > 0.0
    hit = int((proposed & truth).sum())
    extra = int((proposed & ~truth).sum())
    missed = int((~proposed & truth).sum())
    return {
        "true_positive": hit, "false_positive": extra, "false_negative": missed,
        "precision": hit / (hit + extra) if hit + extra else None,
        "recall": hit / (hit + missed) if hit + missed else None,
        "f1": 2 * hit / (2 * hit + extra + missed) if 2 * hit + extra + missed else None,
    }


def evaluate(model: CyclicMap, sample: tuple[np.ndarray, np.ndarray], actual: CyclicMap) -> dict:
    x, y = sample
    prediction = model.predict(x)
    mse = float(np.mean((prediction - y)**2))
    base = float(np.mean((y - y.mean(axis=0))**2))
    return {
        "mse": mse, "normalized_rmse": float(np.sqrt(mse / base)),
        "row_sum_bound": model.row_norm, "absolute_weight_rmse": float(np.sqrt(np.mean((model.links - actual.links)**2))),
        "edge_recovery_at_0_03": support_metrics(model.links, actual.links, 0.03),
    }


def experiment(out: Path) -> dict:
    trials = {}
    for count, pattern in ((6, "ring"), (9, "bidirectional"), (14, "clustered")):
        truth, (training, validation, testing) = _train_data(count, pattern, seed=700 + count)
        candidates = [
            (penalty, fit(*training, alpha=penalty),)
            for penalty in (0.0, 1e-5, 5e-5, 0.0001, 0.0003, 0.001)
        ]
        calibration = []
        for penalty, model in candidates:
            mse = float(np.mean((model.predict(validation[0]) - validation[1])**2))
            calibration.append({"alpha": penalty, "mse": mse})
        best = min(range(len(calibration)), key=lambda i: calibration[i]["mse"])
        selected = candidates[best][1]
        trials[f"{pattern}-{count}"] = {
            "training": len(training[0]), "validation": len(validation[0]), "test": len(testing[0]),
            "calibration": calibration, "selected_alpha": candidates[best][0],
            "test_selected": evaluate(selected, testing, truth),
            "test_unpenalized": evaluate(candidates[0][1], testing, truth),
            "true_matrix": truth.links.tolist(), "estimated_matrix": selected.links.tolist(),
            "chosen_drive_matrix": selected.drives.tolist(), "chosen_bias": selected.bias.tolist(),
        }
    json_file(out / "identification.json", trials)
    return trials
