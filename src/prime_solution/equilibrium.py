"""Cyclic CrossDL equations and implicit gradients for finite networks."""

from dataclasses import dataclass

import numpy as np


def _system(weights: np.ndarray, drive: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weights = np.asarray(weights, dtype=np.float64)
    drive = np.asarray(drive, dtype=np.float64)
    if drive.ndim != 1 or not drive.size or weights.shape != (drive.size, drive.size):
        raise ValueError("Supply a nonempty drive vector and a square weight matrix of its size")
    if not (np.isfinite(weights).all() and np.isfinite(drive).all()):
        raise ValueError("Weights and drive must be finite")
    return weights, drive


def solve_linear(weights: np.ndarray, drive: np.ndarray) -> np.ndarray:
    """Solve x = W x + b. Raises LinAlgError for a singular system."""
    weights, drive = _system(weights, drive)
    return np.linalg.solve(np.eye(drive.size) - weights, drive)


def schur_state(weights: np.ndarray, drive: np.ndarray, retained: tuple[int, ...]) -> np.ndarray:
    """Eliminate auxiliary coordinates and solve for a selected block."""
    weights, drive = _system(weights, drive)
    if not retained or len(set(retained)) != len(retained):
        raise ValueError("Retained coordinates must be nonempty and distinct")
    if not all(0 <= index < drive.size for index in retained):
        raise ValueError("Retained coordinate out of range")
    eliminated = tuple(index for index in range(drive.size) if index not in retained)
    system = np.eye(drive.size) - weights
    leading = system[np.ix_(retained, retained)]
    if not eliminated:
        return np.linalg.solve(leading, drive[list(retained)])
    cross = system[np.ix_(retained, eliminated)]
    auxiliary = system[np.ix_(eliminated, eliminated)]
    coupling = system[np.ix_(eliminated, retained)]
    reduction = np.linalg.solve(auxiliary, np.column_stack((coupling, drive[list(eliminated)])))
    return np.linalg.solve(leading - cross @ reduction[:, :-1], drive[list(retained)] - cross @ reduction[:, -1])


@dataclass(frozen=True)
class FixedPoint:
    state: np.ndarray
    iterations: int
    residual_inf: float
    error_bound_inf: float


def solve_tanh(
    weights: np.ndarray,
    drive: np.ndarray,
    *,
    tolerance: float = 1e-12,
    max_iterations: int = 1000,
) -> FixedPoint:
    """Find the unique equilibrium of a contractive tanh network."""
    weights, drive = _system(weights, drive)
    contraction = float(np.linalg.norm(weights, ord=np.inf))
    if contraction >= 1:
        raise ValueError("This solver requires the maximum absolute row sum below one")
    if not np.isfinite(tolerance) or tolerance <= 0 or max_iterations < 1:
        raise ValueError("Expected a finite positive tolerance and a positive iteration limit")
    state = np.zeros_like(drive)
    for iteration in range(max_iterations + 1):
        next_state = np.tanh(weights @ state + drive)
        residual = float(np.linalg.norm(next_state - state, ord=np.inf))
        bound = residual / (1 - contraction)
        if bound <= tolerance:
            return FixedPoint(state, iteration, residual, bound)
        state = next_state
    raise RuntimeError("The fixed point failed to reach the requested tolerance")


@dataclass(frozen=True)
class Gradient:
    jacobian: np.ndarray
    adjoint: np.ndarray
    weights: np.ndarray
    drive: np.ndarray


def equilibrium_gradient(weights: np.ndarray, state: np.ndarray, costate: np.ndarray) -> Gradient:
    """Differentiate an objective with state gradient costate through tanh equilibrium."""
    weights, state = _system(weights, state)
    costate = np.asarray(costate, dtype=np.float64)
    if costate.shape != state.shape or not np.isfinite(costate).all():
        raise ValueError("The state and its objective gradient must have the same shape")
    slope = 1 - state**2
    jacobian = slope[:, None] * weights
    adjoint = np.linalg.solve(np.eye(state.size) - jacobian.T, costate)
    drive_gradient = slope * adjoint
    return Gradient(jacobian, adjoint, np.outer(drive_gradient, state), drive_gradient)


def walk_adjoint(jacobian: np.ndarray, costate: np.ndarray, max_edges: int) -> tuple[np.ndarray, float]:
    """Sum the adjoint contributions of walks through a given length and bound the tail."""
    jacobian, costate = _system(jacobian, costate)
    contraction = float(np.linalg.norm(jacobian, ord=np.inf))
    if contraction >= 1 or max_edges < 0:
        raise ValueError("Walk bound needs maximum absolute row sum below one and nonnegative depth")
    term = estimate = costate.copy()
    for _ in range(max_edges):
        term = jacobian.T @ term
        estimate = estimate + term
    bound = contraction ** (max_edges + 1) * np.linalg.norm(costate, ord=1) / (1 - contraction)
    return estimate, float(bound)


def fit_observed_tanh(states: np.ndarray, drives: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Recover the weights of a known topology from complete observed equilibria."""
    states, drives = np.asarray(states, dtype=float), np.asarray(drives, dtype=float)
    edges = np.asarray(edges, dtype=bool)
    if states.ndim != 2 or not states.size or states.shape != drives.shape:
        raise ValueError("States and drives must be equally sized nonempty sample matrices")
    if edges.shape != (states.shape[1], states.shape[1]):
        raise ValueError("The topology must match the state width")
    if not ((np.abs(states) < 1).all() and np.isfinite(drives).all()):
        raise ValueError("Observed states must lie inside tanh's range and drives must be finite")

    targets = np.arctanh(states) - drives
    weights = np.zeros(edges.shape)
    for row, parents in enumerate(edges):
        if parents.any():
            design = states[:, parents]
            estimate, _, rank, _ = np.linalg.lstsq(design, targets[:, row], rcond=None)
            if rank != design.shape[1]:
                raise ValueError(f"Observed equilibrium states do not identify row {row}")
            weights[row, parents] = estimate
    return weights


def graph_demo(seed: int = 11) -> dict:
    """Check equilibrium, both kinds of derivatives, and finite graph walks."""
    rng = np.random.default_rng(seed)
    widths = (2, 1, 2, 1, 2, 1, 1, 2, 1)
    offsets = np.cumsum((0, *widths))
    blocks = [slice(start, stop) for start, stop in zip(offsets, offsets[1:])]
    core = {(i, j) for i in range(6) for j in range(6) if i != j}
    spokes = {(0, 6), (2, 7), (4, 8)}
    edges = core | spokes | {(j, i) for i, j in spokes}
    mask = np.zeros((offsets[-1], offsets[-1]), dtype=bool)
    for target, source in edges:
        mask[blocks[target], blocks[source]] = True
    weights = rng.normal(size=mask.shape) * mask
    weights *= 0.65 / np.linalg.norm(weights, ord=np.inf)
    drive = rng.normal(scale=0.4, size=offsets[-1])
    goal = rng.normal(scale=0.2, size=offsets[-1])
    linear = solve_linear(weights, drive)
    block = tuple(range(offsets[5], offsets[6]))
    reduced = schur_state(weights, drive, block)
    fixed = solve_tanh(weights, drive)
    costate = fixed.state - goal
    gradient = equilibrium_gradient(weights, fixed.state, costate)
    central_step = 1e-5

    def objective(w: np.ndarray, b: np.ndarray) -> float:
        error = solve_tanh(w, b, tolerance=1e-14).state - goal
        return float(error @ error / 2)

    numeric_weights = np.zeros_like(weights)
    for row, column in np.argwhere(mask):
        step = np.zeros_like(weights)
        step[row, column] = central_step
        numeric_weights[row, column] = (
            objective(weights + step, drive) - objective(weights - step, drive)
        ) / (2 * central_step)
    numeric_drive = np.array([
        (objective(weights, drive + step) - objective(weights, drive - step)) / (2 * central_step)
        for step in central_step * np.eye(drive.size)
    ])
    walks = []
    for depth in (0, 1, 2, 4, 8, 16):
        estimate, bound = walk_adjoint(gradient.jacobian, costate, depth)
        walks.append({
            "maximum_edges": depth,
            "adjoint_error_l1": float(np.linalg.norm(estimate - gradient.adjoint, ord=1)),
            "tail_bound_l1": bound,
        })
    training_drives = rng.normal(scale=0.4, size=(48, len(drive)))
    test_drives = rng.normal(scale=0.4, size=(24, len(drive)))
    training_states = np.stack([solve_tanh(weights, b).state for b in training_drives])
    recovered = fit_observed_tanh(training_states, training_drives, mask)
    test_states = np.stack([solve_tanh(weights, b).state for b in test_drives])
    recovered_test = np.stack([solve_tanh(recovered, b).state for b in test_drives])
    return {
        "seed": seed,
        "node_widths": widths,
        "directed_blocks": len(edges),
        "trainable_weights": int(mask.sum()),
        "weight_row_norm": float(np.linalg.norm(weights, ord=np.inf)),
        "linear_residual_inf": float(np.linalg.norm(linear - (weights @ linear + drive), ord=np.inf)),
        "schur_agreement_inf": float(np.linalg.norm(linear[list(block)] - reduced, ord=np.inf)),
        "nonlinear_iterations": fixed.iterations,
        "nonlinear_residual_inf": fixed.residual_inf,
        "nonlinear_error_bound_inf": fixed.error_bound_inf,
        "central_difference_step": central_step,
        "weights_gradient_max_error": float(np.max(np.abs(gradient.weights[mask] - numeric_weights[mask]))),
        "drive_gradient_max_error": float(np.max(np.abs(gradient.drive - numeric_drive))),
        "walks": walks,
        "full_state_weight_recovery": {
            "training_inputs": len(training_drives),
            "held_out_inputs": len(test_drives),
            "max_weight_error": float(np.max(np.abs(recovered - weights))),
            "test_state_rmse": float(np.sqrt(np.mean((recovered_test - test_states) ** 2))),
        },
    }
