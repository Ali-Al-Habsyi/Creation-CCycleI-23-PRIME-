"""Local spectra, finite-difference gradients, and graph-walk adjoints."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .model import Crystal
from .solve import SolverOptions, equilibrium, infer, unroll


@dataclass(frozen=True)
class EigenEstimate:
    value: complex
    residual: float
    steps: int
    converged: bool


def rayleigh_iteration(
    matrix: np.ndarray, vector: np.ndarray, shift: complex | None = None,
    *, tolerance: float = 1e-10, iterations: int = 40,
) -> EigenEstimate:
    """Estimate one eigenpair; an individual iterate cannot certify contraction."""
    matrix = np.asarray(matrix, dtype=np.complex128)
    vector = np.asarray(vector, dtype=np.complex128)
    if vector.ndim != 1 or not vector.size or matrix.shape != (len(vector), len(vector)):
        raise ValueError("Supply one vector for a square matrix")
    if not np.isfinite(matrix).all() or not np.isfinite(vector).all():
        raise ValueError("Rayleigh iteration needs finite values")
    size = np.linalg.norm(vector)
    if not size or tolerance <= 0 or iterations < 1:
        raise ValueError("Expected a nonzero vector and positive stopping settings")
    v = vector / size
    identity = np.eye(len(v))
    mu = complex(np.vdot(v, matrix @ v)) if shift is None else shift
    for step in range(iterations + 1):
        residual = float(np.linalg.norm(matrix @ v - mu * v))
        if residual <= tolerance or step == iterations:
            return EigenEstimate(complex(mu), residual, step, residual <= tolerance)
        try:
            candidate = np.linalg.solve(matrix - mu * identity, v)
        except np.linalg.LinAlgError:
            offset = tolerance * (1 + abs(mu)) * (1 + 1j)
            candidate = np.linalg.solve(matrix - (mu + offset) * identity, v)
        scale = np.linalg.norm(candidate)
        if not np.isfinite(scale) or scale == 0:
            return EigenEstimate(complex(mu), residual, step, False)
        v = candidate / scale
        mu = np.vdot(v, matrix @ v)
    raise AssertionError("Unreachable Rayleigh stop")


def state_jacobian(model: Crystal, drives: Tensor, state: Tensor) -> np.ndarray:
    """Differentiate the simultaneous state map at one sample."""
    if len(drives) != 1 or state.shape != (1, model.graph.state_width):
        raise ValueError("The local diagnostic takes one complete state and drive")
    result = torch.autograd.functional.jacobian(
        lambda flat: model(flat[None], drives)[0], state[0], vectorize=True,
    )
    return result.detach().double().cpu().numpy()


def direct_adjoint(jacobian: np.ndarray, loss_gradient: np.ndarray) -> np.ndarray:
    return np.linalg.solve(np.eye(len(jacobian)) - jacobian.T, loss_gradient)


def truncated_adjoint(jacobian: np.ndarray, loss_gradient: np.ndarray, depth: int) -> tuple[np.ndarray, float]:
    q = float(np.linalg.norm(jacobian, ord=np.inf))
    if q >= 1 or type(depth) is not int or depth < 0:
        raise ValueError("The series bound requires a contraction and a positive or zero depth")
    term = loss_gradient.copy()
    output = term.copy()
    for _ in range(depth):
        term = jacobian.T @ term
        output += term
    bound = q**(depth + 1) * np.linalg.norm(loss_gradient, ord=1) / (1 - q)
    return output, float(bound)


def sampled_adjoint(
    jacobian: np.ndarray, loss_gradient: np.ndarray, *, samples: int, seed: int, survival: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Unbiased geometric-length walk estimator, with empirical standard errors."""
    if samples < 2 or not 0 < survival < 1 or np.linalg.norm(jacobian, ord=np.inf) >= 1:
        raise ValueError("Walk sampling requires a contraction, at least two samples, and survival in (0, 1)")
    rng = np.random.default_rng(seed)
    system = jacobian.T
    rowscale = np.abs(system).sum(axis=1)
    rowprob = np.divide(
        np.abs(system), rowscale[:, None], out=np.zeros_like(system), where=rowscale[:, None] > 0,
    )
    n = len(system)
    means, standard_errors = np.empty(n), np.empty(n)
    for origin in range(n):
        depths = rng.geometric(1 - survival, size=samples) - 1
        nodes = np.full(samples, origin, dtype=int)
        weights = np.ones(samples)
        for step in range(int(depths.max())):
            selected = np.flatnonzero((depths > step) & (weights != 0))
            for node in np.unique(nodes[selected]):
                current = selected[nodes[selected] == node]
                if rowscale[node] == 0:
                    weights[current] = 0
                    continue
                choices = rng.choice(n, size=len(current), p=rowprob[node])
                weights[current] *= rowscale[node] * np.sign(system[node, choices])
                nodes[current] = choices
        estimates = weights * loss_gradient[nodes] / ((1 - survival) * survival**depths)
        means[origin] = estimates.mean()
        standard_errors[origin] = estimates.std(ddof=1) / np.sqrt(samples)
    return means, standard_errors


def _gradient(model: Crystal, drives: Tensor, target: Tensor, options: SolverOptions, *, implicit: bool) -> list[Tensor]:
    out = equilibrium(model, drives, options) if implicit else unroll(model, drives, 80)
    return list(torch.autograd.grad((out * target).sum(), tuple(model.parameters())))


def gradient_check(model: Crystal, drives: Tensor, *, seed: int = 87, picks: int = 16) -> dict:
    """Check trained-model gradients against two independent derivatives."""
    if next(model.parameters()).dtype != torch.float64:
        raise ValueError("Use a double-precision model for finite differences")
    rng = np.random.default_rng(seed)
    options = SolverOptions(tolerance=5e-12, adjoint_tolerance=5e-12)
    loss_gradient = drives.new_tensor(rng.normal(size=(len(drives), model.graph.state_width)))
    with torch.enable_grad():
        adjoint = _gradient(model, drives, loss_gradient, options, implicit=True)
        rolled = _gradient(model, drives, loss_gradient, options, implicit=False)
    worst = max(float((a - b).abs().max()) for a, b in zip(adjoint, rolled))
    params = list(model.named_parameters())
    trials = []
    h = 1e-5
    for index in rng.choice(len(params), size=min(picks, len(params)), replace=False):
        name, tensor = params[index]
        flat = tensor.reshape(-1)
        coordinate = int(rng.integers(len(flat)))
        old = flat[coordinate].item()
        with torch.no_grad():
            try:
                flat[coordinate] = old + h
                plus = (infer(model, drives, options).state * loss_gradient).sum().item()
                flat[coordinate] = old - h
                minus = (infer(model, drives, options).state * loss_gradient).sum().item()
            finally:
                flat[coordinate] = old
        computed = adjoint[index].reshape(-1)[coordinate].item()
        numeric = (plus - minus) / (2 * h)
        trials.append({
            "parameter": name, "coordinate": coordinate, "implicit": computed,
            "finite_difference": numeric, "error": abs(computed - numeric),
        })
    return {
        "max_implicit_vs_unrolled_error": worst,
        "max_central_difference_error": max(record["error"] for record in trials),
        "coordinates": trials,
    }


def diagnose(model: Crystal, *, seed: int = 87) -> dict:
    model = model.double().eval()
    rng = np.random.default_rng(seed)
    drive = torch.from_numpy(rng.normal(size=(1, model.graph.drive_width)))
    state = infer(model, drive, SolverOptions(tolerance=5e-12))
    jacobian = state_jacobian(model, drive, state.state)
    eigenvalues = np.linalg.eigvals(jacobian)
    mu = rayleigh_iteration(jacobian, rng.normal(size=len(jacobian)))
    gradient = rng.normal(size=len(jacobian))
    exact = direct_adjoint(jacobian, gradient)
    walk_report = []
    for depth in (0, 1, 2, 4, 8, 16, 32):
        partial, bound = truncated_adjoint(jacobian, gradient, depth)
        walk_report.append({
            "depth": depth, "error_l1": float(np.linalg.norm(partial - exact, ord=1)), "bound_l1": bound,
        })
    monte_carlo, error = sampled_adjoint(jacobian, gradient, samples=5000, seed=seed)
    return {
        "graph": model.graph.name,
        "certified_global_bound": model.graph.contraction,
        "local_jacobian_row_norm": float(np.linalg.norm(jacobian, ord=np.inf)),
        "local_spectral_radius": float(np.abs(eigenvalues).max()),
        "eigenvalues_real_imag": [[float(z.real), float(z.imag)] for z in eigenvalues],
        "rayleigh": {
            "real": mu.value.real, "imag": mu.value.imag, "residual": mu.residual,
            "converged": mu.converged, "steps": mu.steps,
        },
        "iteration_count": state.iterations,
        "fixed_point_residual": float(state.residual.max()),
        "walk_expansion": walk_report,
        "sampled_walk": {
            "draws_per_coordinate": 5000, "rmse": float(np.sqrt(np.mean((monte_carlo - exact)**2))),
            "direct": exact.tolist(), "estimate": monte_carlo.tolist(), "standard_error": error.tolist(),
        },
        "gradient_check": gradient_check(model, drive, seed=seed),
    }
