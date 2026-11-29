"""Certified fixed-point inference and implicit or unrolled differentiation."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from .model import Crystal


@dataclass(frozen=True)
class SolverOptions:
    tolerance: float = 1e-5
    iterations: int = 180
    adjoint_iterations: int = 90
    adjoint_tolerance: float = 1e-6
    damping: float = 1.0

    def __post_init__(self) -> None:
        scalars = (self.tolerance, self.adjoint_tolerance, self.damping)
        if any(not math.isfinite(x) or x <= 0 for x in scalars) or self.damping > 1:
            raise ValueError("Tolerances must be positive and damping in (0, 1]")
        if any(type(n) is not int or n < 1 for n in (self.iterations, self.adjoint_iterations)):
            raise ValueError("Iteration limits must be positive integers")


@dataclass(frozen=True)
class SolveResult:
    state: Tensor
    iterations: int
    residual: Tensor
    certified_error: Tensor


@dataclass(frozen=True)
class Clamped:
    values: Tensor
    mask: Tensor

    def check(self, reference: Tensor) -> None:
        if self.values.shape != reference.shape or self.mask.shape != reference.shape:
            raise ValueError("Clamp mask and values must match the state batch")
        if self.mask.dtype != torch.bool or self.values.dtype != reference.dtype:
            raise ValueError("Use a boolean clamp mask and values with the same dtype as the state")
        if self.mask.device != reference.device or self.values.device != reference.device:
            raise ValueError("Clamps and state must be on the same device")
        if not torch.isfinite(self.values[self.mask]).all():
            raise ValueError("Observed clamp values must be finite")

    def apply(self, value: Tensor) -> Tensor:
        return torch.where(self.mask, self.values, value)


@torch.no_grad()
def infer(
    model: Crystal, drives: Tensor, options: SolverOptions = SolverOptions(),
    *, initial: Tensor | None = None, clamped: Clamped | None = None,
) -> SolveResult:
    """Solve a batch and certify the infinity-norm error from the actual residual."""
    prepared = model.prepare(drives)
    shape = (drives.shape[0], model.graph.state_width)
    if not len(drives) or not torch.isfinite(drives).all():
        raise ValueError("Inference needs a nonempty batch of finite drives")
    state = drives.new_zeros(shape) if initial is None else initial.detach()
    if state.shape != shape or state.dtype != drives.dtype or state.device != drives.device:
        raise ValueError("Initial states must match the batch and drive dtype and device")
    if clamped is not None:
        clamped.check(state)
        state = clamped.apply(state)
    q = model.graph.contraction
    for iteration in range(options.iterations + 1):
        candidate = model.apply_map(state, drives, prepared)
        if clamped is not None:
            candidate = clamped.apply(candidate)
        residual = (candidate - state).abs().amax(dim=-1)
        error = residual / (1 - q)
        if torch.all(error <= options.tolerance):
            return SolveResult(state, iteration, residual, error)
        if not torch.isfinite(error).all():
            raise FloatingPointError("Nonfinite fixed-point residual")
        state = torch.lerp(state, candidate, options.damping)
    raise RuntimeError(f"Fixed point failed to reach tolerance. Maximum error bound {float(error.max()):.3g}")


def equilibrium(
    model: Crystal, drives: Tensor, options: SolverOptions = SolverOptions(),
    *, clamped: Clamped | None = None,
) -> Tensor:
    """Attach the coupled implicit adjoint to a certified equilibrium."""
    fixed = infer(model, drives, options, clamped=clamped).state
    if not torch.is_grad_enabled():
        return fixed
    probe = fixed.detach().requires_grad_()
    output = model(probe, drives)
    if clamped is not None:
        output = clamped.apply(output)

    # The hook is on a downstream tensor. Its local VJPs stop at the pre-hook value.
    result = fixed + (output - output.detach())

    def adjoint(gradient: Tensor) -> Tensor:
        current = gradient
        for _ in range(options.adjoint_iterations):
            product, = torch.autograd.grad(output, probe, current, retain_graph=True)
            updated = gradient + product
            # The adjoint contracts in the dual 1-norm independently for each sample.
            residual = (updated - current).abs().sum(dim=-1)
            if torch.all(residual <= options.adjoint_tolerance * (1 - model.graph.contraction)):
                return current
            current = updated
        raise RuntimeError("Implicit adjoint failed to converge at the configured tolerance")

    result.register_hook(adjoint)
    return result


def unroll(
    model: Crystal, drives: Tensor, steps: int, *, clamped: Clamped | None = None,
) -> Tensor:
    """Finite unrolled backpropagation for a separate solver control."""
    if type(steps) is not int or steps < 1:
        raise ValueError("Unrolling requires at least one step")
    prepared = model.prepare(drives)
    state = drives.new_zeros(len(drives), model.graph.state_width)
    if clamped is not None:
        clamped.check(state)
        state = clamped.apply(state)
    for _ in range(steps):
        state = model.apply_map(state, drives, prepared)
        if clamped is not None:
            state = clamped.apply(state)
    return state
