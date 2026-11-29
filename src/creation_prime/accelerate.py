"""Safeguarded acceleration with residual certificates and per-batch diagnostics."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from .model import Crystal
from .solve import Clamped, SolverOptions


@dataclass(frozen=True)
class Acceleration:
    memory: int = 4
    ridge: float = 1e-6
    accept_ratio: float = 0.95

    def __post_init__(self) -> None:
        if type(self.memory) is not int or self.memory < 2:
            raise ValueError("Anderson acceleration needs at least two history vectors")
        if not math.isfinite(self.ridge) or self.ridge <= 0 or not 0 < self.accept_ratio <= 1:
            raise ValueError("Choose positive ridge and an acceptance ratio in (0, 1]")


@dataclass(frozen=True)
class Accelerated:
    state: Tensor
    evaluations: int
    steps: int
    accepted: int
    trace: tuple[dict, ...]


def _combine(
    states: list[Tensor], candidates: list[Tensor], ridge: float,
) -> tuple[Tensor, Tensor]:
    history = torch.stack(candidates, dim=1)
    error = history - torch.stack(states, dim=1)
    gram = error @ error.transpose(-1, -2)
    diagonal = torch.eye(len(states), dtype=gram.dtype, device=gram.device)
    # Regularize relative to recent residual size so multiscale batches use comparable damping.
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=1).clamp_min(torch.finfo(gram.dtype).eps)
    system = gram + ridge * scale[:, None, None] * diagonal
    ones = torch.ones((*gram.shape[:2], 1), dtype=gram.dtype, device=gram.device)
    weights, info = torch.linalg.solve_ex(system, ones)
    normalizer = weights.sum(dim=1, keepdim=True)
    valid = (
        (info == 0) & torch.isfinite(weights).all(dim=(1, 2))
        & (normalizer[:, 0, 0].abs() > torch.finfo(gram.dtype).eps)
    )
    weights = torch.where(valid[:, None, None], weights / normalizer, 0.0)
    mixed = (weights * history).sum(dim=1)
    return mixed, valid


@torch.no_grad()
def anderson(
    model: Crystal, drives: Tensor, options: SolverOptions = SolverOptions(),
    tuning: Acceleration = Acceleration(), *, clamped: Clamped | None = None,
) -> Accelerated:
    """Use Picard if a mixed proposal fails to improve each sample's residual."""
    prepared = model.prepare(drives)
    if not len(drives) or not torch.isfinite(drives).all():
        raise ValueError("Inference needs a nonempty batch of finite drives")
    state = drives.new_zeros(len(drives), model.graph.state_width)
    if clamped is not None:
        clamped.check(state)
        state = clamped.apply(state)

    def mapping(value: Tensor) -> Tensor:
        target = model.apply_map(value, drives, prepared)
        return clamped.apply(target) if clamped is not None else target

    accepted, evaluations = 0, 1
    stopping = options.tolerance * (1 - model.graph.contraction)
    image = mapping(state)
    states, targets, trace = [], [], []
    for step in range(options.iterations + 1):
        error = (image - state).abs().amax(dim=-1)
        if not torch.isfinite(error).all():
            raise FloatingPointError("Fixed-point acceleration encountered nonfinite residuals")
        trace.append({
            "step": step, "map_evaluations": evaluations,
            "max_residual": float(error.max()), "mean_residual": float(error.mean()),
            "max_certified_error": float(error.max()) / (1 - model.graph.contraction),
        })
        if bool((error <= stopping).all()):
            return Accelerated(state, evaluations, step, accepted, tuple(trace))

        picard = torch.lerp(state, image, options.damping)
        mapped_picard = mapping(picard)
        evaluations += 1
        states.append(state)
        targets.append(image)
        if len(states) > tuning.memory:
            states.pop(0)
            targets.pop(0)
        if len(states) < 2:
            state, image = picard, mapped_picard
            continue
        mix, valid = _combine(states, targets, tuning.ridge)
        if clamped is not None:
            mix = clamped.apply(mix)
        mapped_mix = mapping(mix)
        evaluations += 1
        residual_mix = (mapped_mix - mix).abs().amax(dim=-1)
        residual_picard = (mapped_picard - picard).abs().amax(dim=-1)
        use = valid & torch.isfinite(residual_mix) & (residual_mix <= tuning.accept_ratio * residual_picard)
        accepted += int(use.sum())
        state = torch.where(use[:, None], mix, picard)
        image = torch.where(use[:, None], mapped_mix, mapped_picard)
    raise RuntimeError(f"Anderson solver did not reach tolerance after {options.iterations} steps")
