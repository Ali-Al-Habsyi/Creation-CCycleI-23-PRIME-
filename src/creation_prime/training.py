"""Equation warm-up and implicit differentiation on masked supervised data."""

from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor, nn

from .dataset import Samples, Splits, generator
from .metrics import audit, measured_loss, snapshot
from .model import Crystal
from .solve import SolverOptions, equilibrium, infer, unroll


@dataclass(frozen=True)
class Training:
    warmup: int = 210
    refinement: int = 38
    batch: int = 96
    rate: float = 0.018
    refinement_rate: float = 0.006
    validation_every: int = 20
    seed: int = 7
    gradient: Literal["implicit", "unroll"] = "implicit"
    solver: SolverOptions = field(default_factory=SolverOptions)
    optimizer: Literal["adam", "sgd"] = "adam"

    def __post_init__(self) -> None:
        if min(self.warmup, self.refinement, self.seed) < 0 or self.warmup + self.refinement < 1:
            raise ValueError("Supply a nonnegative seed and at least one training step")
        if min(self.batch, self.validation_every, self.rate, self.refinement_rate) <= 0:
            raise ValueError("Batch, validation period, and rates must be positive")
        if self.gradient not in {"implicit", "unroll"}:
            raise ValueError("Unknown differentiation mode")
        if self.optimizer not in {"adam", "sgd"}:
            raise ValueError("Choose adam or momentum SGD")


def _indices(population: Tensor, n: int, rng: torch.Generator) -> Tensor:
    selection = torch.randint(len(population), (min(n, len(population)),), generator=rng)
    return population[selection.to(population.device)]


@torch.no_grad()
def predict(model: Crystal, samples: Samples, options: SolverOptions = SolverOptions()) -> Tensor:
    model.eval()
    return torch.cat([infer(model, part, options).state for part in samples.drives.split(256)])


def train(model: Crystal, splits: Splits, config: Training) -> dict:
    """Use entirely labeled rows for warm-up and all measured labels for refinement."""
    splits.check(model.graph)
    full = torch.nonzero(splits.train.mask.all(dim=-1), as_tuple=False).flatten()
    all_rows = torch.arange(len(splits.train.drives), device=splits.train.drives.device)
    if not len(full) and not config.refinement:
        raise ValueError("Partially labeled data requires equilibrium refinement")
    before_raw, before_effective = snapshot(model)
    rng = generator(config.seed, 19)
    if config.optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=config.rate, momentum=0.9)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=config.rate)
    history = []
    best = float(measured_loss(predict(model, splits.validation, config.solver), splits.validation))
    best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    best_step = 0
    history.append({"step": 0, "phase": "initial", "validation_mse": best, "train_mse": None})
    total = 0
    for phase, count, population in (
        ("equation", config.warmup if len(full) else 0, full),
        ("inference", config.refinement, all_rows),
    ):
        if phase == "inference":
            for group in optimizer.param_groups:
                group["lr"] = config.refinement_rate
        for step in range(count):
            model.train()
            take = _indices(population, config.batch, rng)
            batch = splits.train.select(take)
            optimizer.zero_grad(set_to_none=True)
            if phase == "equation":
                estimate = model(batch.targets, batch.drives)
            elif config.gradient == "implicit":
                estimate = equilibrium(model, batch.drives, config.solver)
            else:
                estimate = unroll(model, batch.drives, 20)
            loss = measured_loss(estimate, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Training loss is nonfinite")
            loss.backward()
            peak = nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total += 1
            if total % config.validation_every == 0 or step + 1 == count:
                value = float(measured_loss(predict(model, splits.validation, config.solver), splits.validation))
                history.append({
                    "step": total, "phase": phase, "validation_mse": value,
                    "train_mse": float(loss.detach()), "gradient_norm": float(peak),
                })
                if value < best:
                    best, best_step = value, total
                    best_state = {name: weight.detach().clone() for name, weight in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    final_raw, final_effective = snapshot(model)
    return {
        "best_step": best_step,
        "validation_mse": best,
        "history": history,
        "parameters": audit(before_raw, final_raw),
        "effective_weights": audit(before_effective, final_effective),
    }
