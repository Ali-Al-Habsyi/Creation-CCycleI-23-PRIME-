"""Split-conformal simultaneous intervals and held-out distribution checks."""

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
import torch
from torch import Tensor

from .benchmark import mean_training
from .checkpoint import json_file, load
from .dataset import Samples, sample, synthetic, teacher
from .metrics import score
from .model import Crystal
from .training import predict


@dataclass(frozen=True)
class Rectangle:
    """One simultaneous calibration factor applied to coordinate-specific scales."""

    scale: Tensor
    factor: float
    alpha: float
    calibration_rows: int

    def bounds(self, fitted: Tensor) -> tuple[Tensor, Tensor]:
        if fitted.ndim != 2 or fitted.shape[1] != len(self.scale):
            raise ValueError("Interval columns must match calibration coordinates")
        halfspan = self.scale * self.factor
        return fitted - halfspan, fitted + halfspan


def coordinate_scale(training: Samples) -> Tensor:
    mean = mean_training(training)
    centered = torch.where(training.mask, training.targets - mean, 0.0)
    variance = centered.square().sum(dim=0) / training.mask.sum(dim=0).clamp_min(1)
    # Give constant coordinates a numerical denominator without touching their data or weights.
    return variance.sqrt().clamp_min(1e-5)


def split_rectangle(
    fitted: Tensor, calibration: Samples, scale: Tensor, alpha: float = 0.10,
) -> Rectangle:
    """Calibrate the maximum scaled residual over all declared state coordinates."""
    if not 0 < alpha < 1 or scale.ndim != 1 or len(scale) != fitted.shape[-1]:
        raise ValueError("Invalid calibration risk or coordinate scales")
    if fitted.shape != calibration.targets.shape or not calibration.mask.all():
        raise ValueError("Simultaneous calibration needs complete aligned calibration labels")
    if not torch.isfinite(scale).all() or (scale <= 0).any() or not torch.isfinite(fitted).all():
        raise ValueError("Calibrate using finite predictions and strictly positive scales")
    residual = ((fitted - calibration.targets).abs() / scale).amax(dim=-1)
    rank = math.ceil((len(residual) + 1) * (1 - alpha))
    cutoff = math.inf if rank > len(residual) else float(residual.kthvalue(rank).values)
    return Rectangle(scale, cutoff, alpha, len(residual))


def wilson(hits: int, observations: int) -> list[float]:
    if observations <= 0 or not 0 <= hits <= observations:
        raise ValueError("Invalid binomial counts")
    z = 1.959963984540054
    p = hits / observations
    normalizer = 1 + z**2 / observations
    midpoint = (p + z**2 / (2 * observations)) / normalizer
    radius = z * math.sqrt(p * (1 - p) / observations + z**2 / (4 * observations**2)) / normalizer
    return [max(0.0, midpoint - radius), min(1.0, midpoint + radius)]


@torch.no_grad()
def assess(region: Rectangle, fitted: Tensor, test: Samples, model: Crystal) -> dict:
    if not test.mask.all():
        raise ValueError("The joint coverage score needs complete held-out targets")
    lb, ub = region.bounds(fitted)
    inside = (test.targets >= lb) & (test.targets <= ub)
    replicas = len(inside)
    covered = int(inside.all(dim=-1).sum())
    return {
        "simultaneous_coverage": covered / replicas,
        "coverage_95_wilson": wilson(covered, replicas),
        "test_scenarios": replicas,
        "nominal_coverage": 1 - region.alpha,
        "mean_full_width": float((2 * region.factor * region.scale).mean()) if math.isfinite(region.factor) else None,
        "unbounded": not math.isfinite(region.factor),
        "per_domain_marginal_coverage": {
            node.id: float(inside[:, model.graph.state_slices[node.id]].all(dim=-1).float().mean())
            for node in model.graph.nodes
        },
    }


def checkpoint_audit(path: Path, *, student_seed: int, alpha: float = 0.10) -> dict:
    """Audit a benchmark checkpoint using its independently generated original partitions."""
    model = load(path)
    case = model.graph.name
    start = student_seed + 8_000
    simulator = student_seed + 3_000
    data = synthetic(model.graph, simulator, start, sizes=(880, 160, 320))
    source = teacher(model.graph, simulator)
    calibration = sample(source, 240, start + 34_000, 7)
    region = split_rectangle(predict(model, calibration), calibration, coordinate_scale(data.train), alpha)
    outside = sample(source, 320, start + 31_000, 6, drive_scale=1.6)
    report = {}
    for label, values in (("matched", data.test), ("expanded_drive_scale", outside)):
        fitted = predict(model, values)
        report[label] = {
            "point_error": score(fitted, values, mean_training(data.train)),
            **assess(region, fitted, values, model),
        }
    return {
        "case": case, "seed": student_seed, "training_scale": 0.9, "shifted_scale": 1.6,
        "calibration_rows": region.calibration_rows, "alpha": alpha,
        "joint_cutoff": region.factor if math.isfinite(region.factor) else None,
        "results": report,
    }


def uncertainty_experiment(checkpoints: Path, out: Path) -> dict:
    reports = {}
    for path in sorted(checkpoints.glob("*.pt")):
        label, sep, seed = path.stem.rpartition("-")
        if not sep or not seed.isdigit():
            continue
        reports[path.stem] = checkpoint_audit(path, student_seed=int(seed))
    if not reports:
        raise ValueError("Supply a benchmark checkpoint directory")
    json_file(out / "summary.json", reports)
    return reports
