"""Condition a fitted equilibrium on sparse and noisy simultaneous state measurements."""

from dataclasses import dataclass
from pathlib import Path
import math

import torch
from torch import Tensor

from .checkpoint import json_file, load
from .dataset import Samples, generator, sample, teacher
from .metrics import paired_gain
from .schema import Graph
from .solve import Clamped, infer


@dataclass(frozen=True)
class Posterior:
    mean: Tensor
    variance: Tensor


@dataclass(frozen=True)
class ResidualLaw:
    """A regularized Gaussian approximation fitted on an independent calibration split."""

    bias: Tensor
    covariance: Tensor
    joint_counts: Tensor

    @property
    def width(self) -> int:
        return self.bias.numel()


def paired_covariance(residual: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Use the pair-specific mean when the measured calibration coordinates vary by row."""
    if residual.ndim != 2 or mask.shape != residual.shape or mask.dtype != torch.bool:
        raise ValueError("Calibration residuals and their boolean mask must be aligned matrices")
    if not residual.is_floating_point() or not torch.isfinite(residual[mask]).all():
        raise ValueError("Observed residuals must be finite floating-point samples")
    known = mask.to(residual.dtype)
    measured = torch.where(mask, residual, 0.0)
    counts = known.T @ known
    if torch.any(counts.diagonal() < 2):
        raise ValueError("Calibrate each coordinate using at least two observations")
    cross_sum = measured.T @ known
    first_moment = cross_sum.diagonal() / counts.diagonal()
    centered_products = measured.T @ measured - cross_sum * cross_sum.T / counts.clamp_min(1)
    covariance = torch.where(counts > 1, centered_products / (counts - 1).clamp_min(1), 0.0)
    return first_moment, covariance, counts.to(torch.int64)


def residual_law(
    predictions: Tensor, observed: Samples, *, shrinkage: float = 0.15, variance_floor: float = 1e-8,
) -> ResidualLaw:
    if predictions.shape != observed.targets.shape or not torch.isfinite(predictions).all():
        raise ValueError("Supply finite predictions for every calibration coordinate")
    if not 0 <= shrinkage <= 1 or not math.isfinite(variance_floor) or variance_floor <= 0:
        raise ValueError("Shrinkage must be in [0, 1] and the positive variance floor must be finite")
    bias, covariance, counts = paired_covariance((observed.targets - predictions).double(), observed.mask)
    diagonal = torch.diag(covariance.diagonal())
    regularized = torch.lerp(covariance, diagonal, shrinkage)
    # Pairwise deletion on incomplete data can produce an indefinite sample covariance.
    eigenvalues, eigenvectors = torch.linalg.eigh((regularized + regularized.T) / 2)
    covariance = (eigenvectors * eigenvalues.clamp_min(variance_floor)) @ eigenvectors.T
    return ResidualLaw(bias, covariance, counts)


def observation_variance(raw: float | Tensor, reference: Tensor) -> Tensor:
    variance = torch.as_tensor(raw, dtype=reference.dtype, device=reference.device)
    if variance.ndim == 0:
        variance = variance.expand(reference.shape[-1])
    if variance.shape != (reference.shape[-1],) or not torch.isfinite(variance).all() or (variance < 0).any():
        raise ValueError("Provide finite nonnegative per-coordinate measurement variances or one scalar")
    return variance


def condition(prior: Tensor, law: ResidualLaw, measurements: Clamped, noise: float | Tensor) -> Posterior:
    """Apply the conditional mean and marginal covariance per distinct measurement pattern."""
    if prior.ndim != 2 or not len(prior) or prior.shape[-1] != law.width or not torch.isfinite(prior).all():
        raise ValueError("The prior must be a nonempty finite matrix matching the residual law")
    measurements.check(prior)
    expectations = prior.to(torch.float64) + law.bias.to(prior.device)
    covariance = law.covariance.to(prior.device)
    mean = expectations.clone()
    marginal = covariance.diagonal().expand_as(expectations).clone()
    variance = observation_variance(noise, expectations)
    masks, memberships = torch.unique(measurements.mask, dim=0, return_inverse=True)
    for group, pattern in enumerate(masks):
        coordinates = torch.where(pattern)[0]
        if not len(coordinates):
            continue
        rows = torch.where(memberships == group)[0]
        cross = covariance[:, coordinates]
        observation_covariance = cross[coordinates] + torch.diag(variance[coordinates])
        chol = torch.linalg.cholesky(observation_covariance)
        gain_transpose = torch.cholesky_solve(cross.T, chol)
        displacement = measurements.values[rows][:, coordinates].double() - expectations[rows][:, coordinates]
        mean[rows] += displacement @ gain_transpose
        marginal[rows] = (covariance.diagonal() - (cross * gain_transpose.T).sum(dim=1)).clamp_min(0)
        exact = coordinates[variance[coordinates] == 0]
        mean[rows[:, None], exact] = measurements.values[rows[:, None], exact].double()
        marginal[rows[:, None], exact] = 0
    return Posterior(mean.to(prior.dtype), marginal.to(prior.dtype))


def whole_node_mask(graph: Graph, count: int, fraction: float, rng: torch.Generator) -> Tensor:
    """Measure every state coordinate of the same sampled nodes in each scenario."""
    if len(graph.nodes) < 2 or not 0 < fraction < 1 or count < 1:
        raise ValueError("Whole-node masking needs two or more nodes, positive rows, and a fraction in (0, 1)")
    order = torch.rand(count, len(graph.nodes), generator=rng).argsort(dim=1)
    sampled = min(len(graph.nodes) - 1, max(1, round(len(graph.nodes) * fraction)))
    selected = torch.zeros_like(order, dtype=torch.bool)
    selected.scatter_(1, order[:, :sampled], True)
    widths = torch.tensor([node.width for node in graph.nodes])
    return selected.repeat_interleave(widths, dim=1)


def hidden_mse(predictions: Tensor, target: Samples, visible: Tensor, *, per_scenario: bool = False) -> Tensor:
    if predictions.shape != target.targets.shape or visible.shape != target.mask.shape or visible.dtype != torch.bool:
        raise ValueError("Scoring needs one prediction and visibility flag per target coordinate")
    scored = target.mask & ~visible
    if not scored.any(dim=1).all():
        raise ValueError("Each scenario must have at least one eligible unobserved target")
    squared = torch.where(scored, (predictions - target.targets).square(), 0.0)
    if per_scenario:
        return squared.sum(dim=-1) / scored.sum(dim=-1)
    return squared.sum() / scored.sum()


def complete(
    checkpoint: Path, calibration: Samples, inputs: Tensor, observations: Clamped,
    *, noise: float | Tensor = 0.0, shrinkage: float = 0.15,
) -> Posterior:
    """Use out-of-sample residuals to refine a checkpoint with newer measured states."""
    model = load(checkpoint)
    dtype = next(model.parameters()).dtype
    template = infer(model, calibration.drives.to(dtype)).state
    law = residual_law(template, calibration, shrinkage=shrinkage)
    point = infer(model, inputs.to(dtype)).state
    return condition(point, law, observations, noise)


@dataclass(frozen=True)
class ObservationCase:
    name: str
    fraction: float
    sigma: float
    scale: float


CASES = (
    ObservationCase("sparse_precise", 0.25, 0.0, 0.9),
    ObservationCase("mixed_noise", 0.50, 0.02, 0.9),
    ObservationCase("expanded_drive", 0.50, 0.02, 1.5),
)


def assay(checkpoint: Path, student_seed: int) -> dict:
    model = load(checkpoint)
    graph = model.graph
    reference = teacher(graph, student_seed + 3000)
    calibration = sample(reference, 300, student_seed + 8000, 29, missing=0.10)
    calibration_output = infer(model, calibration.drives).state
    law = residual_law(calibration_output, calibration)
    result = {}
    for index, case in enumerate(CASES):
        data = sample(reference, 320, student_seed + 8000, 31 + index, drive_scale=case.scale)
        rng = generator(student_seed, 2740 + index)
        visible = whole_node_mask(graph, len(data.drives), case.fraction, rng)
        raw = data.targets + case.sigma * torch.randn(data.targets.shape, generator=rng)
        observations = Clamped(torch.where(visible, raw, torch.nan), visible)
        prior = infer(model, data.drives).state
        rigid = infer(model, data.drives, clamped=observations).state
        posterior = condition(prior, law, observations, case.sigma ** 2)
        predictions = {
            "unconditioned": prior,
            "clamped": rigid,
            "bias_corrected": prior + law.bias.to(prior.dtype),
            "conditional": posterior.mean,
        }
        scored = {
            name: hidden_mse(prediction, data, visible, per_scenario=True).double().numpy()
            for name, prediction in predictions.items()
        }
        selected = ~visible
        bands = 1.96 * posterior.variance.sqrt()
        hits = (posterior.mean - data.targets).abs() <= bands
        result[case.name] = {
            "rows": len(prior), "visible_fraction": float(visible.float().mean()),
            "noise_sigma": case.sigma, "test_drive_scale": case.scale,
            "mse": {method: float(value.mean()) for method, value in scored.items()},
            "conditional_gain_vs_unconditioned": paired_gain(scored["conditional"], scored["unconditioned"]),
            "conditional_gain_vs_clamped": paired_gain(scored["conditional"], scored["clamped"]),
            "nominal_gaussian_95_marginal_coverage": float(hits[selected].float().mean()),
            "mean_interval_radius": float(bands[selected].mean()),
        }
    return {
        "data_nodes": len(graph.nodes), "state_coordinates": graph.state_width,
        "calibration_rows": len(calibration.drives),
        "min_joint_calibration_rows": int(law.joint_counts.min()), "results": result,
    }


def observation_experiment(checkpoints: Path, out: Path) -> dict:
    matches = ("complete5-7", "sensor6-7", "mixed8-23", "ring32-7")
    report = {
        match: assay(checkpoints / f"{match}.pt", int(match.split("-")[-1]))
        for match in matches
    }
    json_file(out / "summary.json", report)
    return report
