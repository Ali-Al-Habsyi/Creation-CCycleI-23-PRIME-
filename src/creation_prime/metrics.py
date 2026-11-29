"""Held-out accuracy, bootstrap comparisons, and parameter displacement."""

import math

import numpy as np
import torch
from torch import Tensor, nn

from .dataset import Samples
from .layers import BoundedLinear


def measured_loss(prediction: Tensor, samples: Samples) -> Tensor:
    if prediction.shape != samples.targets.shape:
        raise ValueError("Prediction and target shapes do not agree")
    # Replace missing values before subtraction. This also keeps masked NaNs out of autograd.
    target = torch.where(samples.mask, samples.targets, prediction.detach())
    error = torch.where(samples.mask, prediction - target, 0.0)
    return error.square().sum() / samples.mask.sum()


@torch.no_grad()
def score(prediction: Tensor, samples: Samples, train_mean: Tensor) -> dict:
    errors = (prediction[samples.mask] - samples.targets[samples.mask]).detach().double()
    if not torch.isfinite(errors).all():
        raise FloatingPointError("A held-out prediction error is nonfinite")
    baseline = (train_mean.expand_as(prediction)[samples.mask] - samples.targets[samples.mask]).double()
    mse = float(errors.square().mean())
    mse_baseline = float(baseline.square().mean())
    return {
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": float(errors.abs().mean()),
        "normalized_rmse": math.sqrt(mse / mse_baseline) if mse_baseline else None,
        "r2_vs_train_mean": 1 - mse / mse_baseline if mse_baseline else None,
        "measured_coordinates": len(errors),
        "samples": len(samples.drives),
    }


@torch.no_grad()
def scenario_errors(prediction: Tensor, samples: Samples) -> np.ndarray:
    delta = torch.where(samples.mask, prediction - samples.targets, 0.0).double()
    return (delta.square().sum(dim=-1) / samples.mask.sum(dim=-1)).cpu().numpy()


def paired_gain(candidate: np.ndarray, baseline: np.ndarray, *, seed: int = 772, draws: int = 4000) -> dict:
    if candidate.shape != baseline.shape or candidate.ndim != 1 or not len(candidate):
        raise ValueError("Paired comparison requires aligned nonempty scenario errors")
    delta = baseline - candidate
    rng = np.random.default_rng(seed)
    # Chunk the resamples for large external test sets.
    resampled = [
        delta[rng.integers(len(delta), size=(min(128, draws - start), len(delta)))].mean(axis=1)
        for start in range(0, draws, 128)
    ]
    bound = np.quantile(np.concatenate(resampled), [0.025, 0.975]).tolist()
    return {
        "mean_mse_reduction": float(delta.mean()), "interval95": bound,
        "episodes": len(delta), "resamples": draws,
    }


@torch.no_grad()
def snapshot(model: nn.Module) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    raw = {name: value.detach().cpu().clone() for name, value in model.named_parameters()}
    effective = {
        f"{name}.effective_weight": layer.effective_weight().detach().cpu().clone()
        for name, layer in model.named_modules() if isinstance(layer, BoundedLinear)
    }
    return raw, effective


def audit(initial: dict[str, Tensor], final: dict[str, Tensor], tolerance: float = 1e-8) -> dict:
    if initial.keys() != final.keys():
        raise ValueError("Audit requires identical named parameter sets")
    entries = []
    for name, old in initial.items():
        new = final[name]
        if old.shape != new.shape or not torch.isfinite(new).all():
            raise ValueError(f"Parameter {name} changed shape or contains nonfinite values")
        delta = (new - old).abs().double()
        entries.append({
            "name": name, "scalars": new.numel(),
            "changed": int((delta > tolerance).sum()),
            "nonzero": int((new.abs() > tolerance).sum()),
            "mean_abs_delta": float(delta.mean()),
            "min_abs_delta": float(delta.min()),
            "rms_delta": float(delta.square().mean().sqrt()),
            "rms_final": float(new.double().square().mean().sqrt()),
        })
    return {
        "tolerance": tolerance, "tensors": len(entries),
        "changed_tensors": sum(row["changed"] > 0 for row in entries),
        "scalars": sum(row["scalars"] for row in entries),
        "changed_scalars": sum(row["changed"] for row in entries),
        "nonzero_scalars": sum(row["nonzero"] for row in entries),
        "detail": entries,
    }
