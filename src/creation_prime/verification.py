"""Verify held-out benchmarks, familywise tests, and fit claims from scenario records."""

from collections import defaultdict
from pathlib import Path
import csv
import math

import numpy as np

from .checkpoint import json_file


def holm(p_values: list[float]) -> list[float]:
    """Holm's step-down adjustment controls the familywise error rate."""
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in p_values):
        raise ValueError("Invalid p-value")
    adjusted = [0.0] * len(p_values)
    increasing = sorted(range(len(p_values)), key=lambda index: p_values[index])
    largest = 0.0
    for rank, index in enumerate(increasing):
        largest = max(largest, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(largest, 1.0)
    return adjusted


def sign_flip(
    candidate: np.ndarray, reference: np.ndarray, *, draws: int = 12_000, seed: int = 5557,
) -> float:
    """One-sided paired randomization test of a positive MSE gap under exchangeability."""
    if candidate.shape != reference.shape or candidate.ndim != 1 or not len(candidate) or draws < 10:
        raise ValueError("Use aligned scenarios and a positive randomization sample")
    difference = reference - candidate
    if not np.isfinite(difference).all():
        raise ValueError("Scenario errors must be finite")
    observed = difference.sum()
    rng = np.random.default_rng(seed)
    counts = 0
    for first in range(0, draws, 256):
        length = min(256, draws - first)
        signs = rng.choice((-1.0, 1.0), size=(length, len(difference)))
        null = signs @ difference
        counts += int((null >= observed - 1e-14).sum())
    return (counts + 1) / (draws + 1)


def ratio_interval(
    candidate: np.ndarray, baseline: np.ndarray, *, seed: int = 943, draws: int = 4000,
) -> tuple[float, list[float]]:
    """Bootstrap a normalized RMSE using identical scenario resamples."""
    if candidate.shape != baseline.shape or candidate.ndim != 1 or not len(baseline):
        raise ValueError("Paired nonnegative error arrays are required")
    if min(candidate.min(), baseline.min()) < 0 or baseline.sum() <= 0 or draws <= 0:
        raise ValueError("The mean baseline must have strictly positive error")
    weight = candidate.sum() / baseline.sum()
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, draws, 128):
        picked = rng.integers(len(baseline), size=(min(128, draws - start), len(baseline)))
        denominator = baseline[picked].sum(axis=1)
        numerator = candidate[picked].sum(axis=1)
        estimates.extend(np.sqrt(numerator[denominator > 0] / denominator[denominator > 0]))
    if not estimates:
        raise ValueError("Insufficient positive baseline resamples")
    return float(np.sqrt(weight)), np.quantile(estimates, (0.025, 0.975)).tolist()


def rows(path: Path) -> dict[tuple[str, int], dict[str, np.ndarray]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        methods = [k for k in reader.fieldnames or [] if k not in {"case", "seed", "scenario"}]
        groups = defaultdict(dict)
        for row in reader:
            identity = (row["case"], int(row["seed"]))
            index = int(row["scenario"])
            if index in groups[identity] or index < 0:
                raise ValueError(f"Repeated or invalid held-out scenario in {identity}")
            values = [float(row[key]) for key in methods]
            if any(value < 0 or not math.isfinite(value) for value in values):
                raise ValueError(f"Invalid squared error in {identity}")
            groups[identity][index] = values
    if not groups or not {"crystal", "mean", "ridge", "local", "dense"} <= set(methods):
        raise ValueError("The benchmark scenario file is empty or misses a reference")
    grouped = {}
    for identity, cases in groups.items():
        ordered = sorted(cases)
        if ordered != list(range(len(ordered))):
            raise ValueError(f"Missing held-out scenario in {identity}")
        matrix = np.array([cases[i] for i in ordered])
        grouped[identity] = {method: matrix[:, idx] for idx, method in enumerate(methods)}
    return grouped


def certify(suite: dict, episodes: dict[tuple[str, int], dict[str, np.ndarray]]) -> dict:
    """Reconcile score summaries and compute independent uncertainty for the primary suite."""
    records = {(row["case"], row["seed"]): row for row in suite["records"]}
    if records.keys() != episodes.keys():
        raise ValueError("Summary and episode files have different graph/seed cases")
    comparisons, audits = [], []
    methods = ("local", "ridge", "dense")
    for i, (identity, tests) in enumerate(episodes.items()):
        row = records[identity]
        estimate = tests["crystal"]
        for method, outcome in row["metrics"].items():
            if len(tests[method]) != outcome["samples"] or not np.isclose(
                tests[method].mean(), outcome["mse"], rtol=5e-7, atol=1e-10,
            ):
                raise ValueError(f"Stored MSE is inconsistent for {identity} and {method}")
        ratio, interval = ratio_interval(estimate, tests["mean"], seed=1608 + i)
        audits.append({
            "case": identity[0], "seed": identity[1], "scenarios": len(estimate),
            "nrmse": ratio, "nrmse_bootstrap95": interval,
            "upper_interval_meets_0_15": interval[1] <= 0.15,
        })
        for method in methods:
            comparisons.append({
                "case": identity[0], "seed": identity[1], "against": method,
                "mse_reduction": float((tests[method] - estimate).mean()),
                "p_one_sided": sign_flip(estimate, tests[method], seed=1931 + i),
                "paired_bootstrap95": row["paired_mse_reduction"][method]["interval95"],
            })
    for entry, adjusted in zip(comparisons, holm([value["p_one_sided"] for value in comparisons])):
        entry["p_holm"] = adjusted
        entry["reject_at_0_05"] = adjusted < 0.05
    return {
        "primary_runs": len(audits), "paired_holdout_scenarios": sum(row["scenarios"] for row in audits),
        "nrmse": audits, "tests": comparisons, "test_family_size": len(comparisons),
        "assumption": "Within each run, paired scenario errors are exchangeable under the sharp null.",
        "resampling": {"randomization": 12_000, "bootstrap": 4000},
    }


def verify_folder(path: Path, target: Path) -> dict:
    import json

    suite = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    result = certify(suite, rows(path / "test-errors.csv"))
    json_file(target, result)
    return result
