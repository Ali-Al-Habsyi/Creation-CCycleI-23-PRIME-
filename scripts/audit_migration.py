"""Independently regenerate learning references and paired statistics from saved fits."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import csv
import hashlib
import math
import statistics
import subprocess

import numpy as np
import torch

from audit_integration import source_inventory, read
from creation_prime.benchmark import mean_training
from creation_prime.checkpoint import json_file, load
from creation_prime.dataset import teacher
from creation_prime.metrics import audit, scenario_errors, snapshot
from creation_prime.migration_study import METHODS, comparisons, datasets, layouts, shifted_teacher
from creation_prime.model import Crystal
from creation_prime.training import predict
from creation_prime.transplant import transplant

UPSTREAM = "ff35ff657239840fab0ee9f4a2cd8d036341861a"
PARAMETER_KEYS = ("scalars", "changed_scalars", "nonzero_scalars")


def compare_counts(actual, saved):
    if any(actual[key] != saved[key] for key in PARAMETER_KEYS):
        raise ValueError("Stored and reconstructed parameter counts diverge")
    if actual["scalars"] != actual["changed_scalars"] or actual["scalars"] != actual["nonzero_scalars"]:
        raise ValueError("At least one fitted value equals its start or lies below the magnitude threshold")
    return {**{key: actual[key] for key in PARAMETER_KEYS},
            "min_absolute_move": min(row["min_abs_delta"] for row in actual["detail"])}


def proof(source):
    with (source / "test-errors.csv").open(encoding="utf-8", newline="") as stream:
        cases = {}
        for row in csv.DictReader(stream):
            grouped = cases.setdefault(row["case"], {key: [] for key in (*METHODS, "mean")})
            if len(grouped["mean"]) != int(row["scenario"]):
                raise ValueError("Holdouts must have consecutive unique scenario IDs")
            for key, values in grouped.items():
                value = float(row[key])
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid scenario loss")
                values.append(value)
    return {name: {key: np.asarray(values) for key, values in outcome.items()} for name, outcome in cases.items()}


def donor(directory, graph, seed):
    fitted = load(directory / "donor.pt")
    torch.manual_seed(seed + 73)
    start = Crystal(graph)
    saved = read(directory / "donor.json")
    counts = compare_counts(audit(snapshot(start)[0], snapshot(fitted)[0]), saved["training"]["parameters"])
    return fitted, {"seed": seed, "nodes": len(graph.nodes), **counts}


def edited_case(directory, record, prior, scenarios):
    size, seed = record["base_nodes"], record["seed"]
    base, variants = layouts(size)
    graph = variants[record["action"]]
    local = record["local_seed"]
    plant = shifted_teacher(teacher(base, seed + 4010, interlink_gain=.76), graph, local)
    dataset = datasets(plant, local + 8509, tuple(record["sizes"][key] for key in ("train", "validation", "test")))
    baseline = mean_training(dataset.train).expand_as(dataset.test.targets)
    np.testing.assert_allclose(scenarios["mean"], scenario_errors(baseline, dataset.test), rtol=2e-5, atol=1e-8)
    original_receipt = read(directory / "run.json")
    receipts = {}
    for method in METHODS:
        torch.manual_seed(local + 37)
        fresh = Crystal(graph)
        cold = snapshot(fresh)[0]
        if method != "cold":
            transplant(prior, fresh, preserve_channels=method == "aligned")
        checkpoint = directory / f"{method}.pt"
        model = load(checkpoint)
        if model.graph != graph:
            raise ValueError(f"Invalid fitted topology at {checkpoint}")
        stored = original_receipt["methods"][method]
        trained = snapshot(model)[0]
        receipts[method] = {
            "post_transfer": compare_counts(audit(snapshot(fresh)[0], trained), stored["training"]["parameters"]),
            "cold": compare_counts(audit(cold, trained), stored["audit_against_cold_initialization"]),
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }
        regenerated = scenario_errors(predict(model, dataset.test), dataset.test)
        np.testing.assert_allclose(scenarios[method], regenerated, rtol=2e-5, atol=1e-8)
        nrmse = float(np.sqrt(regenerated.mean() / scenarios["mean"].mean()))
        if not math.isclose(nrmse, stored["final"]["normalized_rmse"], rel_tol=1e-6):
            raise ValueError("Displayed NRMSE diverges from rerun inference")
    return {"case": record["id"], "methods": receipts}


def study(root, source):
    measured = read(source / "summary.json")
    scenarios = proof(source)
    previous = {}
    receipts = []
    for record in measured["runs"]:
        n, seed = record["base_nodes"], record["seed"]
        key = n, seed
        directory = source / "fits" / f"n{n}-{seed}"
        if key not in previous:
            previous[key] = donor(directory, layouts(n)[0], seed)
        receipts.append(edited_case(directory / record["action"], record, previous[key][0], scenarios[record["id"]]))
    rebuilt = comparisons([(dict(row), scenarios[row["id"]]) for row in measured["runs"]])
    if rebuilt != measured["comparisons"]:
        raise ValueError("Stored paired bootstrap or corrected tests do not reproduce")
    if len(scenarios) != len(measured["runs"]):
        raise ValueError("Unexpected scenario groups")
    audit_rows = [method["post_transfer"] for row in receipts for method in row["methods"].values()]
    aligned = [row["methods"]["aligned"]["post_transfer"] for row in receipts]
    served = read(root / "website/data/checkpoints/index-migration.json")
    for case in receipts:
        for method, audited in case["methods"].items():
            artifact = next(row for row in served["checkpoints"] if row["id"] == f"{case['case']}--{method}")
            if artifact["checkpoint_sha256"] != audited["sha256"]:
                raise ValueError("The explorer package points at a different trained model")
    final_nrmse = [row["methods"]["aligned"]["final"]["normalized_rmse"] for row in measured["runs"]]
    return {
        "cases": len(receipts), "held_out_scenarios": sum(len(row["mean"]) for row in scenarios.values()),
        "adjusted_comparisons": len(rebuilt), "significant_wins": dict(Counter(row["against"] for row in rebuilt if row["significant"])),
        "qualified_cases": sum(row["upper_meets_goal"] for row in measured["runs"]),
        "aligned_nrmse_range": [min(final_nrmse), max(final_nrmse)],
        "largest_aligned_upper95": max(row["aligned_nrmse_interval95"][1] for row in measured["runs"]),
        "mean_nrmse_by_method": {name: statistics.mean(row["methods"][name]["final"]["normalized_rmse"] for row in measured["runs"]) for name in METHODS},
        "trainable_scalars": sum(row["scalars"] for row in audit_rows),
        "aligned_trainable_scalars": sum(row["scalars"] for row in aligned),
        "smallest_absolute_move": min(row["min_absolute_move"] for row in audit_rows),
        "donor_audit": [row[1] for row in previous.values()], "fit_audits": receipts,
    }


def check_prior(root):
    inherited = ("report/Creation-Construction-Cycle-22-PRIME.pdf", "website/assets/prime-integrated-report.pdf",
                 "results/integrated-verification.json", "results/cross-runtime/summary.json")
    for location in inherited:
        expected = subprocess.check_output(["git", "-C", str(root), "show", f"{UPSTREAM}:{location}"])
        if expected != (root / location).read_bytes():
            raise ValueError(f"Inherited evidence changed: {location}")
    inventory = source_inventory(root)
    inventory["upstream_revisions"] = {**inventory["upstream_revisions"], "Creation-CCycleI-22-PRIME": UPSTREAM}
    return inventory


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = args.root / "results/migration"
    data = study(args.root, source)
    inventory = check_prior(args.root)
    if args.write:
        json_file(source / "verified.json", data)
        json_file(args.root / "results/cycle23-inventory.json", inventory)
    print(f"Source: {inventory['physical_source_lines']:,} code lines ({inventory['physical_lines_by_language']['Python']:,} Python)")
    print(f"Edited cases: {data['cases']} with {data['held_out_scenarios']:,} scenarios")
    print(f"Post-transfer scalar audit passed: {data['trainable_scalars']:,} values")


if __name__ == "__main__":
    main()
