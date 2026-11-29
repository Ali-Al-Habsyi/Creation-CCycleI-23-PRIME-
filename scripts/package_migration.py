"""Export the fitted migration models and verify them on regenerated observations."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import csv
import shutil

import torch

from export_browser_bank import PARITY_LIMIT, TOLERANCE, compare_packet, packet_from_splits, read
from creation_prime.checkpoint import json_file, load
from creation_prime.dataset import teacher
from creation_prime.migration_study import METHODS, datasets, layouts, shifted_teacher
from creation_prime.portable import write_model


def release(root):
    source = root / "results/migration"
    summary = read(source / "summary.json")
    if summary["quick"]:
        raise ValueError("Use the full migration experiment for the portable evidence")
    catalog, audit_rows, csv_rows = [], [], []
    bank = root / "website/data/checkpoints"
    runner = root / "scripts/check_browser_models.mjs"
    for case in summary["runs"]:
        count, seed = case["base_nodes"], case["seed"]
        original, variants = layouts(count)
        graph = variants[case["action"]]
        parent = teacher(original, seed + 4010, interlink_gain=.76)
        local = case["local_seed"]
        actual = shifted_teacher(parent, graph, local)
        partitions = datasets(actual, local + 8509, tuple(case["sizes"][phase] for phase in ("train", "validation", "test")))
        directory = source / "fits" / f"n{count}-{seed}" / case["action"]
        for method in METHODS:
            checkpoint = directory / f"{method}.pt"
            identity = f"{case['id']}--{method}"
            portable = bank / f"{identity}.json"
            spec = write_model(checkpoint, portable)
            verified, per_item, examples = compare_packet(identity, runner, portable, packet_from_splits(load(checkpoint), partitions, local))
            displayed = case["methods"][method]["final"]["normalized_rmse"]
            if abs(displayed - verified["normalized_rmse"]) > 2e-5:
                raise ValueError(f"Fitted loss disagrees with the original migration study for {identity}")
            row = {"id": identity, "case": case["id"], "method": method, "group": "migration", "seed": seed,
                   "nodes": len(spec["nodes"]), "links": len(spec["links"]),
                   "sha256": sha256(portable.read_bytes()).hexdigest(),
                   "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
                   "recorded_fp32_nrmse": displayed, **verified}
            catalog.append({**row, "program": portable.name, "examples": examples})
            audit_rows.append(row)
            csv_rows.extend({"checkpoint": identity, **item} for item in per_item)
        print(f"Packaged {case['id']} with {case['sizes']['test']} repeated drives per method", flush=True)
    checks = {
        "models": len(catalog), "holdout_scenarios": len(csv_rows),
        "distinct_case_scenarios": sum(case["sizes"]["test"] for case in summary["runs"]),
        "clamped_scenarios": sum(row["clamped_scenarios"] for row in audit_rows),
        "precision": "PyTorch CPU float64 vs JavaScript Number", "tolerance": TOLERANCE, "parity_limit": PARITY_LIMIT,
        "maximum": {key: max(row[key] for row in audit_rows) for key in (
            "max_fp64_state_delta", "max_fp32_state_delta", "max_one_step_delta", "max_clamped_state_delta", "max_returned_certificate",
        )},
    }
    json_file(source / "cross-runtime.json", {**checks, "records": audit_rows})
    json_file(bank / "index-migration.json", {"audit": checks, "checkpoints": catalog})
    json_file(root / "website/data/migration.json", summary)
    shutil.copyfile(source / "test-errors.csv", root / "website/data/migration-errors.csv")
    with (source / "cross-runtime-scenarios.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, csv_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    torch.set_num_threads(1)
    release(args.root.resolve())
