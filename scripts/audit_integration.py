"""Audit the integrated repository without depending on either upstream checkout."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import subprocess

import torch

from audit_release import check_fit, read
from creation_prime.checkpoint import json_file
from creation_prime.verification import certify, rows

SOURCE_REVISIONS = {
    "Creation-CCycleI-2-PRIME": "9879774987e2a93cee65a3032c18e4292ba2f1e2",
    "Ali-Al-Habsyi.github.io": "4ea70d512f70802e61789c25041fd25534b627d2",
}
LANGUAGES = {".py": "Python", ".mjs": "JavaScript", ".css": "CSS", ".html": "HTML", ".sh": "Shell", ".tex": "TeX"}


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def check_sources(root: Path):
    source = read(root / "results/source-inventory.json")
    for document in source["proposal_pdfs"]:
        if fingerprint(root / document["path"]) != document["sha256"]:
            raise ValueError(f"The imported proposal differs from its source: {document['path']}")
    audit = read(root / "results/checkpoint-audit.json")
    published = audit["report"]["sha256"]
    if published != fingerprint(root / audit["report"]["pdf"]):
        raise ValueError("The imported report differs from the original checkpoint audit")
    if published != fingerprint(root / "website/assets/prime-report.pdf"):
        raise ValueError("The website's original report differs from the research copy")
    return source["proposal_pdfs"]


def source_inventory(root):
    paths = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"]).decode().split("\0")
    counts, file_count = Counter(), Counter()
    for name in paths:
        path = root / name
        language = LANGUAGES.get(path.suffix)
        if language is None:
            continue
        counts[language] += len(path.read_text(encoding="utf-8").splitlines())
        file_count[language] += 1
    return {
        "upstream_revisions": SOURCE_REVISIONS, "original_proposals": check_sources(root),
        "physical_source_lines": sum(counts.values()), "source_files": sum(file_count.values()),
        "physical_lines_by_language": dict(counts), "source_files_by_language": dict(file_count),
        "counting_rule": "Tracked code includes the runtime, website, tests, reproduction tooling and TeX. It excludes Markdown, JSON, CSV, PDFs and images.",
    }


def combined(root):
    summaries, held_out, checkpoints = [], {}, []
    for study in ("benchmark", "topology-matrix"):
        directory = root / "results" / study
        study_runs = read(directory / "summary.json")["records"]
        scenario_errors = rows(directory / "test-errors.csv")
        if set(held_out) & set(scenario_errors):
            raise ValueError("Conflicting run identity across benchmark suites")
        held_out.update(scenario_errors)
        summaries.extend(study_runs)
        checkpoints.extend({"suite": study, **check_fit(directory, record, scenario_errors)} for record in study_runs)
    family = certify({"records": summaries}, held_out)
    accepted = Counter(row["against"] for row in family["tests"] if row["reject_at_0_05"])
    extrema = [row["nrmse"] for row in family["nrmse"]]
    counters = ["raw_total", "raw_changed", "raw_nonzero", "effective_total", "effective_changed", "effective_nonzero",
                "effective_edge_weights_total", "effective_edge_weights_changed", "effective_edge_weights_nonzero"]
    trained = {name: sum(row[name] for row in checkpoints) for name in counters}
    if trained["raw_total"] != trained["raw_changed"] or trained["raw_total"] != trained["raw_nonzero"]:
        raise ValueError("A persisted trainable scalar failed the displacement or magnitude criterion")
    return {
        "primary_runs": family["primary_runs"], "paired_holdout_scenarios": family["paired_holdout_scenarios"],
        "minimum_nrmse": min(extrema), "maximum_nrmse": max(extrema),
        "maximum_per_run_bootstrap_upper": max(row["nrmse_bootstrap95"][1] for row in family["nrmse"]),
        "joint_significant_wins_at_0_05": dict(accepted), "joint_test_family_size": family["test_family_size"],
        "smallest_absolute_move": min(row["min_parameter_delta"] for row in checkpoints),
        **trained, "checkpoints": checkpoints, "statistics": family,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    inventory = source_inventory(args.root)
    if inventory["physical_lines_by_language"].get("Python", 0) <= 10_000:
        raise ValueError("The tracked Python source does not exceed 10,000 lines")
    result = combined(args.root)
    if args.write:
        json_file(args.root / "results/integration-inventory.json", inventory)
        json_file(args.root / "results/integrated-verification.json", result)
    print(f"Tracked source: {inventory['physical_source_lines']:,} lines")
    print(f"Paired holdouts: {result['paired_holdout_scenarios']:,} across {result['primary_runs']} runs")
    print(f"Joint adjusted wins: {result['joint_significant_wins_at_0_05']}")
    print(f"NRMSE: {result['minimum_nrmse']:.6f}–{result['maximum_nrmse']:.6f}")


if __name__ == "__main__":
    main()
