"""Reconcile the public report with checkpoints, generated holdouts, and repository sources."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
import csv
import json
import math
import re
import subprocess

import numpy as np
import torch

from creation_prime.benchmark import GOAL_NRMSE, mean_training
from creation_prime.checkpoint import json_file, load
from creation_prime.dataset import synthetic
from creation_prime.metrics import audit, scenario_errors, score, snapshot
from creation_prime.model import Crystal
from creation_prime.schema import Graph
from creation_prime.solve import infer
from creation_prime.verification import certify, rows

ORIGINAL_REVISION = "8a7104767d033f96ef2d8926c4c575bdb7a8a9ad"
REPORT_PDF = Path("report/Creation-Construction-Cycle-PRIME.pdf")
REPORT_SOURCE = Path("report/REPORT.md")
SOURCE_PAGES = {
    "CREATION_CONSTRUCTION_CYCLE_2_PRIME (1).pdf": 34,
    "CREATION__CONSTRUCTION_CYCLE_2 (1).pdf": 30,
    "CROSSDL_DERIVATIVES (2).pdf": 114,
    "Creation Notes - Expanded Proposal Style.pdf": 23,
    "WORMPROPAGATION_PRIME (1).pdf": 36,
}
CATEGORIES = {
    "src/creation_prime": "equilibrium implementation",
    "src/crossdl": "CrossDL support library",
    "src/prime_solution": "field and operator support library",
    "src/prime_team": "team sensing support library",
    "src/prime_adaptation": "adaptation support library",
    "tests": "verification code",
    "report": "report generation",
    "scripts": "experiment tooling",
    "examples": "runnable examples",
}
LINK = re.compile(r"!?\[[^\]\n]*\]\((?:<([^>\n]+)>|([^\s)]+))(?:\s+\"[^\"]*\")?\)")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def git(root: Path, *arguments: str) -> bytes:
    return subprocess.run(["git", "-C", str(root), *arguments], check=True, capture_output=True).stdout


def checksum(payload: bytes) -> str:
    return sha256(payload).hexdigest()


def source_entry(root: Path, filename: str, pages: int, *, check_history: bool) -> dict:
    present = (root / filename).read_bytes()
    require(present.startswith(b"%PDF-"), f"Invalid proposal PDF: {filename}")
    if check_history:
        original = git(root, "show", f"{ORIGINAL_REVISION}:{filename}")
        require(original == present, f"Original proposal was modified: {filename}")
    return {"path": filename, "pages": pages, "bytes": len(present), "sha256": checksum(present)}


def source_candidates(root: Path) -> Iterator[tuple[str, Path]]:
    for group, category in CATEGORIES.items():
        for path in sorted((root / group).rglob("*.py")):
            if path.is_file() and "__pycache__" not in path.parts:
                yield category, path


def inventory(root: Path, *, check_history: bool) -> dict:
    files, categories = [], defaultdict(lambda: {"files": 0, "physical_lines": 0, "nonblank_lines": 0})
    for category, path in source_candidates(root):
        raw = path.read_bytes()
        text_lines = raw.decode("utf-8").splitlines()
        total = len(text_lines)
        nonblank = sum(bool(line.strip()) for line in text_lines)
        categories[category]["files"] += 1
        categories[category]["physical_lines"] += total
        categories[category]["nonblank_lines"] += nonblank
        files.append({"path": path.relative_to(root).as_posix(), "category": category,
                      "physical_lines": total, "nonblank_lines": nonblank, "sha256": checksum(raw)})
    return {
        "counting_rule": "Physical lines in Python source, including tests and reproduction tools. Generated data and reports are excluded.",
        "python_files": len(files),
        "python_physical_lines": sum(row["physical_lines"] for row in files),
        "python_nonblank_lines": sum(row["nonblank_lines"] for row in files),
        "runtime_python_physical_lines": sum(row["physical_lines"] for row in files if row["path"].startswith("src/")),
        "categories": dict(categories),
        "baseline_proposal_revision": ORIGINAL_REVISION,
        "original_pages": sum(SOURCE_PAGES.values()),
        "proposal_pdfs": [source_entry(root, path, pages, check_history=check_history)
                          for path, pages in SOURCE_PAGES.items()],
        "source_files": files,
    }


def audit_counters(value: dict, expected: dict, label: str) -> None:
    for attribute in ("scalars", "changed_scalars", "nonzero_scalars", "tensors", "changed_tensors"):
        require(value[attribute] == expected[attribute], f"{label} disagrees on {attribute}")


def check_fit(root: Path, row: dict, scenarios: dict) -> dict:
    case, seed = row["case"], row["seed"]
    name = f"{case}-{seed}"
    artifact = root / "checkpoints" / f"{name}.pt"
    model = load(artifact)
    metadata = read(root / "runs" / f"{name}.json")
    require(model.graph == Graph.read(metadata["topology"]), f"{name}: checkpoint differs from declared graph")
    require((len(model.graph.nodes), len(model.graph.edges)) == (row["data_nodes"], row["edges"]),
            f"{name}: inconsistent node or link count")
    torch.manual_seed(seed)
    original = Crystal(model.graph)
    before, before_effective = snapshot(original)
    after, after_effective = snapshot(model)
    tolerance = metadata["training"]["parameters"]["tolerance"]
    measured = audit(before, after, tolerance)
    effective = audit(before_effective, after_effective, tolerance)
    audit_counters(measured, row["params"], f"{name}/raw")
    audit_counters(effective, row["effective_weights"], f"{name}/effective")
    require(measured["scalars"] == measured["changed_scalars"] == measured["nonzero_scalars"],
            f"{name}: an observed trainable parameter failed the movement or magnitude criterion")
    edge_keys = [key for key in before_effective if key.startswith("edge_blocks.")]
    interlinks = audit({key: before_effective[key] for key in edge_keys},
                      {key: after_effective[key] for key in edge_keys}, tolerance)
    data = synthetic(model.graph, seed + 3000, seed + 8000, sizes=(880, 160, 320))
    prediction = infer(model, data.test.drives)
    statistics = score(prediction.state, data.test, mean_training(data.train))
    for key, value in row["metrics"]["crystal"].items():
        require(math.isclose(statistics[key], value, rel_tol=4e-5, abs_tol=1e-9),
                f"{name}: regenerated holdout disagrees on {key}. Observed {statistics[key]:.8g}, expected {value:.8g}")
    hidden = scenario_errors(prediction.state, data.test)
    recorded = scenarios[case, seed]["crystal"]
    max_difference = float(np.max(np.abs(recorded - hidden)))
    require(np.allclose(recorded, hidden, rtol=2e-4, atol=1e-7), f"{name}: scenario scores disagree")
    require(statistics["normalized_rmse"] < GOAL_NRMSE, f"{name}: regenerated NRMSE exceeds target")
    return {
        "case": case, "seed": seed, "nodes": row["data_nodes"],
        "checkpoint_sha256": checksum(artifact.read_bytes()),
        "raw_total": measured["scalars"],
        "raw_changed": measured["changed_scalars"],
        "raw_nonzero": measured["nonzero_scalars"],
        "effective_total": effective["scalars"],
        "effective_changed": effective["changed_scalars"],
        "effective_nonzero": effective["nonzero_scalars"],
        "effective_edge_weights_total": interlinks["scalars"],
        "effective_edge_weights_changed": interlinks["changed_scalars"],
        "effective_edge_weights_nonzero": interlinks["nonzero_scalars"],
        "min_parameter_delta": min(item["min_abs_delta"] for item in measured["detail"]),
        "nrmse": statistics["normalized_rmse"],
        "scenarios": len(recorded),
        "largest_scenario_mse_difference": max_difference,
        "largest_certified_solver_error": float(prediction.certified_error.max()),
    }


def audit_models(root: Path) -> dict:
    benchmark = root / "results/benchmark"
    suite = read(benchmark / "summary.json")
    require(not suite["quick"], "The report requires the full benchmark")
    errors = rows(benchmark / "test-errors.csv")
    measured = [check_fit(benchmark, row, errors) for row in suite["records"]]
    significance = certify(suite, errors)
    previous = read(benchmark / "verification.json")
    indices = lambda tests: {(row["case"], row["seed"], row["against"]): row for row in tests}
    original, regenerated = indices(previous["tests"]), indices(significance["tests"])
    require(original.keys() == regenerated.keys(), "Different hypotheses in the benchmark evidence")
    for key, recomputed in regenerated.items():
        require(recomputed["reject_at_0_05"] == original[key]["reject_at_0_05"], f"Inference conclusion differs: {key}")
    confirmed = Counter(row["against"] for row in regenerated.values() if row["reject_at_0_05"])
    counts = [key for key in measured[0] if key.startswith(("raw_", "effective_"))]
    return {
        "primary_runs": len(measured), "paired_holdout_scenarios": sum(row["scenarios"] for row in measured),
        "minimum_nrmse": min(row["nrmse"] for row in measured),
        "maximum_nrmse": max(row["nrmse"] for row in measured),
        "maximum_bootstrap_upper_bound": max(row["nrmse_bootstrap95"][1] for row in significance["nrmse"]),
        "significant_wins_holm_0_05": dict(confirmed),
        **{field: sum(row[field] for row in measured) for field in counts},
        "fits": measured,
    }


def check_report(root: Path) -> dict:
    content = (root / REPORT_PDF).read_bytes()
    require(content.startswith(b"%PDF-"), "The published report must be a PDF")
    images = set()
    checked_links = 0
    for name, cwd in ((Path("README.md"), root), (REPORT_SOURCE, root / REPORT_SOURCE.parent)):
        text = (root / name).read_text(encoding="utf-8")
        for angle, bare in LINK.findall(text):
            candidate = angle or bare
            if "://" in candidate or candidate.startswith("#"):
                continue
            path = cwd / candidate.split("#")[0]
            require(path.exists(), f"Broken link in {name}: {candidate}")
            checked_links += 1
            if path.suffix == ".png":
                require(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), f"Invalid report figure {path}")
                images.add(path)
    require(len(images) >= 12, "Missing report figures")
    with (root / "results/benchmark/test-errors.csv").open(encoding="utf-8", newline="") as stream:
        held_out = sum(1 for _ in csv.DictReader(stream))
    return {"pdf": REPORT_PDF.as_posix(), "sha256": checksum(content), "bytes": len(content),
            "referenced_figures": len(images), "checked_local_links": checked_links, "scenario_rows": held_out}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--check-proposal-history", action="store_true", help="Compare all source PDFs to the original Git revision")
    parser.add_argument("--write", action="store_true", help="Write the inventory and checkpoint audit under results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    code = inventory(args.root, check_history=args.check_proposal_history)
    validation = audit_models(args.root)
    validation["report"] = check_report(args.root)
    require(validation["report"]["scenario_rows"] == validation["paired_holdout_scenarios"], "Report scenario counts differ")
    if args.write:
        json_file(args.root / "results/source-inventory.json", code)
        json_file(args.root / "results/checkpoint-audit.json", validation)
    print(json.dumps({k: v for k, v in validation.items() if k != "fits"}, indent=2))
    print(f"{code['python_physical_lines']:,} lines of Python in {code['python_files']} files")


if __name__ == "__main__":
    main()
