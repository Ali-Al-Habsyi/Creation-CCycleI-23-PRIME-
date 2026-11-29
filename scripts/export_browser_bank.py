"""Export fitted studies and compare the JavaScript solver with full PyTorch holdouts."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import csv
import json
import math
import subprocess

import torch

from creation_prime.benchmark import mean_training
from creation_prime.checkpoint import json_file, load
from creation_prime.dataset import synthetic
from creation_prime.portable import write_model
from creation_prime.solve import Clamped, SolverOptions, infer

TOLERANCE = 1e-12
PARITY_LIMIT = 3e-12


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def configurations(root: Path):
    for group in ("benchmark", "topology-matrix", "tetrahedron"):
        path = root / group
        source = read(path / "summary.json")
        for record in source.get("records", [source]):
            case, seed = record["case"], record["seed"]
            yield group, record, path / "checkpoints" / f"{case}-{seed}.pt"


@torch.no_grad()
def packet(checkpoint: Path, seed: int) -> dict:
    original = load(checkpoint)
    splits = synthetic(original.graph, seed + 3000, seed + 8000, sizes=(880, 160, 320))
    return packet_from_splits(original, splits, seed)


@torch.no_grad()
def packet_from_splits(original, splits, seed: int) -> dict:
    data = splits.test
    original_eval = infer(original, data.drives)
    model = original.double()
    drives = data.drives.double()
    options = SolverOptions(tolerance=TOLERANCE)
    reference = infer(model, drives, options)
    rng = torch.Generator().manual_seed(91_779 + seed)
    probes = torch.randn(reference.state.shape, generator=rng, dtype=torch.float64) * 0.6
    shifted = model(probes, drives)
    observed = torch.zeros_like(reference.state[:8], dtype=torch.bool)
    for row in range(len(observed)):
        observed[row, row % observed.shape[1]] = True
        observed[row, (row + 5) % observed.shape[1]] = True
    measurements = data.targets[:8].double()
    conditional = infer(model, drives[:8], options, clamped=Clamped(measurements, observed)).state
    clamped_probes = [{
        "drive": drives[i].tolist(),
        "values": [[j, float(measurements[i, j])] for j in torch.where(observed[i])[0].tolist()],
        "reference": conditional[i].tolist(),
    } for i in range(len(conditional))]
    return {
        "tolerance": TOLERANCE, "drives": drives.tolist(), "probes": probes.tolist(),
        "production": original_eval.state.tolist(), "reference": reference.state.tolist(),
        "targets": data.targets.tolist(), "map_expected": shifted.tolist(),
        "training_mean": mean_training(splits.train).tolist(), "clamps": clamped_probes,
    }


def audit_drive_set(checkpoint: Path, runner: Path, formula: Path, seed: int) -> tuple[dict, list, list]:
    return compare_packet(checkpoint.stem, runner, formula, packet(checkpoint, seed))


def compare_packet(name: str, runner: Path, formula: Path, supplied: dict) -> tuple[dict, list, list]:
    compared = subprocess.run(
        ["node", str(runner), str(formula)], input=json.dumps(supplied), text=True,
        capture_output=True, check=True,
    )
    result = json.loads(compared.stdout)
    scenarios = result["records"]
    worst_state = max(row["max_fp64_state_delta"] for row in scenarios)
    worst_map = max(row["max_one_step_delta"] for row in scenarios)
    worst_observed = max(result["conditioned"])
    if max(worst_state, worst_map, worst_observed) > PARITY_LIMIT:
        raise RuntimeError(f"Parity tolerance exceeded at {name}: {worst_state}, {worst_map}, {worst_observed}")
    nrmse = math.sqrt(sum(row["mse"] for row in scenarios) / sum(row["baseline_mse"] for row in scenarios))
    audit = {
        "scenarios": len(scenarios), "clamped_scenarios": len(result["conditioned"]),
        "max_fp64_state_delta": worst_state, "max_fp32_state_delta": max(r["max_fp32_state_delta"] for r in scenarios),
        "max_one_step_delta": worst_map, "max_clamped_state_delta": worst_observed,
        "normalized_rmse": nrmse, "max_returned_certificate": max(r["error_bound"] for r in scenarios),
        "max_iterations": max(r["iterations"] for r in scenarios),
        "bound": result["q"], "engine": result["engine"],
    }
    return audit, scenarios, supplied["drives"][:4]


def audit(root: Path) -> dict:
    outputs = root / "results/cross-runtime"
    assets = root / "website/data/checkpoints"
    runner = root / "scripts/check_browser_models.mjs"
    catalog, records, scenarios = [], [], []
    for group, fit, binary in configurations(root / "results"):
        seed = fit["seed"]
        port = assets / f"{binary.stem}.json"
        model = write_model(binary, port)
        verified, compared, examples = audit_drive_set(binary, runner, port, seed)
        reported = fit["metrics"]["crystal"]["normalized_rmse"]
        if abs(reported - verified["normalized_rmse"]) > 2e-5:
            raise RuntimeError(f"Held-out score differs from the recorded study for {binary.stem}")
        sha = sha256(port.read_bytes()).hexdigest()
        record = {"id": binary.stem, "group": group, "seed": seed,
                  "nodes": len(model["nodes"]), "links": len(model["links"]),
                  "sha256": sha, "checkpoint_sha256": sha256(binary.read_bytes()).hexdigest(),
                  "recorded_fp32_nrmse": reported, **verified}
        records.append(record)
        catalog.append({**record, "program": port.name, "examples": examples})
        scenarios.extend({"checkpoint": binary.stem, **row} for row in compared)
        print(f"{binary.stem}: {verified['scenarios']} held-out, max FP64 state delta {verified['max_fp64_state_delta']:.3g}", flush=True)
    summary = {
        "models": len(records), "holdout_scenarios": len(scenarios),
        "clamped_scenarios": sum(r["clamped_scenarios"] for r in records),
        "precision": "PyTorch CPU float64 vs JavaScript Number",
        "tolerance": TOLERANCE, "parity_limit": PARITY_LIMIT,
        "maximum": {key: max(r[key] for r in records) for key in (
            "max_fp64_state_delta", "max_fp32_state_delta", "max_one_step_delta", "max_clamped_state_delta", "max_returned_certificate",
        )},
        "torch": str(torch.__version__), "node": records[0]["engine"], "records": records,
    }
    json_file(outputs / "summary.json", summary)
    json_file(assets / "index.json", {"checkpoints": catalog, "audit": {k: v for k, v in summary.items() if k != "records"}})
    with (outputs / "scenarios.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, scenarios[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(scenarios)
    return summary


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    torch.set_num_threads(1)
    audit(args.root.resolve())


if __name__ == "__main__":
    main()
