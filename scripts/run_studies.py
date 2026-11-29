"""Run the documented experiment tree on one machine with separate output directories."""

from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys


@dataclass(frozen=True)
class Job:
    name: str
    arguments: tuple[str, ...]
    outputs: tuple[Path, ...]


def commands(out: Path, quick: bool) -> list[Job]:
    optional = ("--smoke",) if quick else ()
    cases = ("--cases", "ring3", "complete5", "--seeds", "7") if quick else ()
    specification = [
        ("benchmark", "benchmark", ("--output", str(out / "benchmark"), *cases, *optional), "summary.json"),
        ("switch", "switch", ("--output", str(out / "switch"), *optional), "summary.json"),
        ("routes", "routes", ("--output", str(out / "routes"), *optional), "summary.json"),
        ("growth", "growth", ("--output", str(out / "growth"), *optional), "summary.json"),
        ("sensing", "sense", ("--output", str(out / "sensing"), *optional), "summary.json"),
        ("temporal", "temporal", ("--output", str(out / "temporal"), *optional), "summary.json"),
        ("assembly", "assemble", ("--output", str(out / "assembly"), *optional), "summary.json"),
        ("packing", "packing", ("--output", str(out / "packing"), *optional), "summary.json"),
        ("lift", "lift", ("--output", str(out / "lift"), *optional), "summary.json"),
        ("identification", "identify", ("--output", str(out / "identification")), "identification.json"),
        ("tetrahedron", "study", ("examples/tetrahedron.json", "--output", str(out / "tetrahedron"),
                                 *(optional if quick else ("--long",))), "summary.json"),
    ]
    if not quick:
        checkpoint_directory = str(out / "benchmark/checkpoints")
        specification.extend([
            ("uncertainty", "uncertainty", (checkpoint_directory, "--output", str(out / "uncertainty")), "summary.json"),
            ("observations", "observe", (checkpoint_directory, "--output", str(out / "observations")), "summary.json"),
            ("ablation", "ablation", (checkpoint_directory, "--output", str(out / "ablation")), "summary.json"),
        ])
    result = [
        Job(label, (command, *args), (out / label / receipt,))
        for label, command, args, receipt in specification
    ]
    for stem in ("ring3-7",) if quick else ("ring3-23", "complete5-7", "mixed8-7", "ring32-7"):
        target = out / "diagnostics" / f"{stem}.json"
        result.append(Job(
            f"diagnose-{stem}",
            ("diagnose", str(out / "benchmark/checkpoints" / f"{stem}.pt"), "--output", str(target)),
            (target,),
        ))
    return result


def run(out: Path, threads: int, quick: bool, selected: set[str] | None) -> None:
    queue = commands(out, quick)
    known = {i.name for i in queue} | {"local-episodes"}
    if selected and selected - known:
        raise ValueError(f"Unknown jobs {sorted(selected - known)}")
    environment = os.environ.copy()
    environment["OPENBLAS_NUM_THREADS"] = str(threads)
    environment["OMP_NUM_THREADS"] = str(threads)
    for task in queue:
        if selected and task.name not in selected:
            continue
        command = [sys.executable, "-m", "creation_prime", "--threads", str(threads), *task.arguments]
        print(f"Running {task.name}", flush=True)
        subprocess.run(command, env=environment, check=True)
        for output in task.outputs:
            result = json.loads(output.read_text(encoding="utf-8"))
            if not result:
                raise ValueError(f"Empty result at {output}")
    if not selected or "local-episodes" in selected:
        local = [sys.executable, "examples/local_episode_pipeline.py", "--output", str(out / "local-episodes")]
        if quick:
            local.append("--quick")
        subprocess.run(local, env=environment, check=True)
        if not (out / "local-episodes/local-model.pt").is_file():
            raise ValueError("The local episode pipeline did not produce a checkpoint")
    if not quick and (not selected or "benchmark" in selected):
        from creation_prime.verification import verify_folder

        verify_folder(out / "benchmark", out / "benchmark" / "verification.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--only", nargs="+", help="Run named jobs and supply any required earlier artifacts")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Threads must be positive")
    run(args.output.resolve(), args.threads, args.quick, set(args.only) if args.only else None)


if __name__ == "__main__":
    main()
