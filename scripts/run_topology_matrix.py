"""Fit and test independent stars and acyclic graphs at matched node counts."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import multiprocessing
import os
import platform

import numpy as np
import torch

from creation_prime.benchmark import run_graph
from creation_prime.checkpoint import json_file
from creation_prime.topology import make_graph
from creation_prime.training import Training
from creation_prime.verification import verify_folder


COUNTS = (7, 13, 21)
PATTERNS = ("star", "dag")
SEEDS = (47, 59)


def fit_one(job):
    count, pattern, seed, directory = job
    torch.set_num_threads(1)
    graph = make_graph(
        count, pattern, mode="attention", hidden=(4,),
        share=True, name=f"{pattern}{count}",
    )
    settings = Training(warmup=360, refinement=60, seed=seed, rate=0.012, refinement_rate=0.004)
    summary, rows = run_graph(graph, seed, directory, configuration=settings)
    return {**summary, "pattern": pattern}, rows


def run(directory: Path, workers: int) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    jobs = [(n, p, seed, directory) for n in COUNTS for p in PATTERNS for seed in SEEDS]
    if workers == 1:
        runs = list(map(fit_one, jobs))
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            runs = list(pool.map(fit_one, jobs))
    records = [row for row, _ in runs]
    errors = [episode for _, scenarios in runs for episode in scenarios]
    report = {
        "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
        "torch_threads_per_fit": 1, "quick": False,
        "design": {"patterns": PATTERNS, "node_counts": COUNTS, "seeds": SEEDS,
                   "aggregation": "attention", "shared_link_hidden": [4], "test_rows_per_run": 320},
        "records": records,
    }
    json_file(directory / "summary.json", report)
    with (directory / "test-errors.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, errors[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(errors)
    verify_folder(directory, directory / "verification.json")
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/topology-matrix"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    run(args.output, args.workers)


if __name__ == "__main__":
    main()
