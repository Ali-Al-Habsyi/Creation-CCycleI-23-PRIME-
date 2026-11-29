"""Publish the additional topology study in the website's benchmark format."""

from argparse import ArgumentParser
from pathlib import Path
import json
import shutil

from creation_prime.checkpoint import json_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def package(root):
    directory = root / "results/topology-matrix"
    source = read(directory / "summary.json")
    cases = {}
    records = []
    for row in source["records"]:
        case, seed = row["case"], row["seed"]
        description = "Bidirectional hub with shared deep interlinks." if row["pattern"] == "star" else "Feed-forward links across two neighbor distances."
        title = "Star" if row["pattern"] == "star" else "Acyclic"
        cases[case] = {"name": f"{title} · {row['data_nodes']}", "description": description}
        fit = read(directory / "runs" / f"{case}-{seed}.json")
        records.append({**row, "history": fit["training"]["history"]})
    json_file(root / "website/data/topology-matrix.json", {
        "models": cases, "benchmark": records, "verification": read(directory / "verification.json"),
    })
    shutil.copyfile(directory / "test-errors.csv", root / "website/data/topology-errors.csv")


if __name__ == "__main__":
    arguments = ArgumentParser(description=__doc__)
    arguments.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    package(arguments.parse_args().root)
