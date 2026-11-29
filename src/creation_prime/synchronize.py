"""Join local domain tables at episode/tick keys and create leak-free partitions."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import csv
import math

import numpy as np
import torch

from .checkpoint import json_file
from .dataset import Samples, Splits, save_csv
from .schema import Graph, Node, require_keys

PARTITIONS = ("train", "validation", "test")
KEY_COLUMNS = ("episode", "tick")


@dataclass(frozen=True, order=True)
class Key:
    episode: str
    tick: int

    @classmethod
    def read(cls, row: Mapping[str, str]) -> "Key":
        episode = row["episode"].strip()
        tick = int(row["tick"])
        if not episode or tick < 0:
            raise ValueError("A key needs a named episode and a nonnegative tick")
        return cls(episode, tick)


@dataclass(frozen=True)
class LocalRow:
    inputs: tuple[float, ...]
    observed_state: tuple[float | None, ...]


@dataclass(frozen=True)
class DomainTable:
    rows: dict[Key, LocalRow]
    duplicates: int


@dataclass(frozen=True)
class Aligned:
    keys: tuple[Key, ...]
    data: Samples
    quality: dict

    def take(self, episodes: set[str]) -> tuple[list[Key], Samples]:
        picked = [index for index, key in enumerate(self.keys) if key.episode in episodes]
        if not picked:
            raise ValueError("An episode partition did not select any sample")
        return [self.keys[i] for i in picked], self.data.select(torch.tensor(picked))


def local_columns(node: Node) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return tuple(f"input.{i}" for i in range(node.drive)), tuple(f"state.{i}" for i in range(node.width))


def _number(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("Input and observed state values must be finite")
    return value


def read_domain(path: Path, node: Node) -> DomainTable:
    """Read one explicitly provided local table. Identical repeated keys are deduplicated."""
    xcolumns, ycolumns = local_columns(node)
    rows = {}
    duplicates = 0
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        header = reader.fieldnames or []
        if len(set(header)) != len(header):
            raise ValueError(f"Duplicate headers in {path}")
        required = set(KEY_COLUMNS + xcolumns)
        if required - set(header):
            raise ValueError(f"{path} is missing columns {sorted(required - set(header))}")
        for number, row in enumerate(reader, start=2):
            try:
                key = Key.read(row)
                values = tuple(_number(row[column]) for column in xcolumns)
                labels = tuple(_number(raw) if (raw := (row.get(column) or "").strip()) else None for column in ycolumns)
            except (ValueError, TypeError, AttributeError) as error:
                raise ValueError(f"{path}:{number}: invalid episode, tick or value") from error
            item = LocalRow(values, labels)
            if key in rows:
                if rows[key] != item:
                    raise ValueError(f"{path}:{number}: conflicting values for episode {key.episode}, tick {key.tick}")
                duplicates += 1
            else:
                rows[key] = item
    if not rows:
        raise ValueError(f"No data rows in {path}")
    return DomainTable(rows, duplicates)


def align(graph: Graph, tables: dict[str, DomainTable], *, join: str = "strict") -> Aligned:
    if set(tables) != set(graph.node_by_id):
        raise ValueError("Supply one table for each declared data node")
    if join not in {"strict", "inner"}:
        raise ValueError("Use strict or inner episode/tick alignment")
    groups = {name: set(source.rows) for name, source in tables.items()}
    shared = set.intersection(*groups.values())
    if join == "strict" and any(group != shared for group in groups.values()):
        missing = {name: len(set.union(*groups.values()) - group) for name, group in groups.items()}
        raise ValueError(f"Domain data have unmatched keys: {missing}")
    if not shared:
        raise ValueError("The provided data domains have no common episode/tick keys")

    input_rows, target_rows, masks, keys = [], [], [], []
    ignored = 0
    for key in sorted(shared):
        local = [tables[node.id].rows[key] for node in graph.nodes]
        observed = [value for row in local for value in row.observed_state]
        measured = [value is not None for value in observed]
        if not any(measured):
            ignored += 1
            continue
        input_rows.append([x for row in local for x in row.inputs])
        target_rows.append([value if value is not None else 0.0 for value in observed])
        masks.append(measured)
        keys.append(key)
    if not keys:
        raise ValueError("Aligned samples need at least one measured state coordinate")
    outcomes = Samples(
        torch.tensor(input_rows, dtype=torch.float32),
        torch.tensor(target_rows, dtype=torch.float32),
        torch.tensor(masks, dtype=torch.bool),
    )
    quality = {
        "join": join, "matched_keys": len(shared), "usable_rows": len(keys),
        "rows_without_measured_state": ignored,
        "episodes": len({key.episode for key in keys}),
        "domains": {
            name: {"records": len(table.rows), "duplicates": table.duplicates,
                   "unmatched_rows": len(groups[name] - shared)}
            for name, table in tables.items()
        },
        "measured_fraction_by_coordinate": outcomes.mask.float().mean(dim=0).tolist(),
    }
    return Aligned(tuple(keys), outcomes, quality)


def _automatic(groups: set[str], seed: int, validation: float, test: float) -> dict[str, set[str]]:
    if len(groups) < 3 or min(validation, test) <= 0 or validation + test >= 1 or seed < 0:
        raise ValueError("Automatic splits need at least three episodes and valid fractions")
    ordered = np.random.default_rng(seed).permutation(sorted(groups)).tolist()
    nv = min(len(groups) - 2, max(1, round(validation * len(groups))))
    nt = min(len(groups) - nv - 1, max(1, round(test * len(groups))))
    return {
        "validation": set(ordered[:nv]),
        "test": set(ordered[nv:nv + nt]),
        "train": set(ordered[nv + nt:]),
    }


def choose_splits(aligned: Aligned, *, assignment: dict | None, seed: int, validation: float, test: float) -> dict:
    groups = {key.episode for key in aligned.keys}
    if assignment is None:
        return _automatic(groups, seed, validation, test)
    require_keys(assignment, set(PARTITIONS), set(), "Episode split")
    counts = defaultdict(int)
    for partition in PARTITIONS:
        chosen = assignment[partition]
        if not isinstance(chosen, list) or not chosen:
            raise ValueError("Each named split needs a nonempty list of episodes")
        for episode in chosen:
            counts[episode] += 1
    if set(counts) != groups or any(count != 1 for count in counts.values()):
        raise ValueError("Explicit splits must assign each episode exactly once")
    return {partition: set(assignment[partition]) for partition in PARTITIONS}


def ingest(
    graph: Graph, files: dict[str, Path], out: Path, *, join: str = "strict", seed: int = 83,
    validation: float = 0.20, test: float = 0.20, assignment: dict | None = None,
) -> dict:
    if set(files) != set(graph.node_by_id):
        raise ValueError("Data manifest node names must match the graph")
    tables = {name: read_domain(path, graph.node_by_id[name]) for name, path in files.items()}
    aligned = align(graph, tables, join=join)
    chosen = choose_splits(aligned, assignment=assignment, seed=seed, validation=validation, test=test)
    aligned_splits = {name: aligned.take(chosen[name]) for name in PARTITIONS}
    data = Splits(*(aligned_splits[key][1] for key in PARTITIONS))
    data.check(graph)
    out.mkdir(parents=True, exist_ok=True)
    report = {**aligned.quality, "split_seed": seed, "partitions": {}}
    for name in PARTITIONS:
        keys, sample = aligned_splits[name]
        save_csv(out / f"{name}.csv", graph, sample)
        with (out / f"{name}-keys.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(KEY_COLUMNS)
            writer.writerows((key.episode, key.tick) for key in keys)
        report["partitions"][name] = {"rows": len(keys), "groups": sorted(chosen[name])}
    json_file(out / "alignment.json", report)
    return report
