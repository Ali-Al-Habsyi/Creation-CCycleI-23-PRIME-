"""Controlled changes to a fitted graph under a shared adaptation budget."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import csv
import multiprocessing

import numpy as np
import torch

from .benchmark import GOAL_NRMSE, mean_training
from .checkpoint import json_file, save
from .dataset import Samples, Splits, generator, sample, teacher
from .edit import Edit, apply, changes
from .metrics import paired_gain, scenario_errors, score, snapshot, audit
from .model import Crystal
from .schema import Edge, Graph, Node
from .topology import make_graph
from .training import Training, predict, train
from .transplant import transplant
from .verification import holm, ratio_interval, sign_flip

FAMILIES = ("expand", "contract", "rewire")
METHODS = ("cold", "strict", "aligned")
COUNTS = (6, 10)
SEEDS = (101, 127)


def layouts(count: int) -> tuple[Graph, dict[str, Graph]]:
    base = make_graph(count, "bidirectional", mode="concat", name=f"base-{count}")
    expanded = apply(base, Edit(
        add_nodes=(Node("extraA", 3, 3), Node("extraB", 2, 4)),
        add_links=(
            Edge("joinA", "D2", "extraA", 2), Edge("joinB", "extraA", "extraB", 2, hidden=(3,)),
            Edge("relayA", "extraA", "D1", 2), Edge("relayB", "extraB", "D2", 2),
        ),
    ), f"expand-{count}")
    reduced = apply(base, Edit(
        drop_nodes=("D3", "D5"),
        add_links=(Edge("bridge2", "D2", "D4", 2, hidden=(3,)), Edge("bridge4", "D4", "D6", 2)),
    ), f"contract-{count}")
    rewired = apply(base, Edit(
        drop_links=("e1_2", "e4_5"),
        add_links=(Edge("skip2", "D4", "D2", 2), Edge("skip5", "D2", "D5", 2)),
    ), f"rewire-{count}")
    return base, dict(zip(FAMILIES, (expanded, reduced, rewired)))


@torch.no_grad()
def shifted_teacher(source: Crystal, changed: Graph, seed: int) -> Crystal:
    """Preserve named physical roles and add independent perturbations after an edit."""
    target = teacher(changed, seed, interlink_gain=.73)
    alignment = transplant(source, target)
    rng = generator(seed, 27)
    # A newly opened readout path contributes at the teacher before learning starts.
    for entry in alignment["partial_readouts"]:
        fresh = entry["new_columns"]
        if fresh:
            first = target.integrators[f"node_{entry['node']}"].layers[0]
            first.weight[:, fresh] = .12 * torch.randn(first.weight.shape[0], len(fresh), generator=rng)
    # Small coefficient drift applies independently to reused and new components.
    for weight in target.parameters():
        weight.add_(.012 * torch.randn(weight.shape, generator=rng))
    return target


def datasets(model: Crystal, seed: int, sizes: tuple[int, int, int]) -> Splits:
    train_rows, validation_rows, test_rows = sizes
    return Splits(
        sample(model, train_rows, seed, 1, label_noise=.002),
        sample(model, validation_rows, seed, 2),
        sample(model, test_rows, seed, 3),
    )


@torch.no_grad()
def drift(original: Crystal, target: Samples, changed: Graph, seed: int) -> float:
    """Compare teacher predictions on surviving states under matched exogenous inputs."""
    base = original.graph
    base_inputs = .9 * torch.randn(len(target.drives), base.drive_width, generator=generator(seed, 918))
    common = [node.id for node in base.nodes if node.id in changed.node_by_id]
    for name in common:
        base_inputs[:, base.drive_slices[name]] = target.drives[:, changed.drive_slices[name]]
    old = predict(original, Samples(
        base_inputs, torch.zeros(len(base_inputs), base.state_width),
        torch.ones(len(base_inputs), base.state_width, dtype=torch.bool),
    ))
    previous = torch.cat([old[:, base.state_slices[name]] for name in common], dim=1)
    truth = torch.cat([target.targets[:, changed.state_slices[name]] for name in common], dim=1)
    return float((truth - previous).square().mean().sqrt())


def fit_variants(reference: Crystal, changed: Graph, splits: Splits, seed: int, output: Path, *, quick: bool):
    target_mean = mean_training(splits.train)
    settings = Training(
        warmup=22 if quick else 148, refinement=6 if quick else 36,
        seed=seed, validation_every=8 if quick else 12, rate=.012, refinement_rate=.0045,
    )
    metrics, predictions = {}, {}
    output.mkdir(parents=True, exist_ok=True)
    changed.save(output / "graph.json")
    for method in METHODS:
        torch.manual_seed(seed + 37)
        model = Crystal(changed)
        cold_weights, _ = snapshot(model)
        reuse = None if method == "cold" else transplant(reference, model, preserve_channels=method == "aligned")
        start = score(predict(model, splits.test), splits.test, target_mean)
        fitted = train(model, splits, settings)
        after = predict(model, splits.test)
        predictions[method] = scenario_errors(after, splits.test)
        metrics[method] = {
            "initial": start, "final": score(after, splits.test, target_mean), "transfer": reuse,
            "training": fitted, "audit_against_cold_initialization": audit(cold_weights, snapshot(model)[0]),
        }
        save(output / f"{method}.pt", model)
    predictions["mean"] = scenario_errors(target_mean.expand_as(splits.test.targets), splits.test)
    return metrics, predictions, asdict(settings)


def fit_block(job):
    count, seed, output, quick = job
    torch.set_num_threads(1)
    original, variants = layouts(count)
    start = teacher(original, seed + 4010, interlink_gain=.76)
    benchmark = datasets(start, seed + 8010, (144, 48, 64) if quick else (960, 192, 320))
    torch.manual_seed(seed + 73)
    learned = Crystal(original)
    profile = Training(
        warmup=32 if quick else 400, refinement=8 if quick else 64, seed=seed + 74,
        validation_every=12, rate=.012, refinement_rate=.005,
    )
    source_fit = train(learned, benchmark, profile)
    source_measured = score(predict(learned, benchmark.test), benchmark.test, mean_training(benchmark.train))
    root = output / "fits" / f"n{count}-{seed}"
    save(root / "donor.pt", learned)
    source = {"profile": asdict(profile), "test": source_measured, "training": source_fit}
    json_file(root / "donor.json", source)
    targets = []
    for offset, (action, graph) in enumerate(variants.items()):
        local_seed = seed + 1500 + 101 * offset + count * 501
        new = shifted_teacher(start, graph, local_seed)
        sizes = (128, 48, 64) if quick else (320, 144, 320)
        data = datasets(new, local_seed + 8509, sizes)
        fits, errors, preset = fit_variants(learned, graph, data, local_seed, root / action, quick=quick)
        ident = f"{action}-{count}-{seed}"
        row = {
            "id": ident, "action": action, "seed": seed, "local_seed": local_seed, "base_nodes": count,
            "graph_change": changes(original, graph), "sizes": dict(zip(("train", "validation", "test"), sizes)),
            "teacher_state_drift_rmse": drift(start, data.test, graph, local_seed),
            "contraction_bound": graph.contraction, "donor_test_nrmse": source_measured["normalized_rmse"],
            "training_settings": preset, "methods": fits,
        }
        json_file(root / action / "run.json", row)
        print(ident, *(f"{key}={value['final']['normalized_rmse']:.4f}" for key, value in fits.items()), flush=True)
        targets.append((row, errors))
    return targets


def comparisons(records):
    claims = []
    for index, (row, data) in enumerate(records):
        ratio, interval = ratio_interval(data["aligned"], data["mean"], seed=910 + index)
        row["aligned_nrmse_interval95"] = interval
        row["aligned_nrmse"] = ratio
        row["upper_meets_goal"] = interval[1] <= GOAL_NRMSE
        for baseline in ("cold", "strict"):
            claims.append({"id": row["id"], "against": baseline,
                **paired_gain(data["aligned"], data[baseline], seed=1550 + index),
                "p_one_sided": sign_flip(data["aligned"], data[baseline], seed=1480 + index),
            })
    for row, value in zip(claims, holm([test["p_one_sided"] for test in claims])):
        row["p_holm"] = value
        row["significant"] = value < .05
    return claims


def experiment(output: Path, *, workers: int = 1, quick: bool = False) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    jobs = [(count, seed, output, quick) for count in COUNTS for seed in (SEEDS[:1] if quick else SEEDS)]
    if workers == 1:
        blocks = list(map(fit_block, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            blocks = list(pool.map(fit_block, jobs))
    trials = [case for block in blocks for case in block]
    claims = comparisons(trials)
    with (output / "test-errors.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("case", "scenario", *METHODS, "mean"))
        for row, errors in trials:
            writer.writerows((row["id"], i, *(errors[key][i] for key in (*METHODS, "mean")))
                             for i in range(len(errors["mean"])))
    summary = {
        "quick": quick, "inference_nrmse_goal": GOAL_NRMSE, "comparisons": claims,
        "runs": [{**row, "methods": {label: {key: fit[key] for key in ("initial", "final", "transfer")}
                                      for label, fit in row["methods"].items()}} for row, _ in trials],
    }
    json_file(output / "summary.json", summary)
    return summary
