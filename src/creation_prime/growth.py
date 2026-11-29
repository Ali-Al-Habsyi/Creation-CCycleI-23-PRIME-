"""Test expansion to a larger data graph with held-out cold and warm controls."""

from pathlib import Path

import torch

from .benchmark import mean_training
from .checkpoint import json_file, save
from .dataset import Splits, sample, synthetic, teacher
from .edit import Edit, apply, changes
from .metrics import paired_gain, scenario_errors, score
from .model import Crystal
from .schema import Edge, Node
from .topology import make_graph
from .training import Training, predict, train
from .transfigure import copy_compatible


def growth_experiment(out: Path, *, quick: bool = False) -> dict:
    seed = 29003
    before = make_graph(5, "ring", name="before-growth")
    edit = Edit(
        add_nodes=(Node("D6", 3, 3), Node("D7", 2, 3)),
        add_links=(
            Edge("e5_6", "D5", "D6", 2, hidden=(3,)), Edge("e6_7", "D6", "D7", 2),
            Edge("e7_5", "D7", "D5", 2), Edge("e7_2", "D7", "D2", 2),
        ),
    )
    after = apply(before, edit, "after-growth")
    teacher_before = teacher(before, seed)
    teacher_after = teacher(after, seed + 31)
    carry = copy_compatible(teacher_before, teacher_after)
    old = synthetic(before, seed, seed + 4, sizes=(450, 120, 220))
    after_size = (120, 40, 60) if quick else (320, 130, 320)
    data = Splits(
        sample(teacher_after, after_size[0], seed + 125, 1, label_noise=0.002),
        sample(teacher_after, after_size[1], seed + 125, 2),
        sample(teacher_after, after_size[2], seed + 125, 3),
    )
    torch.manual_seed(seed + 12)
    old_model = Crystal(before)
    base = train(old_model, old, Training(
        warmup=10 if quick else 168, refinement=3 if quick else 28,
        seed=seed, validation_every=12,
    ))
    settings = Training(
        warmup=9 if quick else 48, refinement=3 if quick else 12,
        rate=0.013, seed=seed + 20, validation_every=6,
    )
    metrics = {}
    predictions = {}
    for kind in ("cold", "transfer"):
        torch.manual_seed(seed + 33)
        model = Crystal(after)
        initialized = copy_compatible(old_model, model) if kind == "transfer" else None
        initial = predict(model, data.test)
        result = train(model, data, settings)
        prediction = predict(model, data.test)
        predictions[kind] = scenario_errors(prediction, data.test)
        metrics[kind] = {
            "initial": score(initial, data.test, mean_training(data.train)),
            "after_training": score(prediction, data.test, mean_training(data.train)),
            "transferred": initialized, "history": result["history"],
            "parameter_audit": result["parameters"],
        }
        save(out / f"{kind}.pt", model)
    report = {
        "graph_change": changes(before, after),
        "invariant_teacher_subgraphs": carry,
        "original_validation_mse": base["validation_mse"],
        "labels_for_larger_graph": dict(zip(("train", "validation", "test"), after_size)),
        "retrained_models": metrics,
        "paired_transfer_gain": paired_gain(predictions["transfer"], predictions["cold"]),
    }
    json_file(out / "summary.json", report)
    before.save(out / "before.json")
    after.save(out / "after.json")
    return report
