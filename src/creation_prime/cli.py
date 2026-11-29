"""Command-line workflows for topology editing, fitting, inference and studies."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

import torch

from .accelerate import anderson
from .ablation import ablation_experiment
from .assembly import assembly_experiment
from .benchmark import CASES, benchmark, mean_training, run_graph
from .checkpoint import json_file, load, save, stage
from .compose import tetrahedron
from .dataset import Splits, columns, load_csv, load_measurements, save_csv, synthetic
from .diagnostics import diagnose
from .edit import Edit, apply, changes
from .growth import growth_experiment
from .higher_order import lift_experiment
from .identification import experiment as identify
from .interlinks import route_experiment
from .metrics import score
from .model import Crystal
from .observations import condition, observation_experiment, residual_law
from .packed import packing_experiment
from .uncertainty import uncertainty_experiment
from .schema import ENCODERS, Graph
from .sensing import sensing_experiment
from .synchronize import ingest
from .temporal import temporal_experiment
from .solve import Clamped, SolverOptions, infer
from .topology import PATTERNS, describe, make_graph, promoted_graph
from .training import Training, predict, train
from .transfigure import Switching, experiment as switching
from .transplant import transplant


def print_record(data: dict) -> None:
    print(json.dumps(data, indent=2, allow_nan=False))


def graph_file(path: Path, graph: Graph) -> None:
    json_file(path, asdict(graph))


def input_read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {path}")
    return value


def _config(args) -> None:
    graph = make_graph(
        args.nodes, args.pattern, width=args.width, drive=args.drive,
        mode=args.merge, hidden=tuple(args.hidden), encoders=tuple(args.encoders),
        groups=args.groups, share=args.share,
    )
    graph_file(args.output, graph)
    print_record(describe(graph))


def _info(args) -> None:
    print_record(describe(Graph.load(args.graph)))


def _edit(args) -> None:
    graph = Graph.load(args.graph)
    modified = apply(graph, Edit.read(input_read(args.edits)), args.name)
    graph_file(args.output, modified)
    print_record(changes(graph, modified))


def _transplant(args) -> None:
    if args.seed < 0 or args.output.resolve() == args.report.resolve():
        raise ValueError("Use a nonnegative seed and separate checkpoint and report paths")
    parent = load(args.checkpoint)
    graph = Graph.load(args.graph)
    torch.manual_seed(args.seed)
    dtype = next(parent.parameters()).dtype
    model = Crystal(graph).to(dtype=dtype)
    report = {"change": changes(parent.graph, graph),
              "initialization": transplant(parent, model, preserve_channels=not args.strict)}
    save(args.output, model)
    json_file(args.report, report)
    print_record(report)


def _promote(args) -> None:
    prior = Graph.load(args.graph)
    graph = promoted_graph(prior, args.mode, width=args.width, drive=args.drive, cap=args.edge_cap)
    graph_file(args.output, graph)
    print_record(describe(graph))


def _fit(args) -> None:
    graph = Graph.load(args.graph)
    splits = Splits(*(load_csv(path, graph) for path in (args.train, args.validation, args.test)))
    torch.manual_seed(args.seed)
    model = Crystal(graph)
    if args.resume:
        old = load(args.resume)
        if old.graph != graph:
            raise ValueError("Resume requires the same topology and coordinate layout")
        model.load_state_dict(old.state_dict())
    options = Training(
        warmup=args.warmup, refinement=args.refinement, seed=args.seed, rate=args.rate,
        refinement_rate=args.refine_rate, batch=args.batch, gradient=args.gradient, optimizer=args.optimizer,
    )
    report = train(model, splits, options)
    estimate = predict(model, splits.test, options.solver)
    metrics = score(estimate, splits.test, mean_training(splits.train))
    save(args.output, model)
    json_file(args.report, {"training": report, "test": metrics, "graph": describe(graph)})
    print_record(metrics)


def _forecast(args) -> None:
    model = load(args.model)
    if args.clamp:
        drives, constraints = load_measurements(args.inputs, model.graph, dtype=next(model.parameters()).dtype)
    else:
        drives = load_csv(args.inputs, model.graph, with_targets=False).to(next(model.parameters()).dtype)
        constraints = None
    options = SolverOptions(tolerance=args.tolerance)
    predictions, checks = [], []
    for start in range(0, len(drives), args.batch):
        stop = start + args.batch
        clamp = None if constraints is None else Clamped(
            constraints.values[start:stop], constraints.mask[start:stop],
        )
        if args.solver == "anderson":
            outcome = anderson(model, drives[start:stop], options, clamped=clamp)
            checks.append(outcome.trace[-1]["max_certified_error"])
        else:
            outcome = infer(model, drives[start:stop], options, clamped=clamp)
            checks.append(float(outcome.certified_error.max()))
        predictions.append(outcome.state)
    _, target = columns(model.graph)
    with stage(args.output) as scratch:
        with scratch.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(target)
            for tensor in predictions:
                writer.writerows(tensor.tolist())
    print_record({"predictions": len(drives), "max_certified_error": max(checks)})


def _complete(args) -> None:
    model = load(args.model)
    dtype = next(model.parameters()).dtype
    calibration = load_csv(args.calibration, model.graph)
    drives, constraints = load_measurements(args.inputs, model.graph, dtype=dtype)
    reference = infer(model, calibration.drives.to(dtype)).state
    law = residual_law(reference, calibration, shrinkage=args.shrinkage)
    estimates = []
    variances = []
    for start in range(0, len(drives), args.batch):
        stop = start + args.batch
        observations = Clamped(constraints.values[start:stop], constraints.mask[start:stop])
        prior = infer(model, drives[start:stop]).state
        posterior = condition(prior, law, observations, args.observation_variance)
        estimates.extend(posterior.mean.tolist())
        variances.extend(posterior.variance.tolist())
    _, labels = columns(model.graph)
    with stage(args.output) as scratch:
        with scratch.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(labels + [f"{name}.variance" for name in labels])
            writer.writerows(mean + variance for mean, variance in zip(estimates, variances))
    print_record({"predictions": len(estimates), "calibration_rows": len(calibration.drives),
                  "measurement_variance": args.observation_variance})


def _generate(args) -> None:
    graph = Graph.load(args.graph)
    sets = synthetic(
        graph, args.teacher_seed, args.seed, sizes=(args.train_rows, args.validation_rows, args.test_rows),
        label_noise=args.label_noise, missing=args.missing,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    numbers = {}
    for split in ("train", "validation", "test"):
        dataset = getattr(sets, split)
        save_csv(args.output / f"{split}.csv", graph, dataset)
        numbers[split] = len(dataset.drives)
    json_file(args.output / "dataset.json", {
        "graph": describe(graph), "samples": numbers, "seed": args.seed, "teacher_seed": args.teacher_seed,
        "train_noise": args.label_noise, "train_missing_fraction": args.missing,
    })
    print_record(numbers)


def _diagnostics(args) -> None:
    model = load(args.model)
    report = diagnose(model, seed=args.seed)
    json_file(args.output, report)
    print_record({
        "local_spectral_radius": report["local_spectral_radius"],
        "max_central_difference_error": report["gradient_check"]["max_central_difference_error"],
    })


def _benchmark(args) -> None:
    benchmark(args.output, args.seeds, args.cases, quick=args.smoke)


def _switch(args) -> None:
    report = switching(args.output, Switching(nodes=args.nodes, seed=args.seed), quick=args.smoke)
    print_record({name: result["mean_cost"] for name, result in report["held_out_cost"].items()})


def _grow(args) -> None:
    report = growth_experiment(args.output, quick=args.smoke)
    print_record(report["paired_transfer_gain"])


def _routes(args) -> None:
    report = route_experiment(args.output, quick=args.smoke)
    print_record({key: {"trained_links": detail["links"]} for key, detail in report.items()})


def _identify(args) -> None:
    results = identify(args.output)
    print_record({key: details["test_selected"] for key, details in results.items()})


def _sense(args) -> None:
    report = sensing_experiment(args.output, quick=args.smoke)
    print_record({key: {k: v["mse"] for k,v in case["test"].items()} for key,case in report.items()})


def _temporal(args) -> None:
    report = temporal_experiment(args.output, quick=args.smoke)
    print_record({key: value["accuracy"]["crystal"]["mse"] for key, value in report.items()})


def _assemble(args) -> None:
    report = assembly_experiment(args.output, quick=args.smoke)
    print_record({key: value["winner"] for key, value in report.items()})


def _packing(args) -> None:
    result = packing_experiment(args.output, quick=args.smoke)
    print_record({key: data["median_seconds_packed"] for key, data in result.items()})


def _uncertainty(args) -> None:
    result = uncertainty_experiment(args.checkpoints, args.output)
    print_record({"checkpoints": len(result)})


def _ablation(args) -> None:
    result = ablation_experiment(args.checkpoints, args.output)
    print_record({"checkpoints": len(result)})


def _observe(args) -> None:
    result = observation_experiment(args.checkpoints, args.output)
    print_record({"checkpoints": len(result)})


def _synchronize(args) -> None:
    graph = Graph.load(args.graph)
    manifest = input_read(args.manifest)
    if set(manifest) - {"tables", "assignments"} or "tables" not in manifest:
        raise ValueError("The manifest needs tables and can provide assignments")
    files = {key: args.manifest.parent / Path(value) for key, value in manifest["tables"].items()}
    report = ingest(graph, files, args.output, join=args.join, seed=args.seed,
                    validation=args.validation_fraction, test=args.test_fraction,
                    assignment=manifest.get("assignments"))
    print_record(report)


def _lift(args) -> None:
    report = lift_experiment(args.output, quick=args.smoke)
    print_record({key: case["metrics"]["active"]["prediction_mse"] for key, case in report.items()})


def _tetrahedron(args) -> None:
    graph = tetrahedron()
    graph_file(args.output, graph)
    print_record(describe(graph))


def _study(args) -> None:
    graph = Graph.load(args.graph)
    configuration = None
    if args.long:
        configuration = Training(warmup=360, refinement=55, seed=args.seed, rate=0.010)
    result, episodes = run_graph(
        graph, args.seed, args.output, quick=args.smoke, configuration=configuration,
    )
    json_file(args.output / "summary.json", result)
    json_file(args.output / "test-errors.json", episodes)


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Choose a positive integer")
    return value


def add_common_output(parser, *, directory: bool = False) -> None:
    parser.add_argument("--output", type=Path, required=True,
                        help="Output directory" if directory else "Output file")


def add_fit_commands(commands) -> None:
    fit = commands.add_parser("fit", help="Train on explicitly separated local CSV files")
    fit.add_argument("graph", type=Path)
    fit.add_argument("--train", type=Path, required=True)
    fit.add_argument("--validation", type=Path, required=True)
    fit.add_argument("--test", type=Path, required=True)
    fit.add_argument("--report", type=Path, required=True)
    fit.add_argument("--resume", type=Path)
    fit.add_argument("--seed", type=int, default=7)
    fit.add_argument("--warmup", type=int, default=210)
    fit.add_argument("--refinement", type=int, default=38)
    fit.add_argument("--rate", type=float, default=0.018)
    fit.add_argument("--refine-rate", type=float, default=0.006)
    fit.add_argument("--batch", type=positive, default=96)
    fit.add_argument("--gradient", choices=("implicit", "unroll"), default="implicit")
    fit.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    add_common_output(fit)
    fit.set_defaults(run=_fit)

    forecast = commands.add_parser("predict", help="Solve state values from a checkpoint and local inputs")
    forecast.add_argument("model", type=Path)
    forecast.add_argument("inputs", type=Path)
    forecast.add_argument("--clamp", action="store_true", help="Treat provided state columns as observed")
    forecast.add_argument("--solver", choices=("picard", "anderson"), default="picard")
    forecast.add_argument("--tolerance", type=float, default=1e-5)
    forecast.add_argument("--batch", type=positive, default=256)
    add_common_output(forecast)
    forecast.set_defaults(run=_forecast)

    complete = commands.add_parser("complete", help="Infer unmeasured states using residual calibration")
    complete.add_argument("model", type=Path)
    complete.add_argument("calibration", type=Path, help="Independent CSV of observed calibration states")
    complete.add_argument("inputs", type=Path, help="Drives and optional new state observations")
    complete.add_argument("--observation-variance", type=float, default=0.0)
    complete.add_argument("--shrinkage", type=float, default=0.15)
    complete.add_argument("--batch", type=positive, default=256)
    add_common_output(complete)
    complete.set_defaults(run=_complete)

    generate = commands.add_parser("generate", help="Create independent synthetic CSV partitions")
    generate.add_argument("graph", type=Path)
    generate.add_argument("--teacher-seed", type=int, default=3013)
    generate.add_argument("--seed", type=int, default=8023)
    generate.add_argument("--train-rows", type=positive, default=880)
    generate.add_argument("--validation-rows", type=positive, default=160)
    generate.add_argument("--test-rows", type=positive, default=320)
    generate.add_argument("--label-noise", type=float, default=0.002)
    generate.add_argument("--missing", type=float, default=0.0)
    add_common_output(generate, directory=True)
    generate.set_defaults(run=_generate)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--threads", type=positive, default=1, help="PyTorch runtime threads")
    commands = root.add_subparsers(dest="command", required=True)
    config = commands.add_parser("configure", help="Build a graph with configurable node counts and interlinks")
    config.add_argument("--nodes", type=positive, required=True)
    config.add_argument("--pattern", choices=PATTERNS, default="ring")
    config.add_argument("--merge", choices=("concat", "sum", "mean", "gated", "attention", "mixed"), default="concat")
    config.add_argument("--width", type=positive, default=2)
    config.add_argument("--drive", type=positive, default=3)
    config.add_argument("--groups", type=positive, default=3)
    config.add_argument("--hidden", type=positive, nargs="*", default=())
    config.add_argument("--encoders", choices=sorted(ENCODERS), nargs="+", default=("linear",))
    config.add_argument("--share", action="store_true")
    add_common_output(config)
    config.set_defaults(run=_config)

    info = commands.add_parser("inspect", help="Check a graph, endpoints, and contraction certificate")
    info.add_argument("graph", type=Path)
    info.set_defaults(run=_info)

    modify = commands.add_parser("edit", help="Add or remove named data nodes and interlinks")
    modify.add_argument("graph", type=Path)
    modify.add_argument("edits", type=Path)
    modify.add_argument("--name")
    add_common_output(modify)
    modify.set_defaults(run=_edit)

    migrate = commands.add_parser("transplant", help="Initialize an edited graph from a learned checkpoint")
    migrate.add_argument("checkpoint", type=Path)
    migrate.add_argument("graph", type=Path)
    migrate.add_argument("--report", type=Path, required=True)
    migrate.add_argument("--seed", type=int, default=7)
    migrate.add_argument("--strict", action="store_true", help="Keep only entirely unchanged modules")
    add_common_output(migrate)
    migrate.set_defaults(run=_transplant)

    promote = commands.add_parser("promote", help="Represent each interlink as a data node")
    promote.add_argument("graph", type=Path)
    promote.add_argument("--mode", choices=("line", "complete"), default="line")
    promote.add_argument("--width", type=positive, default=2)
    promote.add_argument("--drive", type=positive, default=3)
    promote.add_argument("--edge-cap", type=positive, default=2000)
    add_common_output(promote)
    promote.set_defaults(run=_promote)

    add_fit_commands(commands)
    diagnostic = commands.add_parser("diagnose", help="Check spectral radius, walks, and implicit gradients")
    diagnostic.add_argument("model", type=Path)
    diagnostic.add_argument("--seed", type=int, default=87)
    add_common_output(diagnostic)
    diagnostic.set_defaults(run=_diagnostics)

    ben = commands.add_parser("benchmark", help="Train and compare the held-out inference suite")
    ben.add_argument("--cases", choices=[case.label for case in CASES], nargs="+",
                     default=[case.label for case in CASES])
    ben.add_argument("--seeds", type=int, nargs="+", default=[7, 23])
    ben.add_argument("--smoke", action="store_true")
    add_common_output(ben, directory=True)
    ben.set_defaults(run=_benchmark)

    switch = commands.add_parser("switch", help="Train and evaluate an architecture switch policy")
    switch.add_argument("--seed", type=int, default=885)
    switch.add_argument("--nodes", type=positive, default=5)
    switch.add_argument("--smoke", action="store_true")
    add_common_output(switch, directory=True)
    switch.set_defaults(run=_switch)

    grow = commands.add_parser("growth", help="Compare cold and transferred graph expansion")
    grow.add_argument("--smoke", action="store_true")
    add_common_output(grow, directory=True)
    grow.set_defaults(run=_grow)

    routes = commands.add_parser("routes", help="Measure validation-selected data-domain paths")
    routes.add_argument("--smoke", action="store_true")
    add_common_output(routes, directory=True)
    routes.set_defaults(run=_routes)

    identification = commands.add_parser("identify", help="Estimate unknown interlink support on finite calibration data")
    add_common_output(identification, directory=True)
    identification.set_defaults(run=_identify)

    sense = commands.add_parser("sense", help="Plan observations on a finite data graph")
    sense.add_argument("--smoke", action="store_true")
    add_common_output(sense, directory=True)
    sense.set_defaults(run=_sense)

    temporal = commands.add_parser("temporal", help="Fit and evaluate recursive temporal forecasts")
    temporal.add_argument("--smoke", action="store_true")
    add_common_output(temporal, directory=True)
    temporal.set_defaults(run=_temporal)

    assembly = commands.add_parser("assemble", help="Calibrate architectures with successive halving")
    assembly.add_argument("--smoke", action="store_true")
    add_common_output(assembly, directory=True)
    assembly.set_defaults(run=_assemble)

    packing = commands.add_parser("packing", help="Check equality and timing of batched interlink execution")
    packing.add_argument("--smoke", action="store_true")
    add_common_output(packing, directory=True)
    packing.set_defaults(run=_packing)

    uncertainty = commands.add_parser("uncertainty", help="Calibrate and score simultaneous intervals")
    uncertainty.add_argument("checkpoints", type=Path)
    add_common_output(uncertainty, directory=True)
    uncertainty.set_defaults(run=_uncertainty)

    ablation = commands.add_parser("ablation", help="Test learned interlink contributions on held-out inputs")
    ablation.add_argument("checkpoints", type=Path)
    add_common_output(ablation, directory=True)
    ablation.set_defaults(run=_ablation)

    observe = commands.add_parser("observe", help="Evaluate conditioned inference under sparse node measurements")
    observe.add_argument("checkpoints", type=Path)
    add_common_output(observe, directory=True)
    observe.set_defaults(run=_observe)

    synchronize = commands.add_parser("synchronize", help="Align domain CSVs without splitting an episode across sets")
    synchronize.add_argument("graph", type=Path)
    synchronize.add_argument("manifest", type=Path)
    synchronize.add_argument("--join", choices=("strict", "inner"), default="strict")
    synchronize.add_argument("--seed", type=int, default=83)
    synchronize.add_argument("--validation-fraction", type=float, default=0.20)
    synchronize.add_argument("--test-fraction", type=float, default=0.20)
    add_common_output(synchronize, directory=True)
    synchronize.set_defaults(run=_synchronize)

    lift = commands.add_parser("lift", help="Predict a missing link using learned higher-order relations")
    lift.add_argument("--smoke", action="store_true")
    add_common_output(lift, directory=True)
    lift.set_defaults(run=_lift)

    hierarchy = commands.add_parser("tetrahedron", help="Export a finite four-cluster feedback example")
    add_common_output(hierarchy)
    hierarchy.set_defaults(run=_tetrahedron)
    study = commands.add_parser("study", help="Train one declared graph against an independent synthetic teacher")
    study.add_argument("graph", type=Path)
    study.add_argument("--seed", type=int, default=7)
    study.add_argument("--smoke", action="store_true")
    study.add_argument("--long", action="store_true", help="Use the larger neural training budget")
    add_common_output(study, directory=True)
    study.set_defaults(run=_study)
    return root


def main(argv: list[str] | None = None) -> None:
    root = parser()
    args = root.parse_args(argv)
    torch.set_num_threads(args.threads)
    try:
        args.run(args)
    except (ValueError, FileNotFoundError) as error:
        root.exit(2, f"{root.prog}: {error}\n")


if __name__ == "__main__":
    main()
