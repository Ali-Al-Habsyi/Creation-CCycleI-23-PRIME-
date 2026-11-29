"""Build the report's scientific figures from machine-readable result files."""

from collections.abc import Iterable
from pathlib import Path
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY = "#163652"
BLUE = "#087d9e"
ORANGE = "#b95c22"
GRAY = "#718192"
GREEN = "#537138"
GRID = "#e1e8ef"
PURPLE = "#6f5196"
COLORS = [BLUE, ORANGE, GREEN, PURPLE, GRAY, NAVY]
CONTROL = {
    "crystal": "Crystal", "dense": "Dense MLP", "local": "Drive-only MLP", "ridge": "Global ridge",
    "initial": "Initialization", "mean": "Training mean", "learned": "Tabular Q",
    "follow_hint": "Follow hint", "fixed": "Fixed model", "greedy_fee": "Hint + fee",
    "filter": "Markov filter", "plan": "Belief tree", "filtered_q": "Filtered Q", "deep_q": "Deep Q", "regime_oracle": "Regime reference",
}
CASE = {
    "ring3": "Ring · 3", "complete5": "Complete · 5", "mixed8": "Nested · 8",
    "bidirectional12": "Bidirectional · 12", "sensor6": "Sensor encoders · 6",
    "ring32": "Shared ring · 32",
}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sorted_cases(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda row: (row["data_nodes"], row["seed"]))


def mark(axis, title: str, xlabel: str = "", ylabel: str = "") -> None:
    axis.set_title(title, loc="left", color=NAVY, weight="bold", pad=12)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)


def archive(fig, path: Path) -> None:
    fig.savefig(path, dpi=168, facecolor="white")
    plt.close(fig)


def overview(root: Path, out: Path) -> None:
    cases = sorted_cases(read(root / "benchmark/summary.json")["records"])
    labels = {}
    for row in cases:
        labels.setdefault(row["case"], row["seed"])
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 5.6), layout="constrained")
    for ax, (label, seed) in zip(axes.flat, labels.items()):
        meta = read(root / f"benchmark/runs/{label}-{seed}.json")
        structure = meta["topology"]
        vertices = [v["id"] for v in structure["nodes"]]
        angles = np.linspace(np.pi / 2, 5 * np.pi / 2, len(vertices), endpoint=False)
        positions = {key: (np.cos(t), np.sin(t)) for key, t in zip(vertices, angles)}
        for edge in structure["edges"]:
            u, v = positions[edge["source"]], positions[edge["target"]]
            ax.annotate(
                "", xy=v, xytext=u,
                arrowprops={
                    "arrowstyle": "->", "color": GRAY, "alpha": 0.57,
                    "shrinkA": 6, "shrinkB": 6,
                    "connectionstyle": "arc3,rad=0.10",
                    "lw": 0.8 if len(vertices) < 20 else 0.6,
                },
            )
        ax.scatter(*zip(*positions.values()), c=BLUE, s=39 if len(vertices) < 20 else 17, zorder=3)
        if len(vertices) <= 12:
            for name, (x, y) in positions.items():
                ax.text(x * 1.18, y * 1.18, name, fontsize=7, ha="center", va="center", color=NAVY)
        ax.set_title(f"{CASE[label]}  |  {len(structure['edges'])} links", loc="left", color=NAVY, fontsize=9, weight="bold")
        ax.set_xlim(-1.37, 1.37)
        ax.set_ylim(-1.37, 1.37)
        ax.set_aspect("equal")
        ax.axis("off")
    archive(fig, out / "01-topologies.png")


def accuracy(root: Path, out: Path) -> None:
    rows = sorted_cases(read(root / "benchmark/summary.json")["records"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 5.2), layout="constrained", gridspec_kw={"width_ratios": [1.55, 1]})
    y = np.arange(len(rows))[::-1]
    controls = ("crystal", "dense", "local", "ridge")
    for offset, method, color in zip(np.linspace(-0.23, 0.23, len(controls)), controls, COLORS):
        values = [row["metrics"][method]["normalized_rmse"] for row in rows]
        left.scatter(values, y + offset, label=CONTROL[method], color=color, s=24)
    left.axvline(rows[0]["normalized_rmse_goal"], color=GRAY, alpha=0.8, ls="--", lw=1, label="0.15 target")
    left.set_xscale("log")
    left.set_yticks(y, [f"{CASE[row['case']]} / {row['seed']}" for row in rows], fontsize=8)
    left.grid(axis="x", color=GRID)
    left.legend(fontsize=7, loc="upper right")
    mark(left, "Held-out inference by architecture", "Normalized RMSE (lower is better)")
    for height, row in zip(y, rows):
        comparison = row["paired_mse_reduction"]["dense"]
        point = comparison["mean_mse_reduction"]
        ci = comparison["interval95"]
        right.errorbar(
            point, height, xerr=[[point - ci[0]], [ci[1] - point]],
            color=BLUE if ci[0] > 0 else ORANGE if ci[1] < 0 else GRAY,
            marker="o", capsize=3, lw=1.5, markersize=4,
        )
    right.axvline(0, color=GRAY, ls="--", lw=1)
    right.set_xscale("symlog", linthresh=0.00005)
    right.set_yticks(y, [])
    right.grid(axis="x", color=GRID)
    mark(right, "Paired difference vs dense MLP", "MSE reduction (positive favors Crystal)")
    archive(fig, out / "02-inference.png")


def trajectories_and_parameters(root: Path, out: Path) -> None:
    records = sorted_cases(read(root / "benchmark/summary.json")["records"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 4.25), layout="constrained")
    groups = list(dict.fromkeys(row["case"] for row in records))
    palette = dict(zip(groups, COLORS))
    for row in records:
        label, seed = row["case"], row["seed"]
        fit = read(root / f"benchmark/runs/{label}-{seed}.json")["training"]
        points = fit["history"]
        left.plot(
            [record["step"] for record in points], [record["validation_mse"] for record in points],
            color=palette[label], lw=1.6, ls="-" if seed == 7 else "--",
            label=CASE[label] if seed == 7 else None,
        )
        dx = [entry["rms_delta"] for entry in fit["parameters"]["detail"]]
        size = [entry["rms_final"] for entry in fit["parameters"]["detail"]]
        right.scatter(dx, size, color=palette[label], s=10, alpha=0.42)
    left.axvline(210, color=GRAY, alpha=0.65, ls=":", lw=1)
    left.set_yscale("log")
    left.legend(fontsize=7)
    left.grid(axis="y", color=GRID)
    right.set_xscale("log")
    right.set_yscale("log")
    right.grid(color=GRID, axis="both")
    mark(left, "Warm-up and implicit refinement", "Training updates", "Validation MSE")
    mark(right, "Parameter movement", "RMS displacement from initialization", "Fitted parameter RMS")
    archive(fig, out / "03-training.png")


def stability(root: Path, out: Path) -> None:
    files = sorted((root / "diagnostics").glob("*.json"))
    diag = [(path.stem, read(path)) for path in files]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 4.0), layout="constrained")
    for (label, values), color in zip(diag, COLORS):
        re, im = zip(*values["eigenvalues_real_imag"])
        left.scatter(re, im, color=color, s=22, alpha=0.69, label=label)
        curve = values["walk_expansion"]
        depths = [row["depth"] for row in curve]
        right.plot(depths, [max(1e-16, v["error_l1"]) for v in curve], "-o", ms=3, color=color, label=label)
        right.plot(depths, [max(1e-16, v["bound_l1"]) for v in curve], "--", lw=1, color=color)
    left.axvline(0, color=GRID)
    left.axhline(0, color=GRID)
    left.legend(loc="best", fontsize=7)
    left.set_aspect("equal", adjustable="datalim")
    right.set_yscale("log")
    right.grid(axis="y", color=GRID)
    mark(left, "Local equilibrium spectra", "Real part", "Imaginary part")
    mark(right, "Graph-walk adjoint truncation", "Maximum walk length", "L1 error or certificate (dashes)")
    archive(fig, out / "04-stability.png")


def switching(root: Path, out: Path) -> None:
    results = read(root / "switch/summary.json")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 4), layout="constrained")
    stats = results["held_out_cost"]
    labels = sorted(stats, key=lambda key: stats[key]["mean_cost"], reverse=True)
    values = [stats[key]["mean_cost"] for key in labels]
    left.barh(
        [CONTROL[key] for key in labels], values,
        color=[BLUE if key == "deep_q" else GREEN if key == "filter" else GRAY for key in labels],
    )
    for name, color in (("follow_hint", ORANGE), ("deep_q", BLUE), ("filter", GREEN), ("regime_oracle", GRAY)):
        points = results["example_paths"][name]
        right.step(
            [row["tick"] for row in points], [row["action"] for row in points],
            where="post", label=CONTROL[name], color=color, lw=1.6,
        )
    right.set_yticks(np.arange(len(results["settings"]["regimes"])), labels=results["settings"]["regimes"])
    right.legend(fontsize=7, loc="upper right")
    left.grid(axis="x", color=GRID)
    right.grid(axis="y", color=GRID)
    mark(left, "Architecture switching on 180 streams", "Mean test objective, including switch fee")
    mark(right, "Architectures chosen on one stream", "Tick", "Active graph")
    archive(fig, out / "05-switching.png")


def identification(root: Path, out: Path) -> None:
    entries = read(root / "identification/identification.json")
    fig, axes = plt.subplots(len(entries), 2, figsize=(7.8, 8.25), layout="constrained")
    means = [max(abs(np.asarray(row["true_matrix"])).max(), abs(np.asarray(row["estimated_matrix"])).max())
             for row in entries.values()]
    scale = max(means)
    for (label, row), axis_row in zip(entries.items(), axes):
        for key, description, ax in zip(("true_matrix", "estimated_matrix"), ("Teacher", "Estimate"), axis_row):
            image = ax.imshow(row[key], vmin=-scale, vmax=scale, cmap="RdBu_r", interpolation="none")
            mark(ax, f"{label} · {description}", "Source coordinate", "Receiver coordinate")
            plt.setp(ax.get_xticklabels(), fontsize=7)
            plt.setp(ax.get_yticklabels(), fontsize=7)
    fig.colorbar(image, ax=axes, shrink=0.72, label="Signed weight")
    archive(fig, out / "06-link-recovery.png")


def growth_and_time(root: Path, out: Path) -> None:
    growth = read(root / "growth/summary.json")
    temporal = read(root / "temporal/summary.json")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 4.1), layout="constrained")
    for (kind, row), color in zip(growth["retrained_models"].items(), COLORS):
        points = row["history"]
        left.plot(
            [r["step"] for r in points], [r["validation_mse"] for r in points],
            "-o", ms=3, color=color, label=kind.capitalize(),
        )
    left.legend(fontsize=8)
    left.set_yscale("log")
    plot_colors = dict(zip(("crystal", "ridge_var", "persistence"), COLORS))
    for index, (label, row) in enumerate(temporal.items()):
        for method, accuracy in row["accuracy"].items():
            points = accuracy["mse_by_lead"]
            label_ = f"{method.replace('_', ' ')} / {label}"
            right.plot(
                np.arange(1, len(points) + 1), points, color=plot_colors[method],
                ls="-" if not index else "--", label=label_, lw=1.4,
            )
    right.set_yscale("log")
    right.legend(fontsize=7)
    for ax in (left, right):
        ax.grid(axis="y", color=GRID)
    mark(left, "Validation during growth from 5 to 7 nodes", "Fine-tuning updates", "Validation MSE")
    mark(right, "Recursive forecasts across 14 leads", "Lead", "Held-out MSE")
    archive(fig, out / "07-growth-temporal.png")


def sensing_and_lifting(root: Path, out: Path) -> None:
    sensing = read(root / "sensing/summary.json")
    lift = read(root / "lift/summary.json")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 4.1), layout="constrained")
    names = ("lookahead", "greedy", "stay", "random", "prior")
    locations = np.arange(len(sensing))
    for i, method in enumerate(names):
        values = [row["test"][method]["cost"] for row in sensing.values()]
        left.bar(locations + (i - 2) * 0.15, values, 0.15, color=COLORS[i], label=method.capitalize())
    names_ = ("active", "random", "nearest", "prior")
    for i, method in enumerate(names_):
        error = [row["metrics"][method]["prediction_mse"] for row in lift.values()]
        right.bar(locations + (i - 1.5) * 0.17, error, 0.17, color=COLORS[i], label=method.capitalize())
    left.set_xticks(locations, list(sensing), fontsize=8)
    right.set_xticks(locations, [f"{row['lifted_nodes']} link-nodes" for row in lift.values()], fontsize=8)
    right.set_yscale("log")
    left.legend(fontsize=7)
    right.legend(fontsize=7)
    for ax in (left, right):
        ax.grid(axis="y", color=GRID)
    mark(left, "Observation planning with hidden targets", "Data graph", "Final error with travel cost")
    mark(right, "Prediction on a graph of interlinks", "Second-order data graph", "Hidden-link output MSE")
    archive(fig, out / "08-observation.png")


def robustness(root: Path, out: Path) -> None:
    regions = read(root / "uncertainty/summary.json")
    removed = read(root / "ablation/summary.json")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 4.6), layout="constrained")
    positions = np.arange(len(regions))[::-1]
    for key, offset, color, label in (
        ("matched", 0.13, BLUE, "Matched"), ("expanded_drive_scale", -0.13, ORANGE, "Expanded drives"),
    ):
        points = [row["results"][key]["simultaneous_coverage"] for row in regions.values()]
        lo, hi = zip(*(row["results"][key]["coverage_95_wilson"] for row in regions.values()))
        left.errorbar(
            points, positions + offset, xerr=[np.array(points) - lo, np.array(hi) - points],
            fmt="o", color=color, markersize=4, capsize=2, lw=1, label=label,
        )
    left.axvline(0.9, color=GRAY, linestyle="--", lw=1)
    left.set_yticks(positions, list(regions), fontsize=7)
    left.set_xlim(-0.03, 1.03)
    left.legend(fontsize=7, loc="lower left")
    for j, (name, row) in enumerate(removed.items()):
        intact = row["intact"]["normalized_rmse"]
        ablated = row["all_messages_zeroed"]["normalized_rmse"]
        y = len(removed) - 1 - j
        right.plot([intact, ablated], [y, y], color=GRAY)
        right.scatter(intact, y, color=BLUE, label="Intact" if j == 0 else None, s=33)
        right.scatter(ablated, y, color=ORANGE, label="Messages removed" if j == 0 else None, s=33)
    right.set_yticks(np.arange(len(removed))[::-1], list(removed), fontsize=7)
    right.set_xscale("log")
    right.legend(fontsize=7)
    for ax in (left, right):
        ax.grid(axis="x", color=GRID)
    mark(left, "Joint conformal coverage", "Fraction of episodes covered")
    mark(right, "Interlink removal with weights held fixed", "Normalized RMSE")
    archive(fig, out / "09-robustness.png")


def architecture_search(root: Path, out: Path) -> None:
    assembly = read(root / "assembly/summary.json")
    routes = read(root / "routes/summary.json")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 4.25), layout="constrained")
    for sizes, report in assembly.items():
        family = {}
        for rung in report["rungs"]:
            for candidate in rung["candidates"]:
                family.setdefault(candidate["name"], []).append((rung["rung"], candidate["objective"]))
        color = BLUE if sizes == "5" else ORANGE
        for candidate, series in family.items():
            xx, yy = zip(*series)
            winner = candidate == report["winner"]
            left.plot(
                xx, yy, "-o", ms=4, color=color, alpha=1.0 if winner else 0.28,
                label=f"{sizes} nodes · selected {candidate}" if winner else None,
            )
    left.set_yscale("log")
    left.set_xticks([1, 2, 3])
    left.legend(fontsize=7)
    columns = []
    for family, scores in routes.items():
        for row in scores["inquiries"]:
            if row["available"]:
                relative = row["test_mse"] / row["train_mean_mse"]
                label = f"{scores['nodes']} · {row['source']}→{row['target']}"
                columns.append((label, relative, len(row["chosen"]["edges"])))
    for index, (label, ratio, hops) in enumerate(columns):
        right.barh(index, ratio, color=COLORS[(hops - 1) % len(COLORS)])
    right.axvline(1, color=GRAY, ls="--", lw=1)
    right.set_yticks(np.arange(len(columns)), [row[0] for row in columns], fontsize=7)
    right.invert_yaxis()
    left.grid(axis="y", color=GRID)
    right.grid(axis="x", color=GRID)
    mark(left, "Validation-based architecture allocation", "Training rung", "Penalized validation objective")
    mark(right, "Validation-selected cross-domain routes", "Held-out MSE relative to training mean")
    archive(fig, out / "10-selection.png")


def packing(root: Path, out: Path) -> None:
    records = read(root / "packing/summary.json")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.3, 3.85), layout="constrained")
    labels = list(records)
    x = np.arange(len(labels))
    for dx, key, name, color in (
        (-0.17, "median_seconds_explicit", "Explicit links", BLUE),
        (0.17, "median_seconds_packed", "Packed links", ORANGE),
    ):
        y = [row[key] * 1000 for row in records.values()]
        left.bar(x + dx, y, 0.33, label=name, color=color)
    for key, color in (("max_prediction_error", BLUE), ("max_gradient_error", ORANGE)):
        y = [max(1e-15, row["equivalence"][key]) for row in records.values()]
        right.plot(x, y, "o-", color=color, label=key.replace("_", " ").capitalize())
    right.set_yscale("log")
    for ax in (left, right):
        ax.set_xticks(x, labels, fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(axis="y", color=GRID)
    mark(left, "Runtime on batches of 32 drives", "Graph", "Median milliseconds for three batches")
    mark(right, "Paired backend agreement", "Graph", "Maximum absolute difference")
    archive(fig, out / "11-execution.png")


def conditioning(root: Path, out: Path) -> None:
    data = read(root / "observations/summary.json")
    protocols = (
        ("sparse_precise", "Sparse exact measurements"),
        ("mixed_noise", "Noisy measurements"),
        ("expanded_drive", "Noisy measurements with expanded drives"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.35), layout="constrained", sharex=True)
    targets = np.arange(len(data))
    rendering = (("conditional", "Residual conditioning", BLUE, -0.20),
                 ("bias_corrected", "Calibration bias only", GREEN, 0.0),
                 ("clamped", "Rigid clamping", ORANGE, 0.20))
    for ax, (protocol, title) in zip(axes, protocols):
        for method, label, color, offset in rendering:
            rows = [value["results"][protocol]["mse"] for value in data.values()]
            relative = [row[method] / row["unconditioned"] for row in rows]
            ax.scatter(relative, targets + offset, s=25, label=label, color=color, zorder=3)
        ax.axvline(1, color=GRAY, linewidth=1, linestyle="--")
        ax.set_yticks(targets, list(data))
        ax.set_xlim(0.76, 1.20)
        ax.grid(axis="x", color=GRID)
        mark(ax, title, "Relative hidden-state MSE")
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.23), ncols=3, frameon=False)
    archive(fig, out / "12-conditioning.png")


PLOTS = (
    overview, accuracy, trajectories_and_parameters, stability, switching, identification,
    growth_and_time, sensing_and_lifting, robustness, architecture_search, packing, conditioning,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("report/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
        "text.color": NAVY, "axes.edgecolor": GRAY,
    })
    for build in PLOTS:
        build(args.results, args.output)


if __name__ == "__main__":
    main()
