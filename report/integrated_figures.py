"""Render the integrated experiment figures from frozen numerical records."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report/figures"
INK, MUTED = "#172a40", "#546880"
TEAL, BLUE, VIOLET, AMBER = "#027b7c", "#245ada", "#764caf", "#bd6627"
GRID = "#e2eaf4"


def evidence(relative):
    return json.loads((ROOT / "results" / relative).read_text(encoding="utf-8"))


def plot_defaults():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#bbc9db", "figure.facecolor": "white",
    })


def write(fig, name):
    fig.savefig(OUT / name, dpi=176, facecolor="white")
    plt.close(fig)


def adjacency(axis, case, label):
    graph = evidence(f"topology-matrix/runs/{case}-47.json")["topology"]
    index = {node["id"]: i for i, node in enumerate(graph["nodes"])}
    size = len(index)
    matrix = np.zeros((size, size))
    for arc in graph["edges"]:
        matrix[index[arc["target"]], index[arc["source"]]] = 1
    axis.imshow(matrix, cmap="PuBu", vmin=0, vmax=1, interpolation="nearest")
    axis.set_title(label, loc="left", fontweight="bold", fontsize=10)
    axis.set_xticks((0, 6, 12), ("1", "7", "13"))
    axis.set_yticks((0, 6, 12), ("1", "7", "13"))
    axis.set_xlabel("Sending node")
    axis.set_ylabel("Receiving node")


def topology_matrix():
    design = evidence("topology-matrix/summary.json")["records"]
    fig = plt.figure(figsize=(10.1, 4.55), layout="constrained")
    layout = fig.add_gridspec(2, 4, width_ratios=(1, 1, 1.35, 1.35))
    adjacency(fig.add_subplot(layout[0, :2]), "star13", "Star interlinks · 24")
    adjacency(fig.add_subplot(layout[1, :2]), "dag13", "Acyclic interlinks · 23")
    axes = [fig.add_subplot(layout[:, slot]) for slot in (2, 3)]
    methods = (("crystal", "PRIME", BLUE), ("local", "Local", AMBER),
               ("ridge", "Ridge", TEAL), ("dense", "Dense MLP", VIOLET))
    for position, (axis, pattern, title) in enumerate(zip(axes, ("star", "dag"), ("Star graphs", "Acyclic graphs"))):
        axis.set_ylim(0, .245)
        axis.grid(axis="y", color=GRID, linewidth=.7)
        axis.set_axisbelow(True)
        axis.axhline(.15, color=MUTED, linestyle="--", linewidth=1)
        axis.set_title(title, loc="left", fontweight="bold", fontsize=10)
        axis.set_xticks((7, 13, 21))
        axis.set_xlabel("Data nodes")
        if position == 0:
            axis.set_ylabel("Held-out NRMSE")
        for method, label, color in methods:
            rows = [row for row in design if row["pattern"] == pattern]
            counts = sorted({row["data_nodes"] for row in rows})
            by_count = {
                n: [row["metrics"][method]["normalized_rmse"] for row in rows if row["data_nodes"] == n]
                for n in counts
            }
            axis.plot(counts, [np.mean(by_count[n]) for n in counts], color=color, linewidth=1.7, label=label)
            for n in counts:
                marker = "o" if method == "crystal" else "s"
                axis.scatter([n - .16, n + .16], by_count[n], color=color, s=15, marker=marker, zorder=3)
        axis.legend(loc="lower right", frameon=True, framealpha=.9, fontsize=7)
    write(fig, "13-topology-matrix.png")


def cross_runtime():
    audit = evidence("cross-runtime/summary.json")["records"]
    verification = evidence("integrated-verification.json")["checkpoints"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    families = {"benchmark": ("Original suite", BLUE, "o"), "topology-matrix": ("Topology matrix", TEAL, "s"),
                "tetrahedron": ("Tetrahedron", VIOLET, "D")}
    for key, (label, color, marker) in families.items():
        rows = [entry for entry in audit if entry["group"] == key]
        left.scatter([r["nodes"] for r in rows], [r["max_fp64_state_delta"] for r in rows],
                     s=35, color=color, marker=marker, label=label, edgecolor="white", linewidth=.5, zorder=3)
        left.scatter([r["nodes"] for r in rows], [r["max_fp32_state_delta"] for r in rows],
                     s=30, facecolor="none", edgecolor=color, marker=marker, linewidth=.8, zorder=3)
        if key != "tetrahedron":
            fits = [entry for entry in verification if entry["suite"] == key]
            right.scatter([r["nodes"] for r in fits], [r["min_parameter_delta"] for r in fits],
                          s=35, color=color, marker=marker, edgecolor="white", linewidth=.5, zorder=3)
    left.axhline(3e-12, color=MUTED, linestyle="--", linewidth=.8)
    left.text(.04, .09, "Filled · float64 reference\nOutline · recorded float32 solver", transform=left.transAxes, fontsize=8, color=MUTED)
    right.axhline(1e-8, color=MUTED, linestyle="--", linewidth=.8)
    for axis, title in ((left, "JavaScript and PyTorch differences"), (right, "Smallest learned parameter change")):
        axis.set_yscale("log")
        axis.set_title(title, loc="left", fontsize=10, fontweight="bold")
        axis.grid(axis="y", color=GRID, linewidth=.7)
        axis.set_xlabel("Data nodes")
        axis.set_axisbelow(True)
    left.set_ylabel("Largest absolute state difference")
    right.set_ylabel("Minimum absolute displacement in fit")
    right.set_ylim(bottom=5e-9)
    left.legend(loc="upper right", fontsize=7, frameon=True, framealpha=.9)
    write(fig, "14-cross-runtime.png")


if __name__ == "__main__":
    plot_defaults()
    topology_matrix()
    cross_runtime()
