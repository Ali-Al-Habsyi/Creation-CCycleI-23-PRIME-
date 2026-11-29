"""Draw edited graph structures, paired effects, and validation trajectories."""

from pathlib import Path
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "report/figures"
STUDY = ROOT / "results/migration"
INK, MUTED = "#172a40", "#536883"
GRID = "#e4ebf4"
METHODS = {"cold": ("From scratch", "#617792"), "strict": ("Unchanged modules", "#764caf"),
           "aligned": ("Channel alignment", "#087d78")}
EDITS = {"expand": "Add nodes", "contract": "Remove nodes", "rewire": "Replace interlinks"}


def read(path):
    return json.loads((STUDY / path).read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(OUTPUT / name, dpi=175, facecolor="white")
    plt.close(fig)


def layout_graph(ax, graph, change):
    total = len(graph["nodes"])
    angles = np.pi / 2 + np.arange(total) * 2 * np.pi / total
    points = {node["id"]: (math.cos(t), math.sin(t)) for node, t in zip(graph["nodes"], angles)}
    created = set(change["created_links"])
    for edge in graph["edges"]:
        src, dst = points[edge["source"]], points[edge["target"]]
        is_new = edge["id"] in created
        ax.add_patch(FancyArrowPatch(src, dst, connectionstyle="arc3,rad=0.12", arrowstyle="-|>",
                                     mutation_scale=7, shrinkA=9, shrinkB=9, linewidth=1 if is_new else .65,
                                     color="#1362ca" if is_new else "#a3b2c8", zorder=1))
    for key, (x, y) in points.items():
        is_new = key in change["created_nodes"]
        ax.scatter(x, y, s=126, color="#1860ce" if is_new else "#e2ebf7", edgecolor="white", linewidth=1.2, zorder=2)
        compact = key.replace("extra", "+")
        ax.text(x, y, compact, ha="center", va="center", color="white" if is_new else INK, fontsize=7, zorder=3)
    ax.set_xlim(-1.23, 1.23)
    ax.set_ylim(-1.24, 1.24)
    ax.set_aspect("equal")
    ax.axis("off")


def topologies(summary):
    chosen = {row["action"]: row for row in summary["runs"] if row["base_nodes"] == 10 and row["seed"] == 101}
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.35), layout="constrained")
    for ax, (key, title) in zip(axes, EDITS.items()):
        case = chosen[key]
        change = case["graph_change"]
        layout_graph(ax, read(f"fits/n10-101/{key}/graph.json"), change)
        ax.set_title(f"{title}\n{change['before_nodes']} → {change['after_nodes']} nodes  ·  {change['before_links']} → {change['after_links']} links",
                     loc="left", fontweight="semibold", fontsize=9)
    save(fig, "15-edited-graphs.png")


def paired_effects(summary):
    workloads = sorted(summary["runs"], key=lambda row: (list(EDITS).index(row["action"]), row["base_nodes"], row["seed"]))
    comparisons = {(row["id"], row["against"]): row for row in summary["comparisons"]}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.55), layout="constrained", sharey=True)
    order = np.arange(len(workloads))
    labels = [f"{EDITS[row['action']]} · {row['base_nodes']} · {row['seed']}" for row in workloads]
    for axis, baseline in zip(axes, ("cold", "strict")):
        group = [comparisons[row["id"], baseline] for row in workloads]
        effects = [row["mean_mse_reduction"] for row in group]
        low, high = np.array([row["interval95"] for row in group]).T
        color = METHODS[baseline][1]
        axis.errorbar(effects, order, xerr=(np.array(effects) - low, high - np.array(effects)),
                      color=color, linestyle="none", marker="o", markersize=4, elinewidth=1, capsize=2)
        axis.set_xscale("log")
        axis.grid(axis="x", color=GRID, linewidth=.7, which="both")
        axis.set_axisbelow(True)
        axis.set_xlabel("Paired reduction in test MSE · log scale")
        axis.set_title(f"Compared with {METHODS[baseline][0].lower()}", loc="left", weight="semibold", fontsize=10)
        axis.set_yticks(order, labels)
    axes[0].invert_yaxis()
    save(fig, "16-paired-migration-gains.png")


def validation():
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.15), sharey=True, layout="constrained")
    for index, (axis, (key, name)) in enumerate(zip(axes, EDITS.items())):
        record = read(f"fits/n10-101/{key}/run.json")
        for method, (label, color) in METHODS.items():
            history = record["methods"][method]["training"]["history"]
            axis.plot([x["step"] for x in history], [x["validation_mse"] for x in history],
                      linewidth=1.3, color=color, label=label)
        axis.axvline(record["training_settings"]["warmup"], color=MUTED, linestyle="--", linewidth=.65)
        axis.set_title(name, loc="left", weight="semibold", fontsize=10)
        axis.set_xlabel("Optimization step")
        axis.set_yscale("log")
        axis.grid(axis="y", color=GRID, linewidth=.7, which="both")
        if index == 0:
            axis.set_ylabel("Validation MSE")
    axes[-1].legend(loc="upper right", fontsize=7, frameon=True)
    save(fig, "17-migration-validation.png")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelcolor": INK,
                        "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbc9db"})
    evidence = read("summary.json")
    topologies(evidence)
    paired_effects(evidence)
    validation()
