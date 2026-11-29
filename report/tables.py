"""Generate the report's numeric tables and source inventory without transcription."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import csv
import json

ROOT = Path("results")
METHOD = {
    "crystal": "Crystal", "ridge": "Ridge", "dense": "Dense", "local": "Local", "mean": "Mean",
    "learned": "Tabular Q", "follow_hint": "Hint", "fixed": "Fixed graph", "greedy_fee": "Hint plus fee",
    "filter": "Bayesian filter", "plan": "Belief tree", "filtered_q": "Filtered tabular Q",
    "deep_q": "Deep Q", "regime_oracle": "Regime reference",
}


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def title(text, level=2):
    print("#" * level + f" {text}\n")


def line(text):
    print(text + "\n")


def number(value, digits=5):
    if value is None:
        return "—"
    return f"{value:.{digits}g}".replace("-", "−")


def percent(value):
    return f"{value * 100:.1f}%"


def matrix(headers, rows, first_numeric):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" if pos < first_numeric else "---:" for pos in range(len(headers))) + " |")
    for values in rows:
        print("| " + " | ".join(str(value) for value in values) + " |")
    print()


def baseline_rows():
    return sorted(read("benchmark/summary.json")["records"], key=lambda row: (row["data_nodes"], row["seed"]))


def inference():
    title("Held-out inference and learned parameters")
    comparison = []
    cert = read("benchmark/verification.json")
    intervals = {(r["case"], r["seed"]): r["nrmse_bootstrap95"] for r in cert["nrmse"]}
    for row in baseline_rows():
        key, seed = row["case"], row["seed"]
        interval = intervals[key, seed]
        learned = row["params"]
        comparison.append((
            key, seed, row["data_nodes"], row["edges"], *(number(row["metrics"][m]["normalized_rmse"], 4)
                                                         for m in ("crystal", "local", "ridge", "dense")),
            f"{learned['changed_scalars']}/{learned['scalars']}",
        ))
    matrix(
        ("Graph", "Seed", "Nodes", "Links", "Crystal", "Local", "Ridge", "Dense", "Moved"),
        comparison, 1,
    )
    line("The test set has 320 paired scenarios per row. NRMSE is the model RMSE divided by the training-mean baseline RMSE. Moved counts trainable scalars with absolute displacement above 10⁻⁸.")
    confidence = []
    for row in baseline_rows():
        key, seed = row["case"], row["seed"]
        low, high = intervals[key, seed]
        fit = read(f"benchmark/runs/{key}-{seed}.json")["training"]
        entry = min(item["min_abs_delta"] for item in fit["parameters"]["detail"])
        q = row["metrics"]["crystal"]
        confidence.append((
            key, seed, number(q["rmse"]), f"[{number(low,4)}, {number(high,4)}]",
            row["selected_validation_step"], number(entry, 3), row["effective_weights"]["changed_scalars"],
        ))
    matrix(("Graph", "Seed", "RMSE", "NRMSE interval", "Selected step", "Smallest move", "Effective moved"), confidence, 1)
    line("The translated, switched, and expanded graph experiments use their own evaluation protocols. They are reported separately from the primary suite.")


def comparisons():
    title("Paired randomization and conformal checks")
    verify = read("benchmark/verification.json")
    grouped = defaultdict(dict)
    for row in verify["tests"]:
        grouped[row["case"], row["seed"]][row["against"]] = row
    result = []
    for (key, seed), controls in sorted(grouped.items()):
        effect = controls["dense"]["mse_reduction"]
        formatted = [number(controls[c]["p_holm"], 4) for c in ("local", "ridge", "dense")]
        result.append((key, seed, number(effect), *formatted))
    matrix(("Graph", "Seed", "Dense MSE gap", "Local adjusted p", "Ridge adjusted p", "Dense adjusted p"), result, 1)
    line("The one-sided tests compare paired squared errors under exchangeability. Positive MSE gap favors Crystal. Holm jointly adjusts the 36 p-values. Bootstrap intervals elsewhere are descriptive and unadjusted.")

    ratios = read("uncertainty/summary.json")
    result = []
    for key, row in ratios.items():
        nominal, shift = (row["results"][name] for name in ("matched", "expanded_drive_scale"))
        result.append((
            key, percent(nominal["simultaneous_coverage"]), percent(shift["simultaneous_coverage"]),
            number(nominal["mean_full_width"]), number(shift["point_error"]["normalized_rmse"]),
        ))
    matrix(("Graph and seed", "Matched coverage", "Shifted coverage", "Mean width", "Shifted NRMSE"), result, 1)


    observations = read("observations/summary.json")
    rows = []
    for key, row in observations.items():
        for scenario, result in row["results"].items():
            mse = result["mse"]
            ratio = mse["conditional"] / mse["unconditioned"]
            rows.append((key, scenario.replace("_", " "), percent(result["visible_fraction"]),
                         number(mse["clamped"]), number(mse["conditional"]),
                         percent(1 - ratio), percent(result["nominal_gaussian_95_marginal_coverage"])))
    matrix(("Checkpoint", "Condition", "Visible", "Clamp MSE", "Conditioned MSE", "MSE gain", "Coverage"), rows, 2)
    line("MSE gain is relative to the unconditioned model on missing coordinates. Coverage is marginal over missing coordinates.")


def dynamics():
    title("Adaptive, edited, and temporal graphs")
    switch = read("switch/summary.json")
    comparisons = [
        (METHOD[name], number(scores["mean_cost"]), number(scores["mean_switches"], 4))
        for name, scores in switch["held_out_cost"].items()
    ]
    matrix(("Policy", "Test objective", "Mean switches"), comparisons, 1)
    line("Regime reference receives the hidden regime. The other controllers see a noisy hint or a belief inferred from the hint history.")
    grown = read("growth/summary.json")
    rows = [
        (name, number(result["initial"]["normalized_rmse"]), number(result["after_training"]["normalized_rmse"]),
         len(result["transferred"]["copied_tensors"]) if result["transferred"] else 0)
        for name, result in grown["retrained_models"].items()
    ]
    matrix(("Growth initialization", "Initial NRMSE", "Final NRMSE", "Copied tensors"), rows, 1)
    timeline = read("temporal/summary.json")
    temporal = []
    for name, row in timeline.items():
        for method, value in row["accuracy"].items():
            temporal.append((
                name, method.replace("_", " "), row["lead_steps"],
                number(value["mse"]), number(value["mse_by_lead"][-1]), number(value["normalized_rmse"]),
            ))
    matrix(("Graph", "Temporal model", "Leads", "Overall MSE", "Last-lead MSE", "NRMSE"), temporal, 2)


def inquiry():
    title("Finite observations and interlink recovery")
    sensing = read("sensing/summary.json")
    names = ("lookahead", "greedy", "random", "stay", "prior")
    rows = [
        (label, *(number(row["test"][key]["cost"]) for key in names))
        for label, row in sensing.items()
    ]
    matrix(("Graph", "Lookahead", "Greedy", "Random", "Stationary", "Prior"), rows, 1)
    line("The sensing objective is final target MSE plus movement fees. Target-node measurements are withheld from every policy.")

    raised = read("lift/summary.json")
    rows = []
    for name, example in raised.items():
        values = example["metrics"]
        rows.append((
            example["original_nodes"], example["lifted_nodes"], example["lifted_links"],
            *(number(values[method]["prediction_mse"]) for method in ("active", "random", "nearest", "prior")),
        ))
    matrix(("Base nodes", "Link nodes", "Higher links", "Active", "Random", "Nearest", "Prior"), rows, 0)
    line("The lifted-graph table scores outputs of the hidden interlink on test drives rather than the measured proxy coefficients.")

    reconstruction = read("identification/identification.json")
    listed = []
    for label, info in reconstruction.items():
        measured = info["test_selected"]
        listed.append((
            label, number(info["selected_alpha"]), number(measured["normalized_rmse"]),
            number(measured["absolute_weight_rmse"]), number(measured["edge_recovery_at_0_03"]["f1"], 4),
        ))
    matrix(("Graph", "Penalty", "State NRMSE", "Interlink RMSE", "Support F1"), listed, 1)


def implementation():
    title("Diagnostics, resource use and interlink removal")
    matrix(
        ("Graph", "Global q", "Local radius", "Gradient max error", "Samples per root"),
        [
            (path.stem, number(output["certified_global_bound"]), number(output["local_spectral_radius"]),
             number(output["gradient_check"]["max_central_difference_error"]),
             output["sampled_walk"]["draws_per_coordinate"])
            for path in sorted((ROOT / "diagnostics").glob("*.json"))
            for output in [json.loads(path.read_text(encoding="utf-8"))]
        ],
        1,
    )
    timings = read("packing/summary.json")
    matrix(
        ("Graph", "Links", "Explicit ms", "Packed ms", "Max prediction delta", "Max gradient delta"),
        [
            (label, row["interlinks"], number(row["median_seconds_explicit"] * 1000),
             number(row["median_seconds_packed"] * 1000), number(row["equivalence"]["max_prediction_error"]),
             number(row["equivalence"]["max_gradient_error"]))
            for label, row in timings.items()
        ],
        1,
    )
    ablations = read("ablation/summary.json")
    matrix(
        ("Graph and seed", "Intact NRMSE", "All interlinks ablated", "Individually tested"),
        [
            (label, number(row["intact"]["normalized_rmse"]), number(row["all_messages_zeroed"]["normalized_rmse"]),
             len(row["individual"]))
            for label, row in ablations.items()
        ],
        1,
    )


def provenance():
    title("Local episode pipeline and source inventory")
    study = read("local-episodes/summary.json")
    splits = study["alignment"]["partitions"]
    matrix(("Partition", "Episodes", "Aligned rows"),
           ((name, len(value["groups"]), value["rows"]) for name, value in splits.items()), 1)
    complete = study["conditioning"]
    compared = ("unconditioned", "conditional")
    matrix(("State estimator", "Hidden MSE"),
           ((key, number(complete[f"hidden_mse_{key}"])) for key in compared), 1)
    interval = complete["paired_episode_gain"]["interval95"]
    line(f"The paired episode-level bootstrap interval for reduction in hidden-coordinate MSE is "
         f"[{number(interval[0])}, {number(interval[1])}].")
    matrix(("Label set", "All-coordinate NRMSE", "Samples"), (
        (label, number(study[key]["normalized_rmse"]), study[key]["samples"])
        for label, key in (("Episode-split measured states", "alignment_test"),
                           ("Independent clean holdout", "independent_inputs_only"))
    ), 1)

    totals = read("source-inventory.json")
    matrix(("Python source", "Files", "Physical lines", "Nonblank lines"), (
        (group, record["files"], record["physical_lines"], record["nonblank_lines"])
        for group, record in totals["categories"].items()
    ), 1)
    line(f"The inventory covers {totals['python_files']} Python files and "
         f"{totals['python_physical_lines']:,} physical lines. Runtime packages under src/ account for "
         f"{totals['runtime_python_physical_lines']:,} physical lines. Supporting libraries, tests, runnable "
         "examples, and report and experiment tools are included in the total. Markdown, TeX, shell scripts, "
         "figures, PDFs, and generated data are excluded.")
    matrix(("Original proposal", "Pages", "File size, bytes"), (
        (record["path"].replace("_", " "), record["pages"], f"{record['bytes']:,}")
        for record in totals["proposal_pdfs"]
    ), 1)


def main():
    global ROOT
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    args = parser.parse_args()
    ROOT = args.results
    print("# Numerical appendix\n")
    line("Tables use the tracked machine-readable results. Model comparisons use the same test rows within each experiment.")
    for render in (inference, comparisons, dynamics, inquiry, implementation, provenance):
        render()


if __name__ == "__main__":
    main()
