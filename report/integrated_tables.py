"""Generate the integrated statistical and portability appendices."""

from tables import line, matrix, number, read, title


def topology():
    title("New topology matrix", 2)
    summary = read("topology-matrix/summary.json")
    family = read("integrated-verification.json")["statistics"]
    intervals = {(r["case"], r["seed"]): r["nrmse_bootstrap95"] for r in family["nrmse"]}
    probabilities = {(r["case"], r["seed"]): r["p_holm"] for r in family["tests"] if r["against"] == "dense"}
    rows = []
    for fit in summary["records"]:
        key = fit["case"], fit["seed"]
        low, high = intervals[key]
        metrics = fit["metrics"]
        rows.append((fit["case"], fit["seed"], fit["edges"], number(metrics["crystal"]["normalized_rmse"], 4),
                     f"[{number(low,4)}, {number(high,4)}]", number(metrics["dense"]["normalized_rmse"], 4),
                     number(probabilities[key], 4)))
    matrix(("Fit", "Seed", "Links", "PRIME", "95% interval", "Dense MLP", "Adjusted p"), rows, 1)
    line("Intervals bootstrap paired scenarios within each fit. One-sided sign-flip tests adjust across 72 comparisons from both benchmark suites.")


def cross_runtime():
    title("PyTorch and JavaScript check by checkpoint", 2)
    evidence = read("cross-runtime/summary.json")
    totals = evidence["maximum"]
    matrix(("Comparison", "Largest absolute difference"), [
        ("Final state, PyTorch float64", number(totals["max_fp64_state_delta"])),
        ("Final state, PyTorch float32", number(totals["max_fp32_state_delta"])),
        ("One map evaluation, float64", number(totals["max_one_step_delta"])),
        ("Conditioned state, float64", number(totals["max_clamped_state_delta"])),
    ], 1)
    matrix(("Checkpoint", "Nodes", "Test NRMSE", "Max float64 delta", "Max steps"), [
        (row["id"], row["nodes"], number(row["normalized_rmse"], 4),
         number(row["max_fp64_state_delta"]), row["max_iterations"])
        for row in evidence["records"]
    ], 1)
    line("The float64 run used a stopping certificate of 10⁻¹². The production float32 solver stopped at its published tolerance of 10⁻⁵.")


def source():
    title("Integrated source inventory", 2)
    result = read("integration-inventory.json")
    matrix(("Implementation source", "Files", "Physical lines"), [
        (key, result["source_files_by_language"][key], f"{count:,}")
        for key, count in sorted(result["physical_lines_by_language"].items())
    ], 1)
    line(result["counting_rule"])


if __name__ == "__main__":
    title("Integration appendix", 1)
    for render in (topology, cross_runtime, source):
        render()
