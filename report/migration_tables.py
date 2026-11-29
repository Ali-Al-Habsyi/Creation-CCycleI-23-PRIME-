"""Render the Cycle 23 evidence directly from recorded experiment files."""

from tables import line, matrix, number, read, title


def render():
    summary = read("migration/summary.json")
    verified = read("migration/verified.json")
    portability = read("migration/cross-runtime.json")
    inventory = read("cycle23-inventory.json")
    title("Cycle 23 numerical appendix", 1)
    title("Edited topology results")
    rows = []
    for row in summary["runs"]:
        sizes = row["graph_change"]
        n = f"{sizes['before_nodes']} → {sizes['after_nodes']}"
        e = f"{sizes['before_links']} → {sizes['after_links']}"
        values = [number(row["methods"][key]["final"]["normalized_rmse"], 5) for key in ("cold", "strict", "aligned")]
        low, high = row["aligned_nrmse_interval95"]
        rows.append((row["id"], n, e, *values, f"[{number(low,4)}, {number(high,4)}]"))
    matrix(("Case", "Nodes", "Links", "Cold", "Strict", "Aligned", "Aligned 95% interval"), rows, 1)
    title("Adjusted paired comparisons")
    matrix(("Case", "Control", "Test MSE reduction", "Adjusted p"), [
        (row["id"], row["against"], number(row["mean_mse_reduction"], 5), number(row["p_holm"], 4))
        for row in summary["comparisons"]], 2)
    title("Checkpoint and source verification")
    matrix(("Measure", "Count or maximum"), [
        ("Trainable edited-model values audited after initialization", f"{verified['trainable_scalars']:,}"),
        ("Trainable values in aligned models", f"{verified['aligned_trainable_scalars']:,}"),
        ("Smallest observed absolute movement", number(verified["smallest_absolute_move"])),
        ("Portable edited models", portability["models"]),
        ("JavaScript and PyTorch paired executions", f"{portability['holdout_scenarios']:,}"),
        ("Clamped parity checks", portability["clamped_scenarios"]),
        ("Maximum float64 state difference", number(portability["maximum"]["max_fp64_state_delta"])),
        ("Maximum float64 clamped difference", number(portability["maximum"]["max_clamped_state_delta"])),
    ], 1)
    matrix(("Tracked source language", "Files", "Physical lines"), [
        (name, inventory["source_files_by_language"][name], f"{count:,}")
        for name, count in sorted(inventory["physical_lines_by_language"].items())], 1)
    line(inventory["counting_rule"])


if __name__ == "__main__":
    render()
