import {
  $,
  $$,
  escape,
  format,
  heading,
  icon,
  link,
  metrics,
  select,
  table,
} from "./ui.mjs?v=4";
import {
  benchmarkChart,
  METRICS,
  SERIES,
  TARGET_COLOR,
  trend,
} from "./art.mjs?v=4";
import { groupBy } from "./solver.mjs";

export const names = {
  ring3: "Ring",
  complete5: "Complete",
  sensor6: "Sensors",
  mixed8: "Nested",
  bidirectional12: "Bi-dir.",
  ring32: "Shared ring",
};
export const benchmarkKey = (key, target = false) =>
  target
    ? `<span class="key"><i class="key-line" style="--key:${TARGET_COLOR}"></i>Target 0.15</span>`
    : `<span class="key"><i class="key-dot" style="--key:${SERIES[key][1]}"></i>${SERIES[key][0]}</span>`;
export const keyField = (items, id, caption = "") =>
  `<select id="${id}" class="select${caption ? "" : " compact"}" aria-label="${caption || "Seed filter"}">${items}</select>`;
export const chartFrame = (id, large = false) =>
  `<div class="chart-wrap"><canvas id="${id}" class="chart${large ? " large" : ""}" role="img" aria-label="Grouped bar chart of benchmark test errors. Exact results are available in the benchmark table."></canvas><div id="${id}-tip" class="chart-tip" role="tooltip" hidden></div></div>`;

export function showBenchmark(
  root,
  data,
  showDialog,
  base,
  { extended = false } = {},
) {
  const caseNames = Object.keys(data.models).filter((key) =>
    data.benchmark.some((row) => row.case === key),
  );
  const seeds = [...new Set(data.benchmark.map((row) => row.seed))];
  const filename = extended ? "topology-errors.csv" : "scenario-errors.csv";
  const allMethods = ["crystal", "dense", "ridge", "local", "initial", "mean"];
  const methods = new Set(allMethods.slice(0, 4));
  let metric = "normalized_rmse",
    seed = "all",
    family = "all",
    sorted = "nodes",
    asc = true;
  const colors = Object.fromEntries(
    allMethods.map((key) => [key, SERIES[key][1]]),
  );
  const rows = () =>
    data.benchmark.filter(
      (row) =>
        (seed === "all" || row.seed === Number(seed)) &&
        (family === "all" || row.case === family),
    );
  root.innerHTML =
    heading(
      extended ? "Topology matrix" : "Benchmarks",
      extended
        ? "Compare independent star and acyclic fits at 7, 13, and 21 data nodes."
        : "Filter published synthetic holdout results by architecture, seed, method, and error metric.",
      `<a class="button outline" href="./data/${filename}" download>${icon("download")}Scenario errors CSV</a>`,
    ) +
    `
    <section class="panel chart-panel">
      <div class="panel-head"><div><h2>Inference error by architecture</h2><p>Bars are means over selected seeds. Dots mark individual runs.</p></div><span class="tag">Synthetic holdout</span></div>
      <div class="panel-body">
        <div class="benchmark-controls">
          <label class="field">Metric${keyField(select(Object.entries(METRICS), metric), "metric", "Benchmark metric")}</label>
          <label class="field">Seed${keyField(
            select(
              [
                ["all", "All seeds"],
                ...seeds.map((value) => [String(value), `Seed ${value}`]),
              ],
              seed,
            ),
            "seed",
            "Benchmark seed",
          )}</label>
          <label class="field">Architecture${keyField(select([["all", "All architectures"], ...caseNames.map((id) => [id, data.models[id].name])], family), "family", "Benchmark architecture")}</label>
        </div>${chartFrame("result-chart", true)}
        <div class="legend" id="method-legend">${allMethods.map((key) => `<button type="button" data-method="${key}" aria-pressed="${methods.has(key)}"><i class="key-dot" style="--key:${colors[key]}"></i>${SERIES[key][0]}</button>`).join("")}<span id="metric-goal">${benchmarkKey("", true)}</span></div>
        <div class="bench-summary"><span id="shown-runs" role="status"></span><span id="lead-control"></span></div>
      </div>
    </section>
    <section class="panel data-panel"><div class="panel-head"><div><h2>Run-level results</h2><p>Select an architecture to inspect its validation curve and paired comparisons.</p></div></div><div class="panel-body" id="benchmark-table"></div></section>
    <p class="note below-note">Each of the ${data.benchmark.length} runs used ${data.benchmark[0].metrics.crystal.samples} held-out scenarios. NRMSE divides the model RMSE by the RMSE of the training-mean predictor. The 0.15 target applies to this suite.</p>`;
  const chart = benchmarkChart(
    $("#result-chart", root),
    $("#result-chart-tip", root),
    () => ({
      groups: groupBy(rows(), (row) => row.case),
      methods: allMethods.filter((key) => methods.has(key)),
      metric,
      target: metric === "normalized_rmse" ? 0.15 : null,
      names: (key) => names[key] ?? data.models[key].name,
    }),
  );
  const compare = {
    case: (a, b) =>
      data.models[a.case].name.localeCompare(data.models[b.case].name),
    seed: (a, b) => a.seed - b.seed,
    nodes: (a, b) => a.data_nodes - b.data_nodes,
    edges: (a, b) => a.edges - b.edges,
  };
  function updateTable() {
    const filtered = rows();
    const visible = allMethods.filter((key) => methods.has(key));
    const columns = [
      ["case", "Architecture"],
      ["seed", "Seed"],
      ["nodes", "Nodes"],
      ["edges", "Links"],
      ...visible.map((key) => [key, SERIES[key][0]]),
    ];
    const sort =
      compare[sorted] ??
      ((a, b) => a.metrics[sorted][metric] - b.metrics[sorted][metric]);
    const order = filtered.sort((a, b) => (asc ? 1 : -1) * sort(a, b));
    $("#benchmark-table", root).innerHTML =
      `<div class="table-scroll" tabindex="0" role="region" aria-label="Sortable run-level scores"><table><thead><tr>${columns.map(([key, title]) => `<th scope="col"${key === sorted ? ` aria-sort="${asc ? "ascending" : "descending"}"` : ""}><button class="table-sort" data-sort="${key}">${escape(title)}${key === sorted ? (asc ? " ↑" : " ↓") : ""}</button></th>`).join("")}</tr></thead><tbody>${order.map((row) => `<tr><td><button class="table-action" data-run="${row.case}:${row.seed}">${escape(data.models[row.case].name)}</button></td><td>${row.seed}</td><td>${row.data_nodes}</td><td>${row.edges}</td>${visible.map((key) => `<td class="mono ${key === "crystal" ? "cell-prime" : ""}">${format(row.metrics[key][metric], 6)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
    $("#shown-runs", root).innerHTML =
      `<strong>${order.length}</strong> of ${data.benchmark.length} runs`;
    $("#lead-control", root).textContent =
      metric === "normalized_rmse"
        ? "Lower NRMSE is better. The dashed line marks the 0.15 target."
        : `Lower ${METRICS[metric]} is better.`;
    $("#metric-goal", root).hidden = metric !== "normalized_rmse";
  }
  const refresh = () => {
    updateTable();
    chart.draw();
  };
  for (const [id, change] of Object.entries({
    metric: (v) => (metric = v),
    seed: (v) => (seed = v),
    family: (v) => (family = v),
  }))
    $("#" + id, root).addEventListener("change", (event) => {
      change(event.target.value);
      refresh();
    });
  $("#method-legend", root).addEventListener("click", (event) => {
    const button = event.target.closest("[data-method]");
    if (!button) return;
    const key = button.dataset.method;
    if (methods.has(key) && methods.size === 1) return;
    if (methods.has(key)) methods.delete(key);
    else methods.add(key);
    button.setAttribute("aria-pressed", methods.has(key));
    if (!methods.has(sorted) && !compare[sorted]) {
      sorted = "nodes";
      asc = true;
    }
    refresh();
  });
  $("#benchmark-table", root).addEventListener("click", (event) => {
    const column = event.target.closest("[data-sort]");
    const run = event.target.closest("[data-run]");
    if (column) {
      const key = column.dataset.sort;
      asc = sorted === key ? !asc : true;
      sorted = key;
      updateTable();
      $(`[data-sort="${key}"]`, root)?.focus();
    }
    if (run) {
      const [id, seed] = run.dataset.run.split(":");
      showRun(
        data,
        data.benchmark.find((row) => row.case === id && row.seed === +seed),
        showDialog,
        base,
        extended,
      );
    }
  });
  refresh();
  return () => chart.close();
}

function showRun(data, row, showDialog, base, extended) {
  const model = data.models[row.case];
  const found = data.verification.nrmse.find(
    (entry) => entry.case === row.case && entry.seed === row.seed,
  );
  const comparisons = data.verification.tests.filter(
    (entry) => entry.case === row.case && entry.seed === row.seed,
  );
  showDialog(
    `<span class="tag">Seed ${row.seed} · ${row.metrics.crystal.samples} scenarios</span>
    <h2 id="detail-title">${escape(model.name)}</h2><p>${escape(model.description)}</p>
    ${metrics([
      ["Test NRMSE", row.metrics.crystal.normalized_rmse],
      ["95% interval", found.nrmse_bootstrap95.map((v) => format(v)).join("–")],
      [
        "Trainable scalars moved",
        `${row.params.changed_scalars} / ${row.params.scalars}`,
      ],
      ["Contraction bound", row.contraction_bound],
    ])}
    <h3>Validation loss over training</h3><canvas class="chart" id="train-curve" role="img" aria-label="Validation mean squared error over training, log scale"></canvas>
    ${table(
      ["Method", "NRMSE", "RMSE", "MAE"],
      Object.entries(row.metrics).map(([method, r]) => [
        SERIES[method][0],
        r.normalized_rmse,
        r.rmse,
        r.mae,
      ]),
    )}
    ${table(
      ["Paired comparison", "MSE gain", "Holm-adjusted p"],
      comparisons.map((t) => [SERIES[t.against][0], t.mse_reduction, t.p_holm]),
    )}
    <div class="dialog-actions">${link(`#checkpoints/${row.case}-${row.seed}`, "Run fitted checkpoint", "button outline", "network")}${link(`${base}/blob/${extended ? "main/results/topology-matrix" : `${data.revision}/results/benchmark`}/runs/${row.case}-${row.seed}.json`, "Run record", "button outline", "external")}</div>`,
    (dialog) =>
      trend($("#train-curve", dialog), () =>
        row.history.map((entry) => entry.validation_mse),
      ).close,
  );
}
