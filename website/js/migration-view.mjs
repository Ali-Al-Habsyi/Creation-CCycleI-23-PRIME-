import {
  $,
  escape,
  format,
  heading,
  icon,
  link,
  select,
  table,
} from "./ui.mjs?v=4";

const names = {
  actions: {
    expand: "Add nodes",
    contract: "Remove nodes",
    rewire: "Replace interlinks",
  },
  methods: {
    cold: "From scratch",
    strict: "Unchanged modules",
    aligned: "Channel alignment",
  },
};
const methods = Object.keys(names.methods);

export function showMigration(root) {
  const controller = new AbortController();
  root.innerHTML =
    heading(
      "Topology migration",
      "Compare how fitted graphs adapt when data nodes are added or removed, or when interlinks are replaced.",
      `<a class="button outline" href="./data/migration-errors.csv" download>${icon("download")}Scenario errors CSV</a>`,
    ) +
    `
    <section class="panel" aria-labelledby="migration-case-title">
      <div class="panel-head"><div><h2 id="migration-case-title">Matched-budget experiment</h2><p>Three initialization methods learn from the same observations.</p></div></div>
      <div class="panel-body controls">
        <div class="benchmark-controls">
          <label class="field">Edit type<select id="migration-action" disabled></select></label>
          <label class="field">Starting data nodes<select id="migration-size" disabled></select></label>
          <label class="field">Fit seed<select id="migration-seed" disabled></select></label>
        </div>
        <p id="migration-summary" class="note" role="status">Loading migration results…</p>
        <div id="migration-plot"></div>
        <div id="migration-details"></div>
      </div>
    </section>
    <section class="panel data-panel" aria-labelledby="migration-all-title"><div class="panel-head"><div><h2 id="migration-all-title">All edited graphs</h2><p>Final NRMSE on independent held-out synthetic scenarios.</p></div></div><div class="panel-body" id="migration-all"></div></section>`;
  const get = (id) => $("#migration-" + id, root);
  const about = get("summary");
  fetch("./data/migration.json", { signal: controller.signal })
    .then(async (response) => {
      if (!response.ok)
        throw new Error(`Migration data returned HTTP ${response.status}`);
      return response.json();
    })
    .then(({ runs, comparisons }) => {
      if (controller.signal.aborted) return;
      const controls = {
        action: Object.entries(names.actions),
        size: [...new Set(runs.map((row) => row.base_nodes))].map((n) => [
          String(n),
          String(n),
        ]),
        seed: [...new Set(runs.map((row) => row.seed))].map((n) => [
          String(n),
          String(n),
        ]),
      };
      get("all").innerHTML = table(
        ["Edit", "From → to", "Seed", ...Object.values(names.methods)],
        runs.map((row) => [
          names.actions[row.action],
          `${row.base_nodes} → ${row.graph_change.after_nodes}`,
          row.seed,
          ...methods.map((method) =>
            format(row.methods[method].final.normalized_rmse, 5),
          ),
        ]),
      );
      Object.entries(controls).forEach(([key, choices]) => {
        const control = get(key);
        control.innerHTML = select(choices, choices[0][0]);
        control.disabled = false;
        control.addEventListener("change", update);
      });
      function update() {
        const match = runs.find(
          (row) =>
            row.action === get("action").value &&
            row.base_nodes === Number(get("size").value) &&
            row.seed === Number(get("seed").value),
        );
        const edit = match.graph_change;
        about.textContent = `${edit.before_nodes} → ${edit.after_nodes} nodes · ${edit.before_links} → ${edit.after_links} links · ${match.sizes.test} test scenarios`;
        const scores = methods.map(
          (method) => match.methods[method].final.normalized_rmse,
        );
        const ceiling = Math.max(...scores) * 1.04;
        get("plot").innerHTML =
          `<h3>Final held-out NRMSE</h3><ul class="migration-bars">${methods
            .map(
              (method, i) => `
          <li class="migration-score ${method}"><span>${escape(names.methods[method])}</span><span class="score-track" aria-hidden="true"><span style="width:${((scores[i] * 100) / ceiling).toFixed(2)}%"></span></span><strong class="mono">${format(scores[i], 5)}</strong></li>`,
            )
            .join("")}</ul>`;
        const confidence = match.aligned_nrmse_interval95
          .map((value) => format(value, 5))
          .join("–");
        const effects = comparisons.filter((row) => row.id === match.id);
        const rows = methods.map((method) => {
          const trial = match.methods[method];
          return [
            names.methods[method],
            format(trial.initial.normalized_rmse, 5),
            format(trial.final.normalized_rmse, 5),
            trial.transfer?.copied_tensors.length ?? 0,
            trial.transfer?.partial_readouts.reduce(
              (total, readout) => total + readout.retained_columns.length,
              0,
            ) ?? 0,
          ];
        });
        get("details").innerHTML = `
          <p class="note below-note">Aligned 95% bootstrap interval ${escape(confidence)}. Holm-adjusted p-values ${effects.map((row) => `${escape(names.methods[row.against])} ${format(row.p_holm, 6)}`).join(" · ")}.</p>
          <div class="migration-table">${table(["Method", "Initial NRMSE", "Final NRMSE", "Whole tensors", "Aligned columns"], rows)}</div>
          <div class="dialog-actions">${methods.map((method) => link(`#checkpoints/${match.id}--${method}`, names.methods[method], `button ${method === "aligned" ? "primary" : "outline"}`, "play")).join("")}</div>`;
      }
      update();
    })
    .catch((error) => {
      if (!controller.signal.aborted) about.textContent = error.message;
    });
  return () => controller.abort();
}
