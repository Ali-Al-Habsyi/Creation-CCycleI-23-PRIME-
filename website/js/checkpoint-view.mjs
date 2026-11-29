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
import { network, trend } from "./art.mjs?v=4";
import { compile, solve } from "./checkpoint.mjs";

const groups = {
  benchmark: "Original benchmark",
  "topology-matrix": "Topology matrix",
  tetrahedron: "Four-role tetrahedron",
  migration: "Topology migration",
};
const describe = (id) =>
  id.replace(
    /^(star|dag)(\d+)-/,
    (_, kind, count) => `${kind === "dag" ? "Acyclic" : "Star"} ${count} · `,
  );
const headings = [
  "Node",
  "Drive coordinates",
  "State coordinates",
  "Predicted state",
];
const coordinateText = (entries) =>
  entries.map((x) => (Number.isFinite(x) ? format(x, 7) : "—")).join(", ");

async function resource(url, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok)
    throw new Error(`Research data returned HTTP ${response.status}`);
  return response.json();
}

export function showCheckpoints(root, requested) {
  const scope = new AbortController();
  let sequence = 0;
  let record, program, model, solution, submitted;
  const view = (name) => $("#" + name, root);
  root.innerHTML =
    heading(
      "Checkpoint inference",
      "Run fitted PRIME models in the browser. Use a published drive vector or enter your own, then inspect the predicted node states and convergence certificate.",
      link("#matrix", "Topology results", "button outline", "chart"),
    ) +
    `
    <div class="lab-grid">
      <section class="panel" aria-labelledby="fitted-graph-heading">
        <div class="panel-head"><div><h2 id="fitted-graph-heading">Fitted topology</h2><p id="fitted-graph-description">Loading model catalog…</p></div><span id="fitted-graph-count" class="tag" hidden></span></div>
        <div class="lab-viewport"><canvas class="graph-stage" id="fitted-graph" role="img" aria-label="Selected fitted topology colored by the first predicted state coordinate"></canvas><div class="canvas-caption"><span>Blue ≥ 0 · Violet &lt; 0</span><span>First state coordinate per node</span></div></div>
      </section>
      <div class="lab-right">
        <section class="panel" aria-labelledby="fitted-controls-heading">
          <div class="panel-head"><div><h2 id="fitted-controls-heading">Inference inputs</h2><p>Drive vectors are ordered by node and coordinate.</p></div></div>
          <form class="panel-body controls" id="fitted-controls">
            <label class="field">Fitted checkpoint<select id="fitted-model" disabled></select></label>
            <label class="field">Held-out drive vector<select id="fitted-example" disabled></select></label>
            <label class="field">Drive vector <textarea id="fitted-drive" rows="4" spellcheck="false" autocomplete="off" disabled></textarea></label>
            <div class="control-row">
              <label class="field">Clamp coordinate<select id="fitted-clamp" disabled></select></label>
              <label class="field">Clamp value<input type="number" id="fitted-clamp-value" step="any" value="0.5" disabled></label>
            </div>
            <div class="control-actions"><button type="submit" class="button primary" id="fitted-run" disabled>${icon("play")}Run inference</button><button type="button" class="button outline" id="fitted-save" disabled>${icon("download")}Save JSON</button></div>
            <p id="fitted-status" class="note" role="status">Loading checkpoints…</p>
          </form>
        </section>
        <section class="panel" aria-labelledby="fitted-solver-heading">
          <div class="panel-head"><div><h2 id="fitted-solver-heading">Convergence certificate</h2><p>Infinity-norm residual by iteration, log scale.</p></div></div>
          <div class="panel-body"><dl id="fitted-quality" class="measure-list"></dl><canvas class="mini-residual" id="fitted-residual" role="img" aria-label="Convergence residual by iteration"></canvas></div>
        </section>
      </div>
    </div>
    <section class="panel data-panel"><div class="panel-head"><div><h2>Predicted states</h2><p>Coordinate ranges are zero-based and inclusive.</p></div></div><div class="panel-body" id="fitted-states"><p class="note">Predictions will appear here.</p></div></section>`;
  const chart = network(view("fitted-graph"), () => ({
    nodes: program?.nodes ?? [],
    edges: program?.links ?? [],
    state:
      model && solution
        ? [...model.nodes.values()].map(
            (node) => solution.state[node.stateOffset],
          )
        : [],
  }));
  const curve = trend(view("fitted-residual"), () => solution?.residuals ?? []);
  const clamp = view("fitted-clamp");
  const clampValue = view("fitted-clamp-value");
  const example = view("fitted-example");
  const drive = view("fitted-drive");
  const selector = view("fitted-model");
  const run = view("fitted-run");
  const save = view("fitted-save");

  function status(text) {
    view("fitted-status").textContent = text;
  }
  function field(label, value) {
    return `<div><dt>${escape(label)}</dt><dd>${escape(value)}</dd></div>`;
  }
  function range(offset, width) {
    return width === 1 ? String(offset) : `${offset}–${offset + width - 1}`;
  }
  function update() {
    save.disabled = !solution;
    view("fitted-quality").innerHTML =
      field("Contraction q", model ? format(model.bound, 5) : "—") +
      field("Iterations", solution?.iterations ?? "—") +
      field("Residual", format(solution?.residual)) +
      field("Error bound", format(solution?.errorBound));
    view("fitted-states").innerHTML = model
      ? table(
          headings,
          [...model.nodes.values()].map((node) => [
            node.id,
            range(node.driveOffset, node.drive_width),
            range(node.stateOffset, node.state_width),
            solution
              ? coordinateText(
                  solution.state.slice(
                    node.stateOffset,
                    node.stateOffset + node.state_width,
                  ),
                )
              : "—",
          ]),
        )
      : '<p class="note">Predictions will appear here.</p>';
    chart.draw();
    curve.draw();
  }

  function infer() {
    if (!model) return;
    solution = null;
    submitted = null;
    try {
      const input = JSON.parse(drive.value);
      const clamps = new Map();
      if (clamp.value !== "none") {
        if (!clampValue.value.trim()) throw new Error("Enter a clamp value.");
        clamps.set(Number(clamp.value), Number(clampValue.value));
      }
      solution = solve(model, input, { clamps });
      submitted = {
        checkpoint: record.id,
        drive: input,
        clamps: [...clamps],
        ...solution,
      };
      status(
        `Converged in ${solution.iterations} ${solution.iterations === 1 ? "iteration" : "iterations"}.`,
      );
    } catch (error) {
      status(
        error instanceof SyntaxError
          ? "Enter a JSON array of numeric drive coordinates."
          : error.message,
      );
    }
    update();
  }

  function setExample() {
    if (example.value === "custom") return;
    drive.value = JSON.stringify(record.examples[Number(example.value)]);
    infer();
  }

  async function open(checkpoint) {
    const request = ++sequence;
    model = null;
    program = null;
    solution = null;
    submitted = null;
    run.disabled = true;
    save.disabled = true;
    drive.disabled = true;
    example.disabled = true;
    clamp.disabled = true;
    clampValue.disabled = true;
    view("fitted-graph-count").hidden = true;
    view("fitted-graph-description").textContent = "Loading checkpoint…";
    status("Loading checkpoint…");
    update();
    try {
      const spec = await resource(
        `./data/checkpoints/${encodeURIComponent(checkpoint.program)}`,
        scope.signal,
      );
      if (scope.signal.aborted || sequence !== request) return;
      model = compile(spec);
      program = spec;
      record = checkpoint;
      view("fitted-graph-description").textContent =
        `${groups[record.group]} · seed ${record.seed} · test NRMSE ${format(record.normalized_rmse)}`;
      const sizes = view("fitted-graph-count");
      sizes.textContent = `${record.nodes} nodes · ${record.links} links`;
      sizes.hidden = false;
      example.innerHTML = select(
        [
          ...record.examples.map((_, i) => [String(i), `Scenario ${i + 1}`]),
          ["custom", "Custom drive"],
        ],
        "0",
      );
      clamp.innerHTML = select(
        [
          ["none", "No clamp"],
          ...[...model.nodes.values()].flatMap((node) =>
            Array.from({ length: node.state_width }, (_, i) => [
              String(node.stateOffset + i),
              `${node.id} · state ${i}`,
            ]),
          ),
        ],
        "none",
      );
      run.disabled = false;
      drive.disabled = false;
      example.disabled = false;
      clamp.disabled = false;
      clampValue.disabled = true;
      setExample();
    } catch (error) {
      if (!scope.signal.aborted && sequence === request) status(error.message);
    }
  }

  view("fitted-controls").addEventListener("submit", (event) => {
    event.preventDefault();
    infer();
  });
  example.addEventListener("change", setExample);
  drive.addEventListener("input", () => {
    example.value = "custom";
    save.disabled = true;
    status("Drive edited. Run inference to update the prediction.");
  });
  clamp.addEventListener("change", () => {
    clampValue.disabled = clamp.value === "none";
    save.disabled = true;
    status("Clamp edited. Run inference to update the prediction.");
  });
  clampValue.addEventListener("input", () => {
    save.disabled = true;
    status("Clamp edited. Run inference to update the prediction.");
  });
  save.addEventListener("click", () => {
    if (!submitted) return;
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(submitted, null, 2) + "\n"], {
        type: "application/json",
      }),
    );
    const item = Object.assign(document.createElement("a"), {
      href: url,
      download: `${submitted.checkpoint}-prediction.json`,
    });
    item.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  Promise.all([
    resource("./data/checkpoints/index.json", scope.signal),
    resource("./data/checkpoints/index-migration.json", scope.signal),
  ])
    .then((catalogs) => {
      const checkpoints = catalogs.flatMap((catalog) => catalog.checkpoints);
      if (scope.signal.aborted) return;
      const wanted =
        checkpoints.find((checkpoint) => checkpoint.id === requested) ??
        checkpoints[0];
      selector.innerHTML = Object.entries(groups)
        .map(
          ([id, title]) =>
            `<optgroup label="${title}">${select(
              checkpoints
                .filter((checkpoint) => checkpoint.group === id)
                .map((checkpoint) => [checkpoint.id, describe(checkpoint.id)]),
              wanted.id,
            )}</optgroup>`,
        )
        .join("");
      selector.disabled = false;
      selector.addEventListener("change", () =>
        open(
          checkpoints.find((checkpoint) => checkpoint.id === selector.value),
        ),
      );
      open(wanted);
    })
    .catch((error) => {
      if (!scope.signal.aborted) status(error.message);
    });
  return () => {
    scope.abort();
    chart.close();
    curve.close();
  };
}
