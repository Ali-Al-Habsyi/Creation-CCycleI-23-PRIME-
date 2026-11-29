import { $, escape, format, heading, icon, select } from "./ui.mjs?v=4";
import {
  generated,
  createSolver,
  initialState,
  mapState,
  residual,
  TOLERANCE,
} from "./solver.mjs";
import { network, trend } from "./art.mjs?v=4";

const patterns = [
  ["ring", "Custom ring"],
  ["reciprocal", "Custom bidirectional"],
  ["clustered", "Custom clustered"],
  ["star", "Custom star"],
  ["complete", "Custom complete"],
  ["empty", "Custom isolated"],
];
const layoutOptions = [
  ["orbit", "Orbital"],
  ["cluster", "Clustered"],
  ["row", "Sequence"],
];

export function showLab(root, data, route) {
  const presets = Object.entries(data.models).map(([key, model]) => [
    key,
    `${model.name} · ${model.nodes.length} nodes`,
  ]);
  const valid = new Map([...presets, ...patterns]);
  let preset = valid.has(route) ? route : "mixed8",
    count = 8,
    coupling = 0.55,
    amplitude = 0.9,
    layout = "orbit",
    selected = 0;
  let graph,
    solver,
    state,
    errors,
    clamp = null,
    timer = null;
  root.innerHTML =
    heading(
      "Graph lab",
      "Inspect published graph structures or build a custom topology and watch a scalar fixed-point solver converge.",
      `<button class="button outline" id="export-graph">${icon("download")}Export topology</button>`,
    ) +
    `
    <div class="lab-grid">
      <section class="panel" aria-labelledby="topology-heading">
        <div class="panel-head"><div><h2 id="topology-heading">Topology</h2><p id="graph-summary"></p></div><span class="tag" id="graph-source"></span></div>
        <div class="lab-viewport"><canvas class="graph-stage" id="graph-stage" role="img" aria-label="Directed topology. Select any node using the node inspector."></canvas>
        <div class="canvas-caption"><span>Directed links show state flow</span><span id="graph-counts"></span></div></div>
      </section>
      <div class="lab-right">
        <section class="panel" aria-labelledby="solver-heading"><div class="panel-head"><div><h2 id="solver-heading">Solver controls</h2><p>Scalar Picard demonstration</p></div><span class="stat-icon">${icon("sliders")}</span></div>
          <div class="panel-body controls">
            <label class="field">Topology<select id="topology"><optgroup label="Published models">${select(presets, preset)}</optgroup><optgroup label="Configurable topology">${select(patterns, preset)}</optgroup></select></label>
            <div class="control-row"><label class="field">Layout<select id="layout">${select(layoutOptions, layout)}</select></label>
            <label class="field">Node count<select id="custom-count">${select(
              Array.from({ length: 39 }, (_, index) => [
                String(index + 2),
                String(index + 2),
              ]),
              String(count),
            )}</select></label></div>
            <label class="field"><span class="range-head">Coupling <output id="coupling-value"></output></span><input id="coupling" type="range" min="0" max="0.95" step="0.01" value="0.55"></label>
            <label class="field"><span class="range-head">Drive amplitude <output id="drive-value"></output></span><input id="drive" type="range" min="0" max="2" step="0.05" value="0.9"></label>
            <div class="control-actions"><button type="button" class="button primary" id="run-solver"></button><button type="button" class="button outline" id="step-solver">${icon("step")}Step</button><button type="button" class="button outline" id="reset-solver" title="Reset simulation">${icon("reset")}Reset</button></div>
          </div>
        </section>
        <section class="panel"><div class="panel-head"><div><h2>Node inspector</h2><p>Choose a node or click it on the graph.</p></div></div>
          <div class="panel-body controls"><label class="field">Selected node<select id="choose-node"></select></label>
            <label class="check-row"><input type="checkbox" id="clamp-node"> Clamp selected state at 0.75</label>
            <dl class="measure-list" id="node-values"></dl>
          </div>
        </section>
      </div>
    </div>
    <div class="lab-below">
      <section class="panel"><div class="panel-head"><div><h2>Convergence</h2><p>Infinity-norm residual by iteration, log scale</p></div><span class="tag" id="solver-status" role="status"></span></div><div class="panel-body"><canvas class="mini-residual" id="residual" role="img" aria-label="Residual falls with solver iterations"></canvas></div></section>
      <section class="panel"><div class="panel-head"><div><h2>Equilibrium certificate</h2><p>Residual divided by 1 − q</p></div></div><div class="panel-body"><dl class="measure-list" id="certificate"></dl><p class="note below-note">The published topology is reproduced in the viewer. The solver uses deterministic scalar weights and drives for teaching, independently of the fitted PyTorch checkpoints.</p></div></section>
    </div>`;
  const el = (id) => $("#" + id, root);
  let graphPlot, residualPlot;
  function bounds(value) {
    return value / (1 - solver.bound);
  }
  function ended() {
    return bounds(errors.at(-1)) <= TOLERANCE || errors.length > 240;
  }
  function stop() {
    if (timer !== null) {
      clearInterval(timer);
      timer = null;
    }
  }
  function reset() {
    stop();
    solver = createSolver(graph, coupling, amplitude);
    state = initialState(solver, clamp);
    errors = [residual(solver, state, clamp)];
    paint();
  }
  function topology() {
    graph = data.models[preset] ?? generated(preset, count);
    const countControl = el("custom-count");
    countControl.disabled = Boolean(data.models[preset]);
    countControl.value = String(graph.nodes.length);
    el("graph-summary").textContent =
      graph.description ??
      "Interactive topology generated from the selected pattern.";
    el("graph-source").textContent = data.models[preset]
      ? "Published topology"
      : "Custom topology";
    el("graph-counts").textContent =
      `${graph.nodes.length} nodes · ${graph.edges.length} interlinks`;
    selected = 0;
    clamp = null;
    el("clamp-node").checked = false;
    el("choose-node").innerHTML = select(
      graph.nodes.map((item, index) => [String(index), item.id]),
      "0",
    );
    reset();
  }
  const field = (name, value) =>
    `<div><dt>${escape(name)}</dt><dd>${escape(value)}</dd></div>`;
  function paint() {
    el("coupling-value").value = coupling.toFixed(2);
    el("drive-value").value = amplitude.toFixed(2);
    const node = graph.nodes[selected];
    const outbound = graph.edges.filter(
      (edge) => edge.source === node.id,
    ).length;
    el("node-values").innerHTML =
      field("Current state", format(state[selected])) +
      field("Drive", format(solver.drive[selected])) +
      field("Incoming", solver.incoming[selected].length) +
      field("Outgoing", outbound) +
      (data.models[preset]
        ? field(
            "Published dimensions",
            `${node.width} state · ${node.drive} drive`,
          ) + field("Published encoder", node.encoder)
        : "");
    const last = errors.at(-1),
      complete = bounds(last) <= TOLERANCE;
    const status = complete
      ? "Converged"
      : errors.length > 240
        ? "Iteration limit"
        : timer !== null
          ? "Running"
          : "Paused";
    if (el("solver-status").textContent !== status)
      el("solver-status").textContent = status;
    el("solver-status").classList.toggle("green", complete);
    el("certificate").innerHTML =
      field("Iterations", errors.length - 1) +
      field("Contraction q", format(solver.bound)) +
      field("Residual", format(last)) +
      field("Error bound", format(bounds(last)));
    el("run-solver").innerHTML =
      timer !== null ? `${icon("pause")}Pause` : `${icon("play")}Run solver`;
    el("run-solver").disabled = ended();
    el("step-solver").disabled = ended();
    graphPlot?.draw();
    residualPlot?.draw();
  }
  function step() {
    if (!ended()) {
      state = mapState(solver, state, clamp);
      errors.push(residual(solver, state, clamp));
    }
    if (ended()) stop();
    paint();
  }
  function setSelected(index) {
    selected = index;
    el("choose-node").value = String(index);
    if (el("clamp-node").checked) {
      clamp = { node: selected, value: 0.75 };
      reset();
    } else paint();
  }
  el("topology").addEventListener("change", (event) => {
    preset = event.target.value;
    topology();
  });
  el("layout").addEventListener("change", (event) => {
    layout = event.target.value;
    graphPlot.draw();
  });
  el("custom-count").addEventListener("change", (event) => {
    count = Number(event.target.value);
    topology();
  });
  el("coupling").addEventListener("input", (event) => {
    coupling = Number(event.target.value);
    reset();
  });
  el("drive").addEventListener("input", (event) => {
    amplitude = Number(event.target.value);
    reset();
  });
  el("choose-node").addEventListener("change", (event) =>
    setSelected(Number(event.target.value)),
  );
  el("clamp-node").addEventListener("change", (event) => {
    clamp = event.target.checked ? { node: selected, value: 0.75 } : null;
    reset();
  });
  el("step-solver").addEventListener("click", () => {
    stop();
    step();
  });
  el("reset-solver").addEventListener("click", reset);
  el("run-solver").addEventListener("click", () => {
    if (timer !== null) {
      stop();
      paint();
      return;
    }
    timer = setInterval(step, 96);
    step();
  });
  el("graph-stage").addEventListener("click", (event) => {
    const hit = graphPlot.locate(event);
    if (hit >= 0) setSelected(hit);
  });
  el("export-graph").addEventListener("click", () => {
    const contents = { name: preset, nodes: graph.nodes, edges: graph.edges };
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(contents, null, 2) + "\n"], {
        type: "application/json",
      }),
    );
    const download = Object.assign(document.createElement("a"), {
      href: url,
      download: `${preset}-topology.json`,
    });
    download.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  topology();
  graphPlot = network(el("graph-stage"), () => ({
    ...graph,
    layout,
    selected,
    state,
  }));
  residualPlot = trend(el("residual"), () => errors);
  return () => {
    stop();
    graphPlot.close();
    residualPlot.close();
  };
}
