import { readFileSync, existsSync } from "node:fs";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  generated,
  createSolver,
  initialState,
  mapState,
  residual,
  TOLERANCE,
} from "../js/solver.mjs";
import { studyCards, proposals } from "../js/studies.mjs";

const root = new URL("../", import.meta.url);
const files = (path) => readFileSync(new URL(path, root));
const data = JSON.parse(files("data/research.json"));

test("published suite, topology endpoints, and observed parameter counts reconcile", () => {
  const { benchmark: runs, audit, verification, models } = data;
  assert.equal(runs.length, audit.primary_runs);
  assert.equal(
    runs.reduce((sum, run) => sum + run.metrics.crystal.samples, 0),
    audit.paired_holdout_scenarios,
  );
  assert.equal(
    runs.reduce((sum, run) => sum + run.params.changed_scalars, 0),
    audit.raw_changed,
  );
  assert.equal(verification.tests.length, 3 * runs.length);
  assert.equal(
    new Set(runs.map((run) => `${run.case}:${run.seed}`)).size,
    runs.length,
  );
  for (const run of runs) {
    assert.equal(models[run.case].nodes.length, run.data_nodes);
    assert.equal(models[run.case].edges.length, run.edges);
    assert.ok(run.metrics.crystal.normalized_rmse < 0.15);
    assert.ok(
      run.history.every((step) => Number.isFinite(step.validation_mse)),
    );
  }
  for (const model of Object.values(models)) {
    const ids = new Set(model.nodes.map((node) => node.id));
    assert.ok(
      model.edges.every((edge) => ids.has(edge.source) && ids.has(edge.target)),
    );
  }
});

test("matching published scenario CSV accompanies the chart data", () => {
  const lines = files("data/scenario-errors.csv")
    .toString()
    .trim()
    .split(/\r?\n/);
  assert.ok(lines[0].startsWith("case,seed,scenario,crystal,"));
  assert.equal(lines.length - 1, data.audit.paired_holdout_scenarios);
  const counts = new Map();
  for (const line of lines.slice(1)) {
    const [caseName, seed, ...values] = line.split(",");
    const key = `${caseName}:${seed}`;
    assert.ok(values.every((x) => Number.isFinite(Number(x))));
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  for (const run of data.benchmark)
    assert.equal(
      counts.get(`${run.case}:${run.seed}`),
      run.metrics.crystal.samples,
    );
});

test("all uploaded study panels render complete tables and point at packaged figures", () => {
  const studies = studyCards(data.studies);
  assert.equal(studies.length, Object.keys(data.studies).length);
  assert.equal(new Set(studies.map((study) => study.id)).size, studies.length);
  for (const study of studies) {
    assert.ok(existsSync(new URL(`assets/figures/${study.figure}`, root)));
    assert.ok(study.rows.length, study.id);
    assert.ok(
      study.rows.every((row) => row.length === study.columns.length),
      study.id,
    );
    assert.ok(
      study.rows
        .flat()
        .every((val) => typeof val === "string" || Number.isFinite(val)),
      study.id,
    );
    assert.ok(!study.impact.includes("NaN"), study.id);
  }
  assert.equal(
    data.inventory.proposal_pdfs.length,
    Object.keys(proposals).length,
  );
  assert.ok(
    data.inventory.proposal_pdfs.every((record) =>
      Object.hasOwn(proposals, record.path),
    ),
  );
  const report = files("assets/prime-report.pdf");
  assert.equal(report.subarray(0, 5).toString(), "%PDF-");
  const checksum = createHash("sha256").update(report).digest("hex");
  assert.equal(checksum, data.audit.report.sha256);
});

test("graph generators honor requested sizes and avoid duplicate links", () => {
  for (const count of [2, 3, 11, 19, 40]) {
    for (const [name, expected] of [
      ["ring", count],
      ["reciprocal", count === 2 ? 2 : 2 * count],
      ["star", 2 * (count - 1)],
      ["complete", count * (count - 1)],
      ["empty", 0],
    ]) {
      const graph = generated(name, count);
      assert.equal(graph.nodes.length, count);
      assert.equal(graph.edges.length, expected);
      assert.equal(
        new Set(graph.edges.map((edge) => edge.id)).size,
        graph.edges.length,
      );
    }
    assert.equal(generated("clustered", count).nodes.length, count);
  }
});

test("scalar Picard solver reaches a residual certificate with and without clamps", () => {
  const graphs = [
    ...Object.values(data.models),
    ...["ring", "complete", "empty", "star", "clustered"].map((mode) =>
      generated(mode, 17),
    ),
  ];
  for (const graph of graphs) {
    for (const coupling of [0, 0.55, 0.95]) {
      const solver = createSolver(graph, coupling, 0.9);
      assert.ok(solver.bound < 1);
      for (const clamp of [null, { node: 0, value: 0.75 }]) {
        let state = initialState(solver, clamp);
        for (
          let index = 0;
          index < 240 &&
          residual(solver, state, clamp) / (1 - solver.bound) > TOLERANCE;
          index++
        )
          state = mapState(solver, state, clamp);
        assert.ok(
          residual(solver, state, clamp) / (1 - solver.bound) <= TOLERANCE,
        );
        if (clamp) assert.equal(state[clamp.node], clamp.value);
      }
    }
  }
});
