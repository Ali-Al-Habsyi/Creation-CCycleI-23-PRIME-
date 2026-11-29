import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { compile, prepare, applyMap, solve } from "../js/checkpoint.mjs";

const bank = new URL("../data/checkpoints/", import.meta.url);
const catalog = JSON.parse(readFileSync(new URL("index.json", bank), "utf8"));

function readModel(record) {
  const evidence = readFileSync(new URL(record.program, bank));
  const actual = createHash("sha256").update(evidence).digest("hex");
  assert.equal(actual, record.sha256);
  return JSON.parse(evidence);
}

test("all 25 fitted checkpoints load and converge on published vectors", () => {
  assert.equal(catalog.checkpoints.length, catalog.audit.models);
  assert.equal(catalog.audit.holdout_scenarios, 8000);
  const sensors = new Set();
  for (const item of catalog.checkpoints) {
    const program = readModel(item);
    const model = compile(program);
    assert.equal(model.bound, item.bound);
    assert.equal(model.nodes.size, item.nodes);
    assert.equal(model.links.size, item.links);
    for (const node of program.nodes) sensors.add(node.encoder.kind);
    for (const drive of item.examples) {
      const result = solve(model, drive);
      assert.ok(
        result.state.every(
          (value) => Number.isFinite(value) && Math.abs(value) <= 1,
        ),
      );
      assert.ok(result.errorBound <= 1e-8);
      const coordinate = result.state.length - 1;
      const clamped = solve(model, drive, {
        clamps: new Map([[coordinate, 0.625]]),
      });
      assert.equal(clamped.state[coordinate], 0.625);
      assert.ok(clamped.errorBound <= 1e-8);
    }
  }
  assert.deepEqual(
    sensors,
    new Set(["linear", "mlp", "attention", "conv", "gru"]),
  );
});

test("declared row bounds and measurement validity are enforced", () => {
  const item = catalog.checkpoints[0];
  const formula = readModel(item);
  assert.throws(() => compile({ ...formula, bound: 1 }), /bound/);
  assert.throws(() => compile({ ...formula, drive_width: 1 }), /dimensions/);
  const model = compile(formula);
  assert.throws(() => solve(model, [1]), /finite drive coordinates/);
  assert.throws(
    () => solve(model, item.examples[0], { clamps: new Map([[-1, 0.5]]) }),
    /clamp/,
  );
  assert.throws(
    () => solve(model, item.examples[0], { tolerance: 0 }),
    /stopping rule/,
  );
});

test("an isolated affine node has a known one-update equilibrium", () => {
  const program = {
    format: 1,
    name: "isolated",
    bound: 0,
    state_width: 1,
    drive_width: 1,
    links: [],
    blocks: {},
    nodes: [
      {
        id: "a",
        drive_width: 1,
        state_width: 1,
        encoder: { kind: "linear", affine: { weight: [[2]], bias: [-0.4] } },
      },
    ],
  };
  const model = compile(program);
  const result = solve(model, [0.7]);
  assert.equal(result.iterations, 1);
  assert.equal(result.residual, 0);
  assert.ok(Math.abs(result.state[0] - Math.tanh(1)) < 1e-15);
  assert.deepEqual(applyMap(model, [42], prepare(model, [0.7])), result.state);
});
