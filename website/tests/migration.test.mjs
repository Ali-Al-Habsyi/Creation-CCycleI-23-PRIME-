import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { compile, solve } from "../js/checkpoint.mjs";

const data = new URL("../data/", import.meta.url);
const read = (file) => JSON.parse(readFileSync(new URL(file, data), "utf8"));

test("migration evidence, held-out score table, and all exported treatments agree", () => {
  const { runs, comparisons } = read("migration.json");
  const { audit, checkpoints } = read("checkpoints/index-migration.json");
  assert.equal(runs.length, 12);
  assert.equal(comparisons.length, runs.length * 2);
  assert.equal(audit.distinct_case_scenarios, runs.length * 320);
  assert.equal(checkpoints.length, runs.length * 3);
  const byCase = new Map(runs.map((item) => [item.id, item]));
  for (const row of checkpoints) {
    const record = byCase.get(row.case);
    assert.equal(row.nodes, record.graph_change.after_nodes);
    assert.equal(row.links, record.graph_change.after_links);
    assert.equal(
      row.recorded_fp32_nrmse,
      record.methods[row.method].final.normalized_rmse,
    );
    const bytes = readFileSync(new URL(`checkpoints/${row.program}`, data));
    assert.equal(createHash("sha256").update(bytes).digest("hex"), row.sha256);
    const model = compile(JSON.parse(bytes));
    assert.ok(solve(model, row.examples[0]).errorBound <= 1e-8);
  }
});
