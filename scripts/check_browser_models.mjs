// Compare the shared client engine with Python on complete regenerated holdouts.
import { readFileSync } from "node:fs";
import {
  applyMap,
  compile,
  prepare,
  solve,
} from "../website/js/checkpoint.mjs";

const program = JSON.parse(readFileSync(process.argv[2], "utf8"));
const packets = JSON.parse(readFileSync(0, "utf8"));
const model = compile(program);
const worst = (vector, reference) =>
  vector.reduce((peak, v, i) => Math.max(peak, Math.abs(v - reference[i])), 0);
const squared = (vector, known) =>
  vector.reduce((total, v, i) => total + (v - known[i]) ** 2, 0);

const records = packets.drives.map((drive, row) => {
  const result = solve(model, drive, { tolerance: packets.tolerance });
  const map = applyMap(model, packets.probes[row], prepare(model, drive));
  return {
    scenario: row,
    max_fp64_state_delta: worst(result.state, packets.reference[row]),
    max_fp32_state_delta: worst(result.state, packets.production[row]),
    max_one_step_delta: worst(map, packets.map_expected[row]),
    mse: squared(result.state, packets.targets[row]) / result.state.length,
    baseline_mse:
      squared(packets.training_mean, packets.targets[row]) /
      result.state.length,
    error_bound: result.errorBound,
    iterations: result.iterations,
  };
});

const conditioned = packets.clamps.map(({ drive, values, reference }) => {
  const result = solve(model, drive, {
    tolerance: packets.tolerance,
    clamps: new Map(values),
  });
  return worst(result.state, reference);
});
process.stdout.write(
  JSON.stringify({
    records,
    conditioned,
    q: model.bound,
    engine: process.version,
  }),
);
