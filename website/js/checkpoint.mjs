// The browser and the Node audit share this finite, floating-point inference engine.
const positiveInt = (value) => Number.isSafeInteger(value) && value > 0;
const finite = (values) =>
  Array.isArray(values) && values.every(Number.isFinite);
const sigmoid = (value) => 1 / (1 + Math.exp(-value));
const tanh = (vector) => vector.map(Math.tanh);

function require(condition, explanation) {
  if (!condition) throw new TypeError(explanation);
}

function dot(a, b) {
  return a.reduce((sum, value, index) => sum + value * b[index], 0);
}

function softmax(logits) {
  const maximum = Math.max(...logits);
  const exponential = logits.map((value) => Math.exp(value - maximum));
  const total = exponential.reduce((sum, value) => sum + value, 0);
  return exponential.map((value) => value / total);
}

function affine(definition, inputs) {
  const { weight, bias } = definition;
  require(Array.isArray(weight) &&
    weight.length > 0 &&
    weight.every(
      (row) => finite(row) && row.length === inputs,
    ), "Invalid affine weight matrix");
  require(bias === null ||
    (finite(bias) && bias.length === weight.length), "Invalid affine bias");
  return {
    width: weight.length,
    bound: Math.max(
      ...weight.map((row) => row.reduce((total, x) => total + Math.abs(x), 0)),
    ),
    evaluate: (x) => weight.map((row, i) => dot(row, x) + (bias?.[i] ?? 0)),
  };
}

function activation(kind, weight) {
  const softsign = (x) => x / (1 + Math.abs(x));
  switch (kind) {
    case "identity":
      return (x) => x;
    case "tanh":
      return Math.tanh;
    case "relu":
      return (x) => Math.max(0, x);
    case "softsign":
      return softsign;
    case "blend":
      require(Number.isFinite(weight) &&
        weight >= 0 &&
        weight <= 1, "Invalid activation mix");
      return (x) => weight * Math.tanh(x) + (1 - weight) * softsign(x);
    default:
      throw new TypeError(`Unsupported activation ${kind}`);
  }
}

function compose(definition, incoming) {
  let width = incoming;
  let bound = 1;
  const layers = definition.map((description) => {
    const linear = affine(description, width);
    const activate = activation(description.activation, description.blend);
    width = linear.width;
    bound *= linear.bound;
    return (x) => linear.evaluate(x).map(activate);
  });
  return {
    width,
    bound,
    evaluate: (x) => layers.reduce((value, layer) => layer(value), x),
  };
}

function mix(values, coefficients) {
  return values[0].map((_, i) =>
    values.reduce((total, value, j) => total + value[i] * coefficients[j], 0),
  );
}

function treeFor(branch, links, driveWidth, target) {
  let evaluate, width, bound;
  if (branch.edge !== undefined) {
    const interlink = links.get(branch.edge);
    require(interlink?.target ===
      target, "Tree references an unknown or different receiver's interlink");
    ({ width, bound } = interlink.stack);
    evaluate = (messages) => messages.get(branch.edge);
  } else {
    require(Array.isArray(branch.children) &&
      branch.children.length > 0, "Empty aggregation tree");
    const children = branch.children.map((child) =>
      treeFor(child, links, driveWidth, target),
    );
    const first = children[0];
    width = first.width;
    bound = Math.max(...children.map((child) => child.bound));
    if (children.length === 1) {
      evaluate = first.evaluate;
    } else if (branch.merge === "concat") {
      width = children.reduce((total, child) => total + child.width, 0);
      evaluate = (messages, drive) =>
        children.flatMap((child) => child.evaluate(messages, drive));
    } else {
      require(children.every(
        (child) => child.width === width,
      ), "Aggregation widths disagree");
      let weights;
      switch (branch.merge) {
        case "sum":
          bound = children.reduce((sum, child) => sum + child.bound, 0);
          weights = () => children.map(() => 1);
          break;
        case "mean":
          weights = () => children.map(() => 1 / children.length);
          break;
        case "gated":
          require(finite(branch.weights) &&
            branch.weights.length === children.length &&
            branch.weights.every(
              (value) => value >= 0,
            ), "Invalid coefficients for gated aggregation");
          bound *= branch.weights.reduce((sum, value) => sum + value, 0);
          weights = () => branch.weights;
          break;
        case "attention": {
          const attention = affine(branch.attention, driveWidth);
          require(attention.width ===
            children.length, "Attention width must match child count");
          weights = (drive) => softmax(attention.evaluate(drive));
          break;
        }
        default:
          throw new TypeError(`Unsupported aggregation ${branch.merge}`);
      }
      evaluate = (messages, drive) =>
        mix(
          children.map((child) => child.evaluate(messages, drive)),
          weights(drive),
        );
    }
  }
  const projection = compose(branch.project ?? [], width);
  return {
    width: projection.width,
    bound: bound * projection.bound,
    evaluate: (values, drive) => projection.evaluate(evaluate(values, drive)),
  };
}

function sequence(drive, channels, steps) {
  return Array.from({ length: steps }, (_, i) =>
    drive.slice(i * channels, (i + 1) * channels),
  );
}

function convolution(encoder) {
  const { kernel, bias, steps, channels } = encoder;
  require(Array.isArray(kernel) &&
    kernel.length > 0 &&
    finite(bias) &&
    bias.length === kernel.length &&
    kernel.every(
      (slice) =>
        slice.length === channels &&
        slice.every((v) => finite(v) && v.length === 3),
    ), "Invalid temporal convolution");
  const output = affine(encoder.output, kernel.length * steps);
  return {
    width: output.width,
    evaluate(drive) {
      const result = kernel.flatMap((filter, outputIndex) =>
        Array.from({ length: steps }, (_, t) => {
          let sum = bias[outputIndex];
          for (let ch = 0; ch < channels; ch++) {
            for (let tap = 0; tap < 3; tap++) {
              const time = t + tap - 1;
              if (time >= 0 && time < steps)
                sum += filter[ch][tap] * drive[time * channels + ch];
            }
          }
          return Math.tanh(sum);
        }),
      );
      return output.evaluate(result);
    },
  };
}

function recurrent(encoder) {
  const input = affine(encoder.pass, encoder.channels);
  const width = input.width / 3;
  require(positiveInt(width), "Expected reset, update and new gates");
  const recurring = affine(encoder.recur, width);
  require(input.width === recurring.width, "GRU gate sizes disagree");
  const output = affine(encoder.output, width);
  return {
    width: output.width,
    evaluate(drive) {
      let memory = new Array(width).fill(0);
      for (const frame of sequence(drive, encoder.channels, encoder.steps)) {
        const driveGates = input.evaluate(frame);
        const memoryGates = recurring.evaluate(memory);
        memory = memory.map((state, i) => {
          const reset = sigmoid(driveGates[i] + memoryGates[i]);
          const update = sigmoid(
            driveGates[width + i] + memoryGates[width + i],
          );
          const candidate = Math.tanh(
            driveGates[2 * width + i] + reset * memoryGates[2 * width + i],
          );
          return candidate + update * (state - candidate);
        });
      }
      return output.evaluate(memory);
    },
  };
}

function selfAttention(encoder) {
  const embedding = affine(encoder.embed, encoder.channels);
  const hidden = embedding.width;
  const query = affine(encoder.query, hidden);
  const key = affine(encoder.key, hidden);
  const value = affine(encoder.value, hidden);
  const output = affine(encoder.output, 2 * hidden);
  require(query.width === key.width &&
    value.width === hidden &&
    encoder.positions.length === encoder.steps &&
    encoder.positions.every(
      (pos) => finite(pos) && pos.length === hidden,
    ), "Invalid temporal attention dimensions");
  return {
    width: output.width,
    evaluate(drive) {
      const frames = sequence(drive, encoder.channels, encoder.steps).map(
        (frame, t) =>
          embedding
            .evaluate(frame)
            .map((coordinate, i) =>
              Math.tanh(coordinate + encoder.positions[t][i]),
            ),
      );
      const recent = frames.at(-1);
      const q = query.evaluate(recent);
      const scores = frames.map(
        (frame) => dot(q, key.evaluate(frame)) / Math.sqrt(hidden),
      );
      const context = mix(frames.map(value.evaluate), softmax(scores));
      return output.evaluate(recent.concat(context));
    },
  };
}

function compileSensor(encoder, driveWidth) {
  if (encoder.kind === "linear") return affine(encoder.affine, driveWidth);
  if (encoder.kind === "mlp") {
    const input = affine(encoder.input, driveWidth);
    const output = affine(encoder.output, input.width);
    return {
      width: output.width,
      evaluate: (drive) => output.evaluate(tanh(input.evaluate(drive))),
    };
  }
  require(positiveInt(encoder.channels) &&
    positiveInt(encoder.steps) &&
    encoder.channels * encoder.steps ===
      driveWidth, "Invalid temporal drive shape");
  if (encoder.kind === "conv") return convolution(encoder);
  if (encoder.kind === "gru") return recurrent(encoder);
  if (encoder.kind === "attention") return selfAttention(encoder);
  throw new TypeError(`Unsupported sensor encoder ${encoder.kind}`);
}

export function compile(program) {
  require(program.format === 1 &&
    Array.isArray(program.nodes) &&
    program.nodes.length > 0 &&
    Number.isFinite(program.bound) &&
    program.bound >= 0 &&
    program.bound < 1, "Unsupported program or contraction bound");
  let driveWidth = 0;
  let stateWidth = 0;
  const nodes = new Map();
  for (const spec of program.nodes) {
    require(typeof spec.id === "string" &&
      spec.id.length > 0 &&
      !nodes.has(spec.id) &&
      positiveInt(spec.drive_width) &&
      positiveInt(spec.state_width), "Invalid or repeated node");
    const encoder = compileSensor(spec.encoder, spec.drive_width);
    require(encoder.width ===
      spec.state_width, "Encoder and state widths disagree");
    nodes.set(spec.id, {
      ...spec,
      encoder,
      driveOffset: driveWidth,
      stateOffset: stateWidth,
    });
    driveWidth += spec.drive_width;
    stateWidth += spec.state_width;
  }
  require(driveWidth === program.drive_width &&
    stateWidth === program.state_width, "Program dimensions disagree");
  const links = new Map();
  const shared = new Map();
  for (const link of program.links) {
    const source = nodes.get(link.source);
    require(source !== undefined &&
      nodes.has(link.target) &&
      !links.has(link.id) &&
      Object.hasOwn(program.blocks, link.block) &&
      Array.isArray(program.blocks[link.block]) &&
      program.blocks[link.block].length >
        0, "Invalid interlink or missing block");
    if (!shared.has(link.block))
      shared.set(link.block, {
        inputs: source.state_width,
        stack: compose(program.blocks[link.block], source.state_width),
      });
    const { inputs, stack } = shared.get(link.block);
    require(inputs ===
      source.state_width, "Shared interlink input widths disagree");
    links.set(link.id, { source, target: link.target, stack });
  }
  let measuredBound = 0;
  for (const node of nodes.values()) {
    if (!node.tree) continue;
    node.merge = treeFor(node.tree, links, node.drive_width, node.id);
    node.feedback = compose(node.integrator, node.merge.width);
    require(node.feedback.width ===
      node.state_width, "Feedback and state widths disagree");
    measuredBound = Math.max(
      measuredBound,
      node.merge.bound * node.feedback.bound,
    );
  }
  const bound = Math.max(measuredBound, program.bound);
  require(bound < 1, "Instructions do not certify a contraction");
  return { name: program.name, driveWidth, stateWidth, bound, nodes, links };
}

export function prepare(model, drive) {
  require(finite(drive) &&
    drive.length ===
      model.driveWidth, `Enter ${model.driveWidth} finite drive coordinates in node order`);
  return [...model.nodes.values()].map((node) => {
    const local = drive.slice(
      node.driveOffset,
      node.driveOffset + node.drive_width,
    );
    return { node, local, encoded: node.encoder.evaluate(local) };
  });
}

export function applyMap(model, state, preparation, clamps = new Map()) {
  const messages = new Map();
  for (const [name, interlink] of model.links) {
    const { stateOffset, state_width } = interlink.source;
    messages.set(
      name,
      interlink.stack.evaluate(
        state.slice(stateOffset, stateOffset + state_width),
      ),
    );
  }
  const target = [];
  for (const { node, local, encoded } of preparation) {
    const feedback = node.merge
      ? node.feedback.evaluate(node.merge.evaluate(messages, local))
      : null;
    encoded.forEach((value, i) =>
      target.push(
        clamps.get(node.stateOffset + i) ??
          Math.tanh(value + (feedback?.[i] ?? 0)),
      ),
    );
  }
  return target;
}

export function solve(model, drive, options = {}) {
  const { tolerance = 1e-8, maxIterations = 180, clamps = new Map() } = options;
  require(Number.isFinite(tolerance) &&
    tolerance > 0 &&
    positiveInt(maxIterations), "Invalid solver stopping rule");
  for (const [coordinate, value] of clamps)
    require(Number.isSafeInteger(coordinate) &&
      coordinate >= 0 &&
      coordinate < model.stateWidth &&
      Number.isFinite(value), "Invalid clamp coordinate or value");
  const preparation = prepare(model, drive);
  let state = Array.from(
    { length: model.stateWidth },
    (_, i) => clamps.get(i) ?? 0,
  );
  const residuals = [];
  for (let iteration = 0; iteration <= maxIterations; iteration++) {
    const next = applyMap(model, state, preparation, clamps);
    const residual = next.reduce(
      (maximum, value, i) => Math.max(maximum, Math.abs(value - state[i])),
      0,
    );
    require(Number.isFinite(
      residual,
    ), "The drive produced a nonfinite equilibrium residual");
    const errorBound = residual / (1 - model.bound);
    residuals.push(residual);
    if (errorBound <= tolerance)
      return { state, iterations: iteration, residual, errorBound, residuals };
    state = next;
  }
  throw new Error(
    `Convergence certificate was not reached after ${maxIterations} iterations`,
  );
}
