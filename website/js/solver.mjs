// A finite scalar teaching model using the directed topology of the selected example.
export const TOLERANCE = 1e-6;

export function generated(name, count) {
  if (!Number.isInteger(count) || count < 2 || count > 40)
    throw new RangeError("Choose 2 to 40 nodes.");
  const nodes = Array.from({ length: count }, (_, index) => ({
    id: `D${index + 1}`,
    width: 1,
    drive: 1,
    encoder: "linear",
  }));
  const keys = new Set();
  const edges = [];
  const link = (i, j) => {
    const key = `${i}:${j}`;
    if (i !== j && !keys.has(key)) {
      keys.add(key);
      edges.push({
        id: `e${i + 1}_${j + 1}`,
        source: nodes[i].id,
        target: nodes[j].id,
        width: 1,
      });
    }
  };
  for (let index = 0; index < count; index++) {
    const next = (index + 1) % count;
    if (name === "ring" || name === "reciprocal" || name === "clustered")
      link(index, next);
    if (name === "reciprocal") link(next, index);
    if (name === "clustered") {
      if (index % 3 === 0 && index + 2 < count) link(index, index + 2);
      if (index % 3 === 2) link(index, index - 2);
    }
    if (name === "star") {
      link(0, index);
      link(index, 0);
    }
    if (name === "complete")
      for (let other = 0; other < count; other++) link(index, other);
  }
  return { nodes, edges };
}

export function createSolver(graph, coupling, amplitude) {
  if (!(coupling >= 0 && coupling < 1) || !Number.isFinite(amplitude))
    throw new RangeError("Invalid solver controls.");
  const index = new Map(graph.nodes.map((node, i) => [node.id, i]));
  const drive = graph.nodes.map(
    (_, point) =>
      amplitude *
      (0.66 * Math.sin(1.31 * point + 0.6) +
        0.26 * Math.cos(0.93 * point - 1.15)),
  );
  const incoming = graph.nodes.map(() => []);
  for (const edge of graph.edges) {
    const from = index.get(edge.source),
      to = index.get(edge.target);
    if (from === undefined || to === undefined)
      throw new Error("Missing graph endpoint.");
    incoming[to].push({
      from,
      val: 0.68 + 0.32 * Math.cos((from + 1) * 3.793 + to * 0.51),
    });
  }
  for (const entries of incoming) {
    const total = entries.reduce((sum, link) => sum + Math.abs(link.val), 0);
    for (const link of entries) link.val *= coupling / total;
  }
  const bound = Math.max(
    0,
    ...incoming.map((links) =>
      links.reduce((sum, { val }) => sum + Math.abs(val), 0),
    ),
  );
  return { drive, incoming, bound };
}

export function mapState(solver, state, clamp = null) {
  return solver.incoming.map((links, node) =>
    node === clamp?.node
      ? clamp.value
      : Math.tanh(
          solver.drive[node] +
            links.reduce((sum, { from, val }) => sum + val * state[from], 0),
        ),
  );
}

export function residual(solver, state, clamp) {
  const next = mapState(solver, state, clamp);
  return next.reduce(
    (worst, value, index) => Math.max(worst, Math.abs(value - state[index])),
    0,
  );
}

export function initialState(solver, clamp) {
  return solver.drive.map((_, node) =>
    node === clamp?.node ? clamp.value : 0,
  );
}

export function groupBy(items, key) {
  return items.reduce((groups, row) => {
    const name = key(row);
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push(row);
    return groups;
  }, new Map());
}
