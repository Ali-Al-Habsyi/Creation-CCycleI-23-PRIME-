const PI2 = 2 * Math.PI;
const palette = {
  blue: "#8aa8ff",
  cyan: "#55d1db",
  orange: "#f8aa78",
  violet: "#c4a1ff",
  slate: "#a4b4ca",
  axis: "#aabbd1",
  label: "#d5e1f2",
  grid: "#2a3950",
  sample: "#ecf3ff",
};
export const TARGET_COLOR = "#73e6c0";
export const SERIES = {
  crystal: ["PRIME", palette.blue],
  dense: ["Dense MLP", palette.violet],
  ridge: ["Ridge", palette.cyan],
  local: ["Local MLP", palette.orange],
  initial: ["Before fit", palette.slate],
  mean: ["Training mean", "#efd28a"],
};
export const METRICS = {
  normalized_rmse: "Normalized RMSE",
  rmse: "RMSE",
  mae: "MAE",
  mse: "Mean squared error",
};

export function fit(canvas, paint) {
  function draw() {
    const width = canvas.clientWidth,
      height = canvas.clientHeight;
    if (!width || !height) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (
      canvas.width !== Math.round(width * dpr) ||
      canvas.height !== Math.round(height * dpr)
    ) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    paint(ctx, width, height);
  }
  const watch = new ResizeObserver(draw);
  watch.observe(canvas);
  draw();
  return { draw, close: () => watch.disconnect() };
}

function stroke(ctx, points, style, width = 1) {
  ctx.beginPath();
  for (const [index, point] of points.entries())
    ctx[index ? "lineTo" : "moveTo"](point[0], point[1]);
  ctx.strokeStyle = style;
  ctx.lineWidth = width;
  ctx.stroke();
}
function circle(ctx, x, y, radius, fill, line, width = 1) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, PI2);
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (line) {
    ctx.strokeStyle = line;
    ctx.lineWidth = width;
    ctx.stroke();
  }
}

export function hero(canvas) {
  const container = canvas.parentElement;
  const theta = Math.PI * (3 - Math.sqrt(5));
  const count = 52;
  const stars = Array.from({ length: count }, (_, i) => {
    const y = 1 - (2 * (i + 0.5)) / count,
      r = Math.sqrt(1 - y * y);
    return [r * Math.cos(theta * i), y, r * Math.sin(theta * i)];
  });
  const graph = [];
  for (let i = 0; i < count; i++)
    for (let j = i + 1; j < count; j++) {
      const norm = Math.hypot(...stars[i].map((x, k) => x - stars[j][k]));
      if (norm < 0.61 || (norm < 1.28 && (i * 13 + j * 23) % 19 === 1))
        graph.push([i, j]);
    }
  let rx = 0.37,
    ry = -0.43;
  const plot = fit(canvas, (ctx, w, h) => {
    const radius = Math.min(w * 0.255, h * 0.465);
    const cx = w < 530 ? w * 0.825 : w * 0.747,
      cy = h * 0.505;
    const glow = ctx.createRadialGradient(cx, cy, 0, cx, cy, radius * 1.22);
    glow.addColorStop(0, "#6b80ff46");
    glow.addColorStop(1, "#375ac900");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, w, h);
    const project = ([x, y, z]) => {
      const a = x * Math.cos(ry) + z * Math.sin(ry),
        b = -x * Math.sin(ry) + z * Math.cos(ry);
      const c = y * Math.cos(rx) - b * Math.sin(rx),
        d = y * Math.sin(rx) + b * Math.cos(rx);
      const zoom = 1 / (1 - d * 0.2);
      return [cx + a * radius * zoom, cy + c * radius * 0.87 * zoom, d];
    };
    for (let orbit = 0; orbit < 3; orbit++) {
      const path = Array.from({ length: 101 }, (_, i) => {
        const angle = (i / 100) * PI2;
        const point = [1.12 * Math.cos(angle), 1.12 * Math.sin(angle), 0];
        if (orbit === 1) [point[1], point[2]] = [point[2], point[1]];
        if (orbit === 2) [point[0], point[2]] = [point[2], point[0]];
        return project(point);
      });
      stroke(ctx, path, "#8cafff5d", 0.7);
    }
    const screen = stars.map(project);
    for (const [i, j] of graph) {
      const z = (screen[i][2] + screen[j][2]) / 2;
      stroke(
        ctx,
        [screen[i], screen[j]],
        `rgba(136,174,255,${0.15 + (z + 1) * 0.19})`,
        z > 0.35 ? 0.98 : 0.62,
      );
    }
    for (const [i, [x, y, z]] of screen
      .map((p, i) => [i, p])
      .sort((a, b) => a[1][2] - b[1][2])) {
      const front = (z + 1) / 2;
      if (i % 6 === 0 || z > 0.48)
        circle(
          ctx,
          x,
          y,
          4.3 + front * 4,
          `rgba(111,154,255,${0.05 + front * 0.15})`,
          `rgba(150,187,255,${0.12 + front * 0.28})`,
          0.7,
        );
      circle(
        ctx,
        x,
        y,
        1.15 + front * 2.2,
        `rgba(${i % 6 === 0 ? "150,241,239" : "153,184,255"},${0.35 + front * 0.65})`,
      );
      if (i % 6 === 0 && front > 0.47) {
        ctx.font = "8px monospace";
        ctx.fillStyle = "#a7ccffbb";
        ctx.fillText(`N${String(i + 1).padStart(2, "0")}`, x + 7, y - 5);
      }
    }
    ctx.setLineDash([2, 5]);
    stroke(
      ctx,
      [
        [cx - radius * 1.24, cy],
        [cx + radius * 1.24, cy],
      ],
      "#8fbcff32",
      0.6,
    );
    stroke(
      ctx,
      [
        [cx, cy - radius * 1.04],
        [cx, cy + radius * 1.04],
      ],
      "#8fbcff32",
      0.6,
    );
    ctx.setLineDash([]);
    const left = cx - radius * 1.28,
      right = cx + radius * 1.28,
      top = cy - radius * 0.85,
      bottom = cy + radius * 0.85;
    for (const sx of [-1, 1])
      for (const sy of [-1, 1]) {
        const x = sx < 0 ? left : right,
          y = sy < 0 ? top : bottom;
        stroke(
          ctx,
          [
            [x - sx * 15, y],
            [x, y],
            [x, y - sy * 13],
          ],
          "#b9d5ff61",
          0.7,
        );
      }
  });
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
    container.addEventListener("pointermove", (event) => {
      if (event.pointerType === "touch") return;
      const bounds = container.getBoundingClientRect();
      ry =
        -0.43 +
        ((event.clientX - bounds.left - bounds.width * 0.72) / bounds.width) *
          0.33;
      rx =
        0.37 -
        ((event.clientY - bounds.top - bounds.height * 0.5) / bounds.height) *
          0.19;
      plot.draw();
    });
  }
  return plot;
}

export function network(canvas, read) {
  let positions = [];
  const plot = fit(canvas, (ctx, w, h) => {
    const {
      nodes,
      edges,
      layout = "orbit",
      selected = -1,
      state = [],
      compact = false,
    } = read();
    const map = new Map(nodes.map((node, i) => [node.id, i]));
    const n = nodes.length,
      rx = Math.min(w * 0.374, h * 0.6),
      ry = Math.min(h * 0.35, w * 0.31);
    positions = nodes.map((node, i) => {
      const a = (2 * Math.PI * i) / n - Math.PI / 2;
      if (layout === "row")
        return [
          w * 0.12 + w * 0.76 * (i / Math.max(1, n - 1)),
          h * 0.49 + Math.sin(i * 1.24) * h * 0.19,
        ];
      if (layout === "cluster") {
        const lane = Math.floor(i / Math.ceil(n / 3)),
          column = i % Math.ceil(n / 3),
          group = Math.ceil(n / 3);
        const midX = [w * 0.28, w * 0.71, w * 0.51][lane],
          midY = [h * 0.27, h * 0.34, h * 0.72][lane];
        return [
          midX + Math.cos((column / group) * PI2) * w * 0.12,
          midY + Math.sin((column / group) * PI2) * h * 0.12,
        ];
      }
      return [w * 0.49 + Math.cos(a) * rx, h * 0.49 + Math.sin(a) * ry];
    });
    const radius = compact ? (n > 14 ? 4 : 6) : n > 20 ? 7 : n > 11 ? 9 : 12;
    ctx.lineCap = "round";
    for (const edge of edges) {
      const i = map.get(edge.source),
        j = map.get(edge.target),
        a = positions[i],
        b = positions[j];
      if (!a || !b) continue;
      const focus = i === selected || j === selected;
      const c = focus ? "#a3baffd9" : "#7c9ee5a3";
      if (i === j) {
        circle(
          ctx,
          a[0] + radius * 0.8,
          a[1] - radius * 0.8,
          radius,
          null,
          c,
          0.8,
        );
        continue;
      }
      const angle = Math.atan2(b[1] - a[1], b[0] - a[0]);
      const x1 = a[0] + Math.cos(angle) * (radius + 1),
        y1 = a[1] + Math.sin(angle) * (radius + 1);
      const x2 = b[0] - Math.cos(angle) * (radius + 3),
        y2 = b[1] - Math.sin(angle) * (radius + 3);
      stroke(
        ctx,
        [
          [x1, y1],
          [x2, y2],
        ],
        c,
        focus ? 1.55 : 0.8,
      );
      if (edges.length <= 96 || focus) {
        const length = compact ? 4 : 6;
        stroke(
          ctx,
          [
            [
              x2 - Math.cos(angle - 0.53) * length,
              y2 - Math.sin(angle - 0.53) * length,
            ],
            [x2, y2],
            [
              x2 - Math.cos(angle + 0.53) * length,
              y2 - Math.sin(angle + 0.53) * length,
            ],
          ],
          c,
          focus ? 1.3 : 0.83,
        );
      }
    }
    for (const [i, [x, y]] of positions.entries()) {
      const value = state[i],
        strong = i === selected;
      const base =
        Number.isFinite(value) && value < 0 ? palette.violet : palette.blue;
      circle(
        ctx,
        x,
        y,
        radius + (strong ? 5 : 3),
        strong ? "#86a6ff56" : "#82a0fa32",
      );
      circle(
        ctx,
        x,
        y,
        radius,
        strong
          ? base
          : base + (state.length && Math.abs(value) < 0.22 ? "dc" : "ff"),
        strong ? "#eff6ff" : "#aabfff",
        1.5,
      );
      if (!compact && n <= 15) {
        ctx.font = "600 9px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "#0b1530";
        const label = nodes[i].id.includes("__")
          ? nodes[i].id.split("__")[1]
          : nodes[i].id;
        ctx.fillText(label, x, y);
      }
      if (strong && !compact) {
        ctx.font = "600 10px monospace";
        ctx.textAlign = "center";
        ctx.fillStyle = palette.label;
        ctx.fillText(nodes[i].id, x, y + radius + 13);
      }
    }
  });
  return {
    ...plot,
    locate(event) {
      const box = canvas.getBoundingClientRect(),
        x = event.clientX - box.left,
        y = event.clientY - box.top;
      let hit = -1,
        nearest = 17;
      for (const [i, [px, py]] of positions.entries()) {
        const distance = Math.hypot(x - px, y - py);
        if (distance < nearest) {
          nearest = distance;
          hit = i;
        }
      }
      return hit;
    },
  };
}

const number = (value) =>
  value < 0.001 && value > 0
    ? value.toExponential(1)
    : Number(value.toPrecision(4)).toString();

export function benchmarkChart(canvas, tip, read) {
  let points = [];
  const plot = fit(canvas, (ctx, w, h) => {
    const { groups, methods, metric, target, names } = read();
    points = [];
    if (!groups.size || !methods.length) return;
    const values = [...groups.values()].flatMap((rows) =>
      rows
        .flatMap((row) => methods.map((key) => row.metrics[key]?.[metric]))
        .filter(Number.isFinite),
    );
    const dataMax = Math.max(0.001, ...values, target ?? 0);
    const candidates = [1, 2, 2.5, 4, 5, 10];
    const power = 10 ** Math.floor(Math.log10(dataMax / 4));
    const tick =
      power * (candidates.find((k) => k * power >= dataMax / 4) ?? 10);
    const max = Math.ceil(dataMax / tick) * tick;
    const left = 39,
      right = 10,
      top = 12,
      bottom = h - 36,
      height = bottom - top;
    const y = (v) => bottom - (v / max) * height;
    const labels = [...groups.keys()];
    const step = (w - left - right) / labels.length;
    const x = (i) => left + (i + 0.5) * step;
    ctx.font = "10px Inter,sans-serif";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    ctx.fillStyle = palette.axis;
    for (let v = 0; v < max + tick * 0.12; v += tick) {
      const by = y(v);
      stroke(
        ctx,
        [
          [left, by],
          [w - right, by],
        ],
        palette.grid,
      );
      ctx.fillText(number(v), left - 7, by);
    }
    if (Number.isFinite(target)) {
      ctx.setLineDash([4, 4]);
      stroke(
        ctx,
        [
          [left, y(target)],
          [w - right, y(target)],
        ],
        TARGET_COLOR,
        1,
      );
      ctx.setLineDash([]);
    }
    const barWidth = Math.max(2, Math.min(15, step / (methods.length * 2 + 1)));
    for (const [gi, label] of labels.entries()) {
      const rows = groups.get(label);
      ctx.fillStyle = palette.label;
      ctx.textAlign = "center";
      ctx.font = "600 10px Inter,sans-serif";
      const short = names(label);
      ctx.fillText(
        w < 410 ? `${rows[0].data_nodes}n` : short,
        x(gi),
        bottom + 14,
        step - 4,
      );
      if (w >= 410) {
        ctx.fillStyle = palette.axis;
        ctx.font = "9px Inter,sans-serif";
        ctx.fillText(`${rows[0].data_nodes} nodes`, x(gi), bottom + 27);
      }
      for (const [mi, key] of methods.entries()) {
        const used = rows
          .map((row) => row.metrics[key]?.[metric])
          .filter(Number.isFinite);
        if (!used.length) continue;
        const avg = used.reduce((a, b) => a + b, 0) / used.length;
        const xx = x(gi) + (mi - (methods.length - 1) / 2) * barWidth * 1.37;
        const yy = y(avg),
          color = SERIES[key][1];
        ctx.fillStyle = color + (key === "crystal" ? "ff" : "b8");
        ctx.beginPath();
        ctx.roundRect(
          xx - barWidth / 2,
          yy,
          barWidth,
          Math.max(1, bottom - yy),
          [2.5, 2.5, 0, 0],
        );
        ctx.fill();
        if (used.length > 1)
          for (const v of used)
            circle(ctx, xx, y(v), 2.1, palette.sample, color, 1.1);
        points.push({
          x: xx,
          y: yy,
          bottom,
          label: `${short} · ${SERIES[key][0]}`,
          text: `${METRICS[metric]} ${number(avg)}`,
        });
      }
    }
  });
  function reveal(event) {
    const b = canvas.getBoundingClientRect(),
      x = event.clientX - b.left,
      y = event.clientY - b.top;
    const match = points
      .filter(
        (p) => y >= p.y - 12 && y <= p.bottom + 4 && Math.abs(p.x - x) < 14,
      )
      .sort((a, b) => Math.abs(a.x - x) - Math.abs(b.x - x))[0];
    tip.hidden = !match;
    if (match) {
      tip.replaceChildren(
        Object.assign(document.createElement("b"), {
          textContent: match.label,
        }),
        document.createTextNode(match.text),
      );
      tip.style.left = `${Math.max(0, Math.min(x + 10, b.width - tip.offsetWidth))}px`;
      tip.style.top = `${Math.max(0, y - 41)}px`;
    }
  }
  canvas.addEventListener("pointermove", reveal);
  canvas.addEventListener("pointerleave", () => {
    tip.hidden = true;
  });
  return plot;
}

export function trend(canvas, read, color = palette.blue) {
  return fit(canvas, (ctx, w, h) => {
    const values = read();
    if (!values.length) return;
    const abs = (v) => Math.log10(Math.max(v, 1e-13));
    const low = Math.min(...values.map(abs)) - 0.2,
      high = Math.max(...values.map(abs)) + 0.2;
    const x = (i) => 43 + ((w - 53) * i) / Math.max(1, values.length - 1),
      y = (v) => 9 + ((h - 29) * (high - abs(v))) / (high - low);
    ctx.fillStyle = palette.axis;
    ctx.font = "9px monospace";
    ctx.textAlign = "right";
    for (const value of [high - 0.2, (high + low) / 2, low + 0.2]) {
      const line = y(10 ** value);
      stroke(
        ctx,
        [
          [43, line],
          [w - 8, line],
        ],
        palette.grid,
      );
      ctx.fillText((10 ** value).toExponential(0), 39, line + 3);
    }
    stroke(
      ctx,
      values.map((v, i) => [x(i), y(v)]),
      color,
      1.8,
    );
    circle(ctx, x(0), y(values[0]), 2.2, color);
    circle(ctx, x(values.length - 1), y(values.at(-1)), 3, color);
  });
}
