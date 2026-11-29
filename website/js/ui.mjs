const ICONS = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  network:
    '<circle cx="12" cy="5" r="3"/><circle cx="5" cy="18" r="3"/><circle cx="19" cy="18" r="3"/><path d="m10.6 7.6-4 7.7m6.9-7.7 4 7.7M8 18h8"/>',
  chart: '<path d="M3 3v18h18M7 15l4-5 4 3 5-7"/><path d="M17 6h3v3"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5 9-5zm-9 9 9 5 9-5M3 16l9 5 9-5"/>',
  folder:
    '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
  file: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zm0 0v6h6M8 13h8m-8 4h6"/>',
  git: '<circle cx="6" cy="5" r="2.2"/><circle cx="6" cy="19" r="2.2"/><circle cx="18" cy="7" r="2.2"/><path d="M6 7v10m12-8c0 4-4 5-8 5H6"/>',
  external:
    '<path d="M14 4h6v6m0-6-9 9m7-1v7a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h7"/>',
  arrow: '<path d="M4 12h15m-6-6 6 6-6 6"/>',
  pulse: '<path d="M2 12h5l3-7 4 14 3-7h5"/>',
  flask:
    '<path d="M10 3h4m-3 0v7l-5 8a2 2 0 0 0 1.7 3h8.6a2 2 0 0 0 1.7-3l-5-8V3m-5 13h8"/>',
  target:
    '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
  sliders:
    '<path d="M4 6h16M4 12h16M4 18h16"/><circle cx="8" cy="6" r="2" fill="var(--blue-bg)"/><circle cx="16" cy="12" r="2" fill="var(--blue-bg)"/><circle cx="10" cy="18" r="2" fill="var(--blue-bg)"/>',
  search: '<circle cx="10.5" cy="10.5" r="5.5"/><path d="m15 15 4 4"/>',
  x: '<path d="m6 6 12 12M6 18 18 6"/>',
  menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
  play: '<path d="m8 5 12 7-12 7z"/>',
  pause: '<path d="M9 5v14m6-14v14"/>',
  step: '<path d="m6 6 9 6-9 6zm12 0v12"/>',
  reset: '<path d="M3 13a9 9 0 1 1 3 6.8M3 13V6m0 7h7"/>',
  download:
    '<path d="M12 3v12m-4-4 4 4 4-4M4 16v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4"/>',
  code: '<path d="m8 7-5 5 5 5m8-10 5 5-5 5m-3-13-2 16"/>',
  chevron: '<path d="m9 18 6-6-6-6"/>',
  github:
    '<path d="M9 19c-4.2 1.3-4.2-2.1-6-2.5M15 22v-3.2c0-.9-.3-1.7-.9-2.2 3-.3 6-1.5 6-6.7 0-1.5-.5-2.7-1.5-3.7.2-.5.7-1.9-.1-3.9 0 0-1.2-.4-3.9 1.4a13.5 13.5 0 0 0-7 0C4.8 2 3.6 2.4 3.6 2.4c-.8 2-.3 3.4-.1 3.9C2.5 7.3 2 8.5 2 10c0 5.2 3 6.4 6 6.7-.6.5-1 1.4-1 2.2V22"/>',
};
export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => [
  ...root.querySelectorAll(selector),
];
export const escape = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (char) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        char
      ],
  );
export const icon = (name) =>
  `<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] ?? ""}</svg>`;
export const select = (values, current) =>
  values
    .map(
      ([key, label]) =>
        `<option value="${escape(key)}"${key === current ? " selected" : ""}>${escape(label)}</option>`,
    )
    .join("");
export const format = (num, decimals = 4) =>
  !Number.isFinite(num)
    ? "—"
    : num !== 0 && Math.abs(num) < 1e-4
      ? num.toExponential(2)
      : Number(num.toFixed(decimals)).toLocaleString("en-US", {
          maximumFractionDigits: decimals,
        });
export const label = (text) =>
  String(text)
    .replace(/[-_]/g, " ")
    .replace(/^./, (first) => first.toUpperCase());
export const link = (href, text, kind = "inline-link", glyph = "arrow") =>
  `<a class="${kind}" href="${escape(href)}"${href.startsWith("https:") ? ' target="_blank" rel="noopener"' : ""}>${escape(text)}${icon(glyph)}</a>`;
export function installIcons(root = document) {
  for (const element of $$("[data-icon]", root))
    element.insertAdjacentHTML("afterbegin", icon(element.dataset.icon));
  for (const element of $$("[data-icon-end]", root))
    element.insertAdjacentHTML("beforeend", icon(element.dataset.iconEnd));
  for (const element of $$("[data-glyph]", root))
    element.innerHTML = icon(element.dataset.glyph);
}
export function heading(title, description, action = "") {
  return `<div class="section-intro"><div><h1>${escape(title)}</h1><p>${escape(description)}</p></div>${action}</div>`;
}
export function table(headers, rows) {
  return `<div class="table-scroll" tabindex="0" role="region" aria-label="Data table"><table><thead><tr>${headers.map((name) => `<th scope="col">${escape(name)}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr>${row.map((entry, i) => (i === 0 ? `<th scope="row">${escape(entry)}</th>` : `<td class="mono">${escape(typeof entry === "number" ? format(entry) : entry)}</td>`)).join("")}</tr>`).join("")}</tbody></table></div>`;
}
export const metrics = (rows) =>
  `<dl class="dialog-metrics">${rows.map(([key, value]) => `<div><dt>${escape(key)}</dt><dd>${escape(typeof value === "number" ? format(value) : value)}</dd></div>`).join("")}</dl>`;
