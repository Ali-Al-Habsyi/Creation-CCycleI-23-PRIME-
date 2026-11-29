import {
  $,
  $$,
  escape,
  format,
  heading,
  icon,
  installIcons,
  link,
  select,
  table,
} from "./ui.mjs?v=4";
import { benchmarkChart, hero, network } from "./art.mjs?v=4";
import { groupBy } from "./solver.mjs";
import { showLab } from "./lab.mjs?v=4";
import { showCheckpoints } from "./checkpoint-view.mjs?v=4";
import { showMigration } from "./migration-view.mjs";
import {
  benchmarkKey,
  chartFrame,
  keyField,
  names,
  showBenchmark,
} from "./benchmark.mjs?v=4";
import { figure, proposals, studyCards } from "./studies.mjs?v=4";

const routeNames = {
  overview: "Overview",
  lab: "Graph lab",
  checkpoints: "Checkpoint inference",
  matrix: "Topology matrix",
  migration: "Topology migration",
  benchmarks: "Benchmarks",
  studies: "Studies",
  documents: "Documents",
};
const main = $("#main");
const heroMarkup = $(".hero", main).outerHTML;
const dialog = $("#detail-dialog");
const size = matchMedia("(max-width: 650px)");
const toggle = $("#menu-toggle");
const sidebar = $("#sidebar");
const scrim = $("#scrim");
let dispose = () => {},
  disposeDialog = () => {},
  returnFocus = null;

installIcons();
toggle.innerHTML = icon("menu");
$(".skip").addEventListener("click", (event) => {
  event.preventDefault();
  main.focus();
  main.scrollIntoView();
});
function mobileMenu(open, { restore = false } = {}) {
  const visible = size.matches && open;
  sidebar.classList.toggle("open", visible);
  sidebar.inert = size.matches && !visible;
  toggle.setAttribute("aria-expanded", visible);
  toggle.setAttribute(
    "aria-label",
    visible ? "Close navigation" : "Open navigation",
  );
  toggle.innerHTML = icon(visible ? "x" : "menu");
  scrim.hidden = !visible;
  if (visible) $('.sidebar-nav a[aria-current="page"]')?.focus();
  else if (restore) toggle.focus();
}
mobileMenu(false);
toggle.addEventListener("click", () =>
  mobileMenu(toggle.getAttribute("aria-expanded") !== "true"),
);
scrim.addEventListener("click", () => mobileMenu(false, { restore: true }));
size.addEventListener("change", () => mobileMenu(false));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && sidebar.classList.contains("open"))
    mobileMenu(false, { restore: true });
});
$(".dialog-close", dialog).addEventListener("click", () => dialog.close());
dialog.addEventListener("click", (event) => {
  if (event.target === dialog) dialog.close();
});
dialog.addEventListener("close", () => {
  disposeDialog();
  disposeDialog = () => {};
  if (returnFocus?.isConnected) returnFocus.focus({ preventScroll: true });
  returnFocus = null;
});
function showDialog(contents, initialize) {
  returnFocus = document.activeElement;
  $("#dialog-content", dialog).innerHTML = contents;
  if (!dialog.open) dialog.showModal();
  disposeDialog = initialize?.(dialog) ?? (() => {});
}

function studyUrl(study, base, data) {
  return `${base}/tree/${data.revision}/results/${study.id}`;
}
function showStudy(study, base, data) {
  const lab =
    study.id === "tetrahedron"
      ? link(
          "#lab/tetrahedron",
          "Inspect tetrahedron",
          "button outline",
          "network",
        )
      : "";
  showDialog(`<span class="tag">${escape(study.tag)}</span><h2 id="detail-title">${escape(study.title)}</h2><p>${escape(study.description)}</p>
    <figure><img src="./assets/figures/${escape(study.figure)}" alt="Published indicators related to ${escape(study.title)}"></figure>
    ${table(study.columns, study.rows)}<div class="dialog-actions">${lab}${link(studyUrl(study, base, data), "Research files", "button outline", "external")}</div>`);
}

const footer = () =>
  `<footer class="footer"><span>Creation Artificial Intelligence</span><span>Finite equilibrium research · synthetic evaluation</span></footer>`;

function overview(data, base) {
  const { audit, models, inventory, benchmark } = data;
  const stats = [
    [
      "Benchmark runs",
      format(audit.primary_runs, 0),
      `${Object.keys(names).length} graph configurations`,
      "flask",
      "",
    ],
    [
      "Held-out scenarios",
      format(audit.paired_holdout_scenarios, 0),
      `${benchmark[0].metrics.crystal.samples} per fitted run`,
      "layers",
      "violet",
    ],
    [
      "Test NRMSE",
      `${format(audit.minimum_nrmse)}–${format(audit.maximum_nrmse)}`,
      "Lower is better · target 0.15",
      "target",
      "green",
    ],
    [
      "Parameters moved",
      format(audit.raw_changed, 0),
      "All audited trainable scalars",
      "pulse",
      "cyan",
    ],
  ];
  const highlighted = [
    [
      "growth",
      "Adaptation",
      "Graph expansion",
      "Compare transferred and cold-start weights as the network grows.",
    ],
    [
      "identification",
      "Structure",
      "Interlink recovery",
      "See how well the model recovers directed links from calibrated observations.",
    ],
    [
      "uncertainty",
      "Inference",
      "Uncertainty under shift",
      "Compare interval coverage on matched and shifted drives.",
    ],
  ];
  const presets = Object.keys(names).map((key) => [
    key,
    `${models[key].name} · ${models[key].nodes.length}`,
  ]);
  const controls = ["crystal", "dense", "ridge", "local"];
  let preview = "mixed8",
    seed = "all";
  main.innerHTML =
    heroMarkup +
    `
    <section class="stat-grid" aria-label="Research metrics">${stats
      .map(
        ([name, value, note, glyph, color]) => `
      <article class="stat"><div class="stat-title">${escape(name)}<span class="stat-icon ${color}">${icon(glyph)}</span></div><strong>${escape(value)}</strong><small>${escape(note)}</small></article>`,
      )
      .join("")}</section>
    <div class="dash-grid">
      <section class="panel chart-panel" aria-labelledby="overview-results"><div class="panel-head"><div><h2 id="overview-results">Benchmark performance</h2><p>Held-out normalized RMSE by graph architecture</p></div>
        <div class="panel-tools">${keyField(
          select(
            [
              ["all", "Both seeds"],
              ["7", "Seed 7"],
              ["23", "Seed 23"],
            ],
            seed,
          ),
          "overview-seed",
        )}</div></div>
        <div class="panel-body">${chartFrame("overview-chart")}<div class="legend">${controls.map((key) => benchmarkKey(key)).join("")}${benchmarkKey("", true)}</div></div>
        <div class="panel-footer"><span>Synthetic test data · lower is better</span>${link("#benchmarks", "Explore benchmarks")}</div>
      </section>
      <section class="panel" aria-labelledby="overview-graph"><div class="panel-head"><div><h2 id="overview-graph">Topology preview</h2><p>Published directed interlinks</p></div><span class="tag"><span class="status-dot"></span> Interactive</span></div>
        <div class="panel-body"><label class="field"><span class="visually-hidden">Preview topology</span><select id="preview-topology">${select(presets, preview)}</select></label><canvas class="mini-graph" id="preview-graph" role="img" aria-label="Selected research topology"></canvas><div class="mini-meta"><span class="swatches"><span></span><strong>Data nodes</strong></span><span id="preview-count"></span></div></div>
        <div class="panel-footer"><span>Inspect a node in the graph lab</span><a class="inline-link" id="preview-open" href="#lab/${preview}">Open graph lab${icon("arrow")}</a></div>
      </section>
    </div>
    <section class="lower-section panel"><div class="panel-head"><div><h2>Fitted checkpoints and new topology results</h2><p>Run the trained models, compare the topology matrix, or explore adaptation after graph edits.</p></div></div><div class="panel-body dialog-actions">${link("#checkpoints", "Run a checkpoint", "button primary", "play")}${link("#matrix", "Explore the topology matrix", "button outline", "chart")}${link("#migration", "Compare migration methods", "button outline", "layers")}</div></section>
    <section class="lower-section" aria-labelledby="highlight-heading"><div class="lower-heading"><h2 id="highlight-heading">Research studies</h2>${link("#studies", "View all studies")}</div>
      <div class="evidence-grid">${highlighted.map(([id, tag, title, description]) => `<a class="evidence-card" href="#studies/${id}"><span class="category">${tag.toUpperCase()}</span><h3>${escape(title)}</h3><p>${escape(description)}</p><span class="inline-link">View study${icon("arrow")}</span></a>`).join("")}</div>
    </section>
    <section class="lower-section panel"><div class="panel-head"><div><h2>Methods and source material</h2><p>${inventory.proposal_pdfs.length} original proposals across ${inventory.original_pages} pages, with a technical report and a reproducible Python implementation.</p></div>${link("#documents", "Browse documents")}</div><div class="panel-body note">The finite studies compare models on generated systems. The technical report records experiment design, baselines, parameter audits, and the limits of the results.</div></section>${footer()}`;
  installIcons(main);
  const backdrop = hero($("#hero-network", main));
  const graph = network($("#preview-graph", main), () => ({
    ...models[preview],
    compact: true,
    layout: preview === "mixed8" ? "cluster" : "orbit",
  }));
  function updatePreview() {
    const model = models[preview];
    $("#preview-count", main).textContent =
      `${model.nodes.length} nodes · ${model.edges.length} links`;
    $("#preview-open", main).href = `#lab/${preview}`;
    $("#preview-graph", main).setAttribute(
      "aria-label",
      `${model.name}, ${model.nodes.length} data nodes and ${model.edges.length} directed links`,
    );
    graph.draw();
  }
  $("#preview-topology", main).addEventListener("change", (event) => {
    preview = event.target.value;
    updatePreview();
  });
  updatePreview();
  const chart = benchmarkChart(
    $("#overview-chart", main),
    $("#overview-chart-tip", main),
    () => ({
      groups: groupBy(
        benchmark.filter((row) => seed === "all" || String(row.seed) === seed),
        (row) => row.case,
      ),
      methods: controls,
      metric: "normalized_rmse",
      target: 0.15,
      names: (key) => names[key],
    }),
  );
  $("#overview-seed", main).addEventListener("change", (event) => {
    seed = event.target.value;
    chart.draw();
  });
  return () => {
    backdrop.close();
    graph.close();
    chart.close();
  };
}

function studies(data, base, requested) {
  const cards = studyCards(data.studies);
  const filters = ["All", "Structure", "Inference", "Adaptation", "Execution"];
  let current = "All";
  main.innerHTML =
    heading(
      "Research studies",
      "Explore the experiments behind graph structure, inference, adaptation, and execution.",
    ) +
    `
    <div class="filter-bar"><div class="chips" aria-label="Study category">${filters.map((tag) => `<button class="chip" type="button" data-filter="${tag}" aria-pressed="${tag === current}">${tag}</button>`).join("")}</div>
      <label class="search-wrap">${icon("search")}<input class="search-input" type="search" id="study-search" aria-label="Search studies" placeholder="Search studies"></label></div>
    <p role="status" id="study-status" class="visually-hidden"></p><div class="study-grid" id="study-list"></div>${footer()}`;
  const search = $("#study-search", main);
  function refresh() {
    const query = search.value.trim().toLowerCase();
    const visible = cards.filter(
      (card) =>
        (current === "All" || current === card.tag) &&
        `${card.title} ${card.description}`.toLowerCase().includes(query),
    );
    $("#study-list", main).innerHTML =
      visible
        .map(
          (card) =>
            `<button class="study-card" type="button" data-study="${card.id}"><div class="study-figure"><img loading="lazy" src="./assets/figures/${card.figure}" alt=""></div><div class="study-card-content"><span class="tag">${escape(card.tag)}</span><h2>${escape(card.title)}</h2><p>${escape(card.description)}</p><strong class="metric">${escape(card.impact)}</strong></div></button>`,
        )
        .join("") || '<p class="empty">No studies match these filters.</p>';
    $("#study-status", main).textContent =
      `${visible.length} ${visible.length === 1 ? "study" : "studies"}`;
  }
  $(".chips", main).addEventListener("click", (event) => {
    const button = event.target.closest("[data-filter]");
    if (!button) return;
    current = button.dataset.filter;
    for (const chip of $$("[data-filter]", main))
      chip.setAttribute("aria-pressed", String(chip === button));
    refresh();
  });
  search.addEventListener("input", refresh);
  $("#study-list", main).addEventListener("click", (event) => {
    const item = event.target.closest("[data-study]");
    if (item)
      showStudy(
        cards.find((card) => card.id === item.dataset.study),
        base,
        data,
      );
  });
  refresh();
  const chosen = cards.find((card) => card.id === requested);
  if (chosen) showStudy(chosen, base, data);
}

function documents(data, base) {
  const pin = `${base}/blob/${data.revision}`;
  const original = data.inventory.proposal_pdfs.map((item) => ({
    title: proposals[item.path]?.[0] ?? item.path,
    desc: proposals[item.path]?.[1] ?? "Original proposal.",
    type: `PDF · ${item.pages} pages`,
    url: `${pin}/${encodeURIComponent(item.path)}`,
    category: "Proposals",
  }));
  const dataFiles = [
    {
      title: "Benchmark scenario errors",
      desc: "Paired test losses for all 3,840 held-out scenarios.",
      type: "CSV",
      url: "./data/scenario-errors.csv",
      category: "Data and code",
    },
    {
      title: "Checkpoint audit",
      desc: "Score reproduction and parameter displacement from initialization.",
      type: "JSON",
      url: `${pin}/results/checkpoint-audit.json`,
      category: "Data and code",
    },
    {
      title: "Statistical verification",
      desc: "Bootstrap intervals, paired tests, and Holm adjustment.",
      type: "JSON",
      url: `${pin}/results/benchmark/verification.json`,
      category: "Data and code",
    },
    {
      title: "Original technical report",
      desc: "Methods and evidence from the original benchmark and associated studies.",
      type: "PDF",
      url: "./assets/prime-report.pdf",
      category: "Data and code",
    },
    {
      title: "Cycle 22 integrated report",
      desc: "Original benchmark, topology matrix and cross-runtime validation.",
      type: "PDF",
      url: "./assets/prime-integrated-report.pdf",
      category: "Data and code",
    },
    {
      title: "Research code and model checkpoints",
      desc: "PyTorch graph models, experiments, documentation, and saved weights.",
      type: "GitHub",
      url: `${base}/tree/${data.revision}`,
      category: "Data and code",
    },
    {
      title: "Source inventory",
      desc: "Source-file checksums, original document page counts, and Python line counts.",
      type: "JSON",
      url: `${pin}/results/source-inventory.json`,
      category: "Data and code",
    },
  ];
  const all = [...original, ...dataFiles];
  let category = "All";
  main.innerHTML =
    heading(
      "Documents",
      "Read the original proposals and inspect the evidence and source behind the site.",
    ) +
    `
    <article class="doc-feature"><div><h2>Creation Construction Cycle PRIME</h2><p>Technical report with the original studies, topology matrix, and checkpoint migration evidence.</p></div><a class="button glass" href="./assets/prime-migration-report.pdf" target="_blank" rel="noopener">${icon("file")}Open technical report${icon("external")}</a></article>
    <div class="filter-bar"><div class="chips" aria-label="Document categories">${["All", "Proposals", "Data and code"].map((key) => `<button class="chip" type="button" data-doc-filter="${key}" aria-pressed="${key === category}">${key}</button>`).join("")}</div>
      <label class="search-wrap">${icon("search")}<input class="search-input" id="doc-search" type="search" aria-label="Search documents" placeholder="Search documents"></label></div>
    <p id="doc-status" class="visually-hidden" role="status"></p><div class="doc-list" id="doc-list"></div>${footer()}`;
  const search = $("#doc-search", main);
  function refresh() {
    const query = search.value.trim().toLowerCase();
    const matched = all.filter(
      (item) =>
        (category === "All" || item.category === category) &&
        `${item.title} ${item.desc} ${item.type}`.toLowerCase().includes(query),
    );
    $("#doc-list", main).innerHTML =
      matched
        .map(
          (item) =>
            `<a class="doc-item" href="${escape(item.url)}"${item.url.startsWith("https:") ? ' target="_blank" rel="noopener"' : " download"}><span class="doc-icon">${icon(item.category === "Proposals" ? "file" : "code")}</span><div><strong>${escape(item.title)}</strong><p>${escape(item.desc)}</p></div><span class="doc-type">${escape(item.type)}${icon(item.url.startsWith("https:") ? "external" : "download")}</span></a>`,
        )
        .join("") || '<p class="empty">No documents match these filters.</p>';
    $("#doc-status", main).textContent =
      `${matched.length} ${matched.length === 1 ? "document" : "documents"}`;
  }
  $(".chips", main).addEventListener("click", (event) => {
    const button = event.target.closest("[data-doc-filter]");
    if (!button) return;
    category = button.dataset.docFilter;
    for (const chip of $$("[data-doc-filter]", main))
      chip.setAttribute("aria-pressed", String(chip === button));
    refresh();
  });
  search.addEventListener("input", refresh);
  refresh();
}

function topologyMatrix(showDialog) {
  const scope = new AbortController();
  let release = () => {};
  main.innerHTML =
    heading(
      "Topology matrix",
      "Independent fits across graph families and sizes.",
    ) + '<p class="load-note" role="status">Loading the topology results…</p>';
  fetch("./data/topology-matrix.json", { signal: scope.signal })
    .then(async (response) => {
      if (!response.ok)
        throw new Error(`Benchmark request returned HTTP ${response.status}`);
      const study = await response.json();
      if (scope.signal.aborted) return;
      release = showBenchmark(
        main,
        study,
        showDialog,
        "https://github.com/Ali-Al-Habsyi/Creation-CCycleI-22-PRIME",
        { extended: true },
      );
    })
    .catch((error) => {
      const loading = $(".load-note", main);
      if (!scope.signal.aborted && loading) loading.textContent = error.message;
    });
  return () => {
    scope.abort();
    release();
  };
}

function bootstrap(data) {
  const base = `https://github.com/${data.repository}`;
  $("#revision").textContent = `Revision ${data.revision.slice(0, 7)}`;
  $("#source-link").href = `${base}/tree/${data.revision}`;
  function navigate(moveFocus = false) {
    const [path, detail] = location.hash.slice(1).split("/");
    if (path === "main") return;
    const selected = Object.hasOwn(routeNames, path) ? path : "overview";
    if (dialog.open) {
      returnFocus = null;
      dialog.close();
    }
    mobileMenu(false);
    $("#crumb").textContent = routeNames[selected];
    document.title = `${routeNames[selected]} · Creation Cycle PRIME`;
    for (const nav of $$("[data-route]")) {
      if (nav.dataset.route === selected)
        nav.setAttribute("aria-current", "page");
      else nav.removeAttribute("aria-current");
    }
    dispose();
    if (selected === "lab") dispose = showLab(main, data, detail);
    else if (selected === "checkpoints")
      dispose = showCheckpoints(main, detail);
    else if (selected === "matrix") dispose = topologyMatrix(showDialog);
    else if (selected === "migration") dispose = showMigration(main);
    else if (selected === "benchmarks")
      dispose = showBenchmark(main, data, showDialog, base);
    else if (selected === "studies") {
      studies(data, base, detail);
      dispose = () => {};
    } else if (selected === "documents") {
      documents(data, base);
      dispose = () => {};
    } else dispose = overview(data, base);
    window.scrollTo(0, 0);
    if (moveFocus && !dialog.open) main.focus({ preventScroll: true });
  }
  navigate();
  window.addEventListener("hashchange", () => navigate(true));
  sidebar.addEventListener("click", (event) => {
    if (event.target.closest("a")?.hash === location.hash)
      mobileMenu(false, { restore: true });
  });
}

try {
  const response = await fetch("./data/research.json");
  if (!response.ok) throw new Error("Research data request failed.");
  bootstrap(await response.json());
} catch (error) {
  console.error(error);
  const status = $("#load-status");
  if (status)
    status.innerHTML =
      'The interactive data could not load. <a href="./assets/prime-migration-report.pdf">Open the technical report</a>.';
}
