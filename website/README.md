# Creation Cycle PRIME Research Explorer

A dark-themed static GitHub Pages site for Creation Artificial Intelligence. It presents the finite equilibrium research in [Creation-CCycleI-2-PRIME](https://github.com/Ali-Al-Habsyi/Creation-CCycleI-2-PRIME) using an interactive topology lab, a benchmark dashboard, detailed study panels, and a searchable document library.

The [original live explorer](https://ali-al-habsyi.github.io/) corresponds to the website source listed in the integration inventory. This directory includes the fitted checkpoint viewer and topology matrix from Cycle 22, plus the edit comparison and 36 fitted migration checkpoints in Cycle 23.

## Explore

- **Graph lab** shows the published directed topologies and configurable graphs of 2–40 nodes. Change input amplitude and interlink coupling, inspect or clamp individual states, and step through a browser-based Picard iteration. The lab uses an illustrative scalar model, and the contraction certificate applies to that model.
- **Benchmarks** pulls the original held-out scores. Filter by architecture, seed, baseline, and metric, then open a run for its validation curve, paired comparisons, bootstrap interval, and parameter audit. Download the individual scenario errors as CSV.
- **Checkpoint inference** executes the exported fitted weights locally, with multi-coordinate drive input, optional clamps, and a downloadable prediction.
- **Topology matrix** compares the new star and acyclic fits across 7, 13, and 21 data nodes.
- **Topology migration** compares the three trained methods after adding or removing data nodes or replacing links. Open any selected case in the checkpoint viewer.
- **Studies** covers all 15 published result groups beyond the benchmark, with their numerical tables and figures.
- **Documents** links the five original proposals, research code, checkpoint audit, and other source evidence. The technical report and the plots used in the interface ship with the site.

## Local preview and verification

Serve the repository root over HTTP with a static server. The site uses browser ES modules and a local JSON data bundle. It has no runtime package dependencies.

```sh
python3 -m http.server 8000
node --test tests/*.test.mjs
```

## Refresh the research snapshot

`data/research.json` records the full upstream Git revision. Regenerate it and the locally served research figures, report, and scenario errors from a checkout of the research repository.

```sh
python3 scripts/build-data.py /path/to/Creation-CCycleI-2-PRIME
```

For GitHub Pages, use this directory as the published site artifact. It contains `.nojekyll`, `index.html`, and all static resources. Relative links allow hosting under a project path. The Inter license is stored with the font under `assets/fonts/`.
