# Creation Construction Cycle 23 PRIME

A PyTorch implementation of the finite coupled data-node systems in the Creation Artificial Intelligence proposal. Configure the number of nodes, their state and input widths, directed interlinks, sharing groups, aggregation trees, and sensor encoders. Train from generated or local observations, solve equilibria, recover unknown interlinks in calibrated systems, and test graph edits, active observation, temporal forecasts, and switching policies.

**[Cycle 23 technical report (PDF)](report/Creation-Construction-Cycle-23-PRIME.pdf)** · [Report source](report/MIGRATION-REPORT.md) · [Website source](website/) · [New experiment data](results/migration/)

## Topology migration

Cycle 23 combines the three source repositories and adds migration of learned checkpoints across node additions, node removals, and interlink replacements. Channel alignment preserves surviving effective weights in edited concatenation trees by matching the interlink, coordinate, and occurrence. Compatible unchanged modules are reused. New readout columns start at zero and become trainable during adaptation. [Source revisions and inventory](results/cycle23-inventory.json)

| Metric | Verified result |
| --- | --- |
| Evaluation | 12 edited graphs, 320 independent held-out synthetic scenarios each, 3,840 distinct scenarios in total |
| Aligned inference NRMSE | **0.00331–0.01994**. Largest per-case 95% upper endpoint **0.02086**, below the **0.15** target |
| Matched optimization budgets | Mean NRMSE **0.04743** from scratch, **0.01274** with unchanged-module transfer, and **0.01079** with channel alignment |
| Corrected paired tests | Alignment won **12/12** against each control after Holm adjustment over 24 comparisons. Largest adjusted p = 0.0020 |
| New parameter audit | All **8,832** trainable scalars across 36 edited fits moved past (10^{-8}) and finished above that absolute magnitude. Smallest post-initialization move **(4.26	imes10^{-6})** |
| Browser-ready migration models | **36** portable checkpoints and **11,520** paired JavaScript/PyTorch executions. Largest absolute state difference **(2.56	imes10^{-13})** against PyTorch float64 |
| Combined source | **16,970** tracked source lines, including **11,597 Python lines**. The count includes tests and reproduction tools and excludes generated outputs and prose |

| Edit | Node and interlink variation | Aligned NRMSE range across the four fitted cases |
| --- | --- | ---: |
| Add nodes | 6 → 8 or 10 → 12 nodes. Four interlinks added | 0.01847–0.01994 |
| Remove nodes | 6 → 4 or 10 → 8 nodes. Interlinks change from 12 → 6 or 20 → 14 | 0.00331–0.00829 |
| Replace interlinks | Two edges removed and two added at a fixed count of 6 or 10 nodes | 0.00571–0.00887 |

The synthetic teacher preserves compatible roles and perturbs its coefficients after each edit. This study measures migration under that assumption. Arbitrary role changes and real measurement regimes require separate validation. [Per-case scores](results/migration/summary.json) · [Reconstructed parameter and significance audit](results/migration/verified.json) · [Cross-runtime validation](results/migration/cross-runtime.json)

![Graph structure after node addition, node removal, and interlink replacement](report/figures/15-edited-graphs.png)

![Paired mean-squared error reductions for the edited fits](report/figures/16-paired-migration-gains.png)

![Validation loss throughout adaptation](report/figures/17-migration-validation.png)

### Use an edited checkpoint

After installing the package, initialize a new checkpoint with `creation-prime transplant` and fine-tune it with `creation-prime fit --resume`. Use `--strict` to copy only unchanged modules. The migration receipt records transferred and fresh input positions.

```bash
creation-prime transplant results/migration/fits/n10-101/donor.pt \
  results/migration/fits/n10-101/expand/graph.json \
  --output /tmp/prime-migrated.pt --report /tmp/prime-migration.json
python scripts/run_migration.py --workers 3
python scripts/package_migration.py
python scripts/audit_migration.py --write
bash report/build-cycle23.sh
```

The explorer includes the original 25 fitted models and 36 added migration checkpoints. Serve `website/` over HTTP and open **Topology migration** to compare case-level results and run the fitted checkpoints. [Explorer source](website/)

## Inherited Cycle 22 results

Cycle 22 combined the research implementation and the dark PRIME explorer. Its fitted JavaScript engine, topology matrix, and original and new fit audits are preserved in this release. The five original proposals and reports are included. [Upstream revisions and code inventory](results/integration-inventory.json)

| Evidence | Result |
| --- | --- |
| Primary inference | **24 of 24** fits passed the 0.15 NRMSE target across **7,680** held-out scenarios. NRMSE was **0.0101–0.0855**. The largest upper endpoint of a per-fit 95% bootstrap interval was 0.0904. |
| Paired baseline comparisons | After Holm adjustment across all 72 tests, PRIME beat the local MLP and ridge in **24 of 24** fits and the dense MLP in **17 of 24**. |
| Learned parameters | **8,862 of 8,862** trainable scalars moved and finished above absolute magnitude \(10^{-8}\). The smallest move was \(6.94\times10^{-5}\). |
| JavaScript checkpoint execution | **25 trained checkpoints** were evaluated on **8,000** held-out inputs and **200** separate clamped checks. The largest absolute difference against PyTorch float64 was \(2.78\times10^{-13}\). |
| Source size | **15,806 tracked source lines**, including **10,721 Python lines** across implementation, verification, and reproduction tools. |

[Joint test results and parameter audit](results/integrated-verification.json) · [Checkpoint parity audit](results/cross-runtime/summary.json) · [Individual parity checks](results/cross-runtime/scenarios.csv)

### New topology matrix

Stars and acyclic graphs share the same node dimensions, interlink stack depth, and training schedule. Each cell below has two independent seeded fits and 320 held-out scenarios per seed. Interlink counts differ between families, and the generated teacher varies across fits.

| Topology | Nodes | Interlinks | NRMSE, seed 47 | NRMSE, seed 59 |
| --- | ---: | ---: | ---: | ---: |
| Star | 7 | 12 | 0.02569 | 0.08553 |
| Acyclic | 7 | 11 | 0.03680 | 0.04615 |
| Star | 13 | 24 | 0.04123 | 0.01011 |
| Acyclic | 13 | 23 | 0.03407 | 0.03498 |
| Star | 21 | 40 | 0.03665 | 0.01929 |
| Acyclic | 21 | 39 | 0.03764 | 0.05239 |

The dense MLP has lower error in two of the smallest new cases. The experiment uses matched synthetic graph families. Performance on unknown topologies and external measurements requires separate validation. [Topology matrix data and checkpoints](results/topology-matrix/)

![Star and acyclic link patterns with held-out errors by node count](report/figures/13-topology-matrix.png)

![Checkpoint computation agreement and parameter-displacement audit](report/figures/14-cross-runtime.png)

### Interactive explorer

Serve `website/` over HTTP. **Graph lab** uses a scalar teaching model for custom node counts and interlinks. **Checkpoint inference** uses the fitted multi-coordinate weights, with editable drive vectors, optional coordinate clamps, a convergence plot, and JSON export. **Topology matrix** presents the new experiment with filters, paired comparisons and run-level histories. The original benchmark dashboard, 15 study groups and document library are included.

```bash
python -m http.server --directory website 8000
```

[Explorer source](website/) · [Portable checkpoint bank](website/data/checkpoints/)

## Original held-out results

NRMSE is the fitted model's RMSE divided by the RMSE of the training-mean predictor. Each row combines two separately fitted seeds, with 320 held-out scenarios per seed.

| Graph | Nodes | Interlinks | NRMSE, seed 7 | NRMSE, seed 23 |
| --- | ---: | ---: | ---: | ---: |
| Ring | 3 | 3 | 0.0415 | 0.0121 |
| Complete, shared weights | 5 | 20 | 0.0333 | 0.0250 |
| Convolution, GRU and attention sensors | 6 | 6 | 0.0645 | 0.0839 |
| Clustered, nested aggregation | 8 | 17 | 0.0508 | 0.0507 |
| Bidirectional, gated aggregation | 12 | 24 | 0.0190 | 0.0460 |
| Ring, shared weights | 32 | 32 | 0.0471 | 0.0254 |

All 12 runs met the 0.15 NRMSE target. The largest upper bound of a per-run 95% bootstrap interval was 0.0886. Holm-adjusted paired tests favored the graph over the local and ridge controls in all 12 runs and over the dense MLP in 8. The dense MLP won 3 descriptive comparisons and 1 was unresolved. All **5,474** primary trainable scalars moved by more than \(10^{-8}\) and ended above that absolute magnitude. All **1,264** effective bounded weight entries, including **504** interlink entries, moved by more than \(10^{-8}\). These checks measure movement and magnitude. Recovering a unique parameterization would require separate evidence. [Score summaries](results/benchmark/summary.json) · [Scenario errors](results/benchmark/test-errors.csv) · [Paired tests](results/benchmark/verification.json)

![Held-out normalized RMSE against local, ridge and dense baselines](report/figures/02-inference.png)

| Additional study | Result |
| --- | --- |
| Four-role tetrahedron | 0.0348 NRMSE with 9 nodes and 21 interlinks. [Study](results/tetrahedron/) |
| Graph growth | Expanding 5 to 7 nodes yields 0.2664 NRMSE with transferred weights and 0.3690 with cold initialization. [Study](results/growth/) |
| Unknown interlinks | State NRMSE 0.00147–0.00289 and support F1 0.80–1.00 across three generated systems. [Study](results/identification/) |
| Architecture switching | Bayesian filtering scores 0.06745, deep Q 0.06828, and a fixed graph 0.25972 on the held-out objective. [Study](results/switch/) |
| Temporal forecasting | On a 14-lead recursive rollout, graph MSE is 0.0000647 and 0.000429 on two systems, below the vector autoregression reference in both. [Study](results/temporal/) |
| Local episode CSVs | 0.0867 NRMSE on independent clean holdout episodes after learning from synchronized, partially measured tables. [Study](results/local-episodes/) |
| Sparse noisy measurements | Calibration-based conditioning reduces hidden-coordinate MSE by about 2–20% against the unconditioned equilibrium across 12 measurement and checkpoint combinations. [Study](results/observations/) |
| Distribution shift | 90% simultaneous intervals cover 82.8–94.4% of matched test scenarios and 22.8–72.8% under increased drive scale. [Study](results/uncertainty/) |
| Packed backend | Tested through 128 nodes, with maximum prediction deviation of \(5.96\times10^{-8}\) from the explicit backend. [Study](results/packing/) |

![Uncertainty coverage and learned-message ablation](report/figures/09-robustness.png)

## Install and run

Use Python 3.10 or later and a supported NumPy/PyTorch installation. The recorded runs used Python 3.12 and CPU PyTorch with one execution thread per experiment.

```bash
python -m pip install -e '.[report]'
python -m unittest discover -s tests -v
creation-prime --help
```

### Change the node count and interlinks

```bash
creation-prime configure --nodes 12 --pattern bidirectional --merge gated \
  --width 2 --drive 3 --hidden 4 3 --share --output /tmp/prime-12.json
creation-prime inspect /tmp/prime-12.json
creation-prime inspect examples/heterogeneous.json
creation-prime edit examples/heterogeneous.json examples/extend-cycle.json \
  --output /tmp/prime-expanded.json
creation-prime promote /tmp/prime-12.json --mode line --output /tmp/prime-link-graph.json
```

A graph document has `nodes` and `edges` arrays. Each node has an `id`, state `width`, input `drive` width, an optional `encoder`, and an optional nested `tree`. Each link has an `id`, `source`, `target`, output `width`, and optional `hidden` and `share` values. Aggregation nodes in `tree` define `op` and `children`. A leaf is `{"edge": "link_id"}`. Each incoming edge appears once in its target tree. Sum and pooling require equal widths. Concatenation supports mixed widths. The graph validator rejects configurations when the computed state contraction bound is at least one. [Heterogeneous graph](examples/heterogeneous.json) · [Graph edit](examples/extend-cycle.json) · [Tetrahedron graph](examples/tetrahedron.json)

### Train and predict from CSV

```bash
creation-prime generate /tmp/prime-12.json --output /tmp/prime-data
creation-prime fit /tmp/prime-12.json --train /tmp/prime-data/train.csv \
  --validation /tmp/prime-data/validation.csv --test /tmp/prime-data/test.csv \
  --output /tmp/prime-model.pt --report /tmp/prime-fit.json
creation-prime predict /tmp/prime-model.pt /tmp/prime-data/test.csv \
  --solver anderson --output /tmp/prime-predictions.csv
creation-prime diagnose /tmp/prime-model.pt --output /tmp/prime-diagnostics.json
```

Wide CSV files use `<node>.input.<coordinate>` and `<node>.state.<coordinate>`, with zero-based coordinates. Drives are required. Training targets may be blank for unobserved coordinates, with at least one measured target per training row. To clamp measured states with `predict`, use a separately prepared CSV with blanks for states you want inferred. Normal `predict` reads only input columns. Use `creation-prime complete MODEL CALIBRATION_CSV INPUTS_CSV --observation-variance VARIANCE --output OUTPUT_CSV` for noisy measurements. Supply a calibration file independent of the fit and prediction rows. The output contains posterior means and approximate variances.

For separate node tables, `creation-prime synchronize GRAPH MANIFEST --output DIRECTORY` joins on `episode,tick`. Each table uses `input.0`, `input.1`, and so on, and optional `state.0`, `state.1`, and so on. The manifest maps each node ID to one relative CSV path under `tables`. It can also declare complete episode-level `assignments` for `train`, `validation`, and `test`. Strict mode requires identical keys, and `--join inner` uses the intersection with a row-loss audit. No episode crosses partitions.

### Reproduce the experiments and report

```bash
python examples/local_episode_pipeline.py --output /tmp/prime-local
python scripts/run_studies.py --quick --output /tmp/prime-smoke
python scripts/run_studies.py --output /tmp/prime-full
python scripts/run_topology_matrix.py --workers 3
python scripts/package_topology_matrix.py
python scripts/export_browser_bank.py
python scripts/audit_integration.py --write
node --test website/tests/*.test.mjs
bash report/build-integrated.sh
```

The original research snapshot includes its own inventory and checkpoint audit. The integrated audit verifies the imported proposal and report hashes, regenerates scores from all 24 trained checkpoints, and recomputes the joint statistical tests. [Original inventory](results/source-inventory.json) · [Original checkpoint audit](results/checkpoint-audit.json)

The quick suite checks entry points at a reduced training budget. Use the full suite for accuracy comparisons. `run_studies.py --help` documents per-study selection. The PDF build reads the checked-in results and requires Pandoc, XeLaTeX, DejaVu Serif, DejaVu Sans, DejaVu Sans Mono, and Latin Modern Math. It produces the report's plots and tables from JSON and CSV. Trained checkpoints use PyTorch's weights-only loader.

## Proposal references and scope

The finite implementation covers SDNC and LOOM equilibria, CrossDL derivatives, WormPropagation as mathematical adjoint walks, finite versions of architecture transfiguration and higher-order links, multi-domain observations, and the LEM1/LOOM/LAGIM/LEM2 feedback architecture. The report maps these features to the proposal pages and identifies open research directions. The measured accuracy comes from synthetic systems, with separate local CSV workflows. Broader omni-intelligence, unbounded networks, and applications without specified data or evaluation protocols remain research proposals. [Technical report](report/Creation-Construction-Cycle-PRIME.pdf)

- [Creation Construction Cycle 2 PRIME](<CREATION_CONSTRUCTION_CYCLE_2_PRIME (1).pdf>)
- [Creation Construction Cycle 2](<CREATION__CONSTRUCTION_CYCLE_2 (1).pdf>)
- [CrossDL Derivatives](<CROSSDL_DERIVATIVES (2).pdf>)
- [Creation Notes, Expanded Proposal Style](<Creation Notes - Expanded Proposal Style.pdf>)
- [WormPropagation PRIME](<WORMPROPAGATION_PRIME (1).pdf>)
