# Results at a glance

The Creation Construction Cycle PRIME documents propose systems of data nodes whose interlinks form coupled equations. This implementation turns those equations into trainable finite graphs, checks the sensitivity of their equilibria, and evaluates graph changes, observation choices, and learned interlinks on held-out scenarios. State widths, node counts, link identities and depths, and the aggregation trees are all part of the input specification. The experiments vary the topology as well as the number of data nodes.

| Question | Measured answer |
| --- | --- |
| How low was the primary inference error? | NRMSE 0.0121–0.0839 across 12 independent graph/seed fits. The largest upper endpoint of the per-run 95% bootstrap interval was 0.0886. |
| How did the graph compare to controls? | Paired tests favor the graph over local and ridge controls in all 12 runs and over the dense control in 8. The dense control wins 3 descriptive comparisons and 1 is unresolved. |
| Did the parameters move? | All 5,474 trainable scalars moved by more than \(10^{-8}\) and finished above that magnitude. All 1,264 effective bounded weight entries, including 504 interlink entries, moved by more than \(10^{-8}\). |
| Do the learned links carry signal? | Removing their messages raises NRMSE from 0.0190–0.0645 to 0.1711–0.4560 over six seed-7 checkpoints. |
| What did graph growth cost? | With the same expanded graph and fitting budget, transferred weights lower NRMSE from 0.3690 to 0.2664. The primary suite goal is 0.15. |
| Does calibration travel across drive regimes? | 90% simultaneous interval coverage was 82.8–94.4% on matched drives and 22.8–72.8% on larger drives. |

The empirical results use generated observations and known synthetic systems. Local CSV input is supported. Claims about observed organization, general intelligence, real market forecasts, or physical measurements would need corresponding validation data and acceptance criteria.

# Source coverage and executable scope

The repository contains five proposal PDFs totaling 237 pages. Page references below are PDF page numbers. The files remain available in the repository root.

| Proposal and pages | Finite implementation and evidence |
| --- | --- |
| *Creation Construction Cycle 2 PRIME*, pp. 1–16 and 17–34 | Recursive aggregation trees, sampled observations across domains, edge promotion, controllable graph size, cost-sensitive switching, and sequential forecasting. Examples and studies are exposed through `configure`, `promote`, `lift`, `sense`, `temporal`, and `switch`. |
| *Creation Construction Cycle 2*, pp. 1–10 and 14–24 | Variation and selection of computational configurations, limited observation budgets, repeated episodes, and finite simulation. The assembly race selects by validation error and the sensing planner selects observations by target uncertainty and movement cost. |
| *CrossDL Derivatives*, p. 1 and pp. 2–110, 111–114 | Implicit gradients compute the simultaneous linear response represented by the repeated substitutions. Independent unrolled, double-precision finite-difference, truncated-walk, and sampled-walk evaluations cross-check the gradient. Sequential studies make the later forecasting idea testable. |
| *Creation Notes – Expanded Proposal Style*, pp. 1–3, 5–7, 12–22 | Finite SGD/FPI, RQI diagnostics, architecture transfiguration, mixed aggregation, neural sensor encoders, and LEM1/LOOM/LAGIM/LEM2 roles. The four-role cycle is tested as a heterogeneous graph with 9 nodes and 21 links. |
| *WormPropagation PRIME*, pp. 1–2 and 14–36 | Directed derivative walks and local sensitivity, finite state inference, higher-order links, selection, sensing, and temporal control. The gradient diagnostic compares deterministic truncation and importance-sampled walks on the same local Jacobian. |

The original documents also discuss generalized omni-intelligence, unbounded architectures, universal recovery of unknown physical laws and scaling, and domain-specific applications without a runnable specification or data. Those remain open research directions. Finite experiments here supply testable instances of the corresponding mathematical ideas. The inherited CrossDL, Prime Solution, Prime Team, and Prime Adaptation libraries provide additional equilibrium, field reconstruction, team sensing, and adaptation tools. The new `creation_prime` package and recorded experiments are the focus of this report.

# Configurable equilibrium graphs

![Six configured graph families. Labels show directed interlink counts and arrows show the flow of state messages.](figures/01-topologies.png){width=93%}

Each named data node declares a local drive \(u_i\) and state \(x_i\). A directed link sends a learned message \(M_{ji}(x_j)\) through a bounded linear map or bounded multilayer stack. A node combines incoming link messages with its exogenous drive using a recursive tree. Tree operators include concatenation followed by an optional projection, sum, mean, and convex gated or context-attention pooling. A final bounded map and one-Lipschitz activation blends yield a mapping \(F_\theta\). Linear, feed-forward, convolutional, recurrent, and attention encoders process exogenous drives. Concatenation allows different widths, and addition requires compatible shapes. A shared weight group ties compatible link stacks under an explicit group name. Parallel links carry separate identities and self-links are allowed.

Let \(g_b\) be a bound on the sensitivity of a branch to its inputs in the infinity norm. A concatenation has sensitivity at most the maximum of its children. For a sum, the bound is the sum of the children’s sensitivities. Mean divides the sum by arity, and fixed-context convex gates use the maximum as an upper bound. Each bounded affine layer has maximum absolute row sum at most its declared cap. A node's bound follows by composition through the tree and the output nonlinearity. Since attention and gates depend on the exogenous context, their weights stay fixed when taking the state derivative. If the maximum node bound is \(q<1\), Banach's fixed-point theorem gives a unique state for each finite drive vector. The solver returns a residual-based error bound

\[
\|x-x^*\|_\infty \leq \frac{\|F_\theta(x,u)-x\|_\infty}{1-q}.
\]

Picard iteration is the reference solver. Damping gives a contraction bound of at most \(1-\eta+\eta q\) for \(0<\eta\leq1\). The Anderson solver protects acceleration by checking the fixed-point residual and falling back to a Picard update. An exact measurement can clamp a coordinate, which makes that row constant and preserves the global upper bound. The certificate bounds how far the numerical state is from the fitted equilibrium, separately from how far that equilibrium is from a test label.

The graph format scales to finite node counts subject to available memory. The explicit backend follows the declared link and merge tree. The packed backend groups compatible links, combines their matrix operations, and keeps the state, parameter and output layout identical. The largest performance example here uses 128 nodes. `promote` builds a directed line graph or a complete second-order graph from original links with a space guard. `edit` applies a graph specification change, verifies node/link shapes and contraction, and can initialize a compatible model from previous tensors in Python. Adding, removing, and reordering nodes or links is supported. Compatible encoders and changes to concatenation slots are handled by compatibility checks.

# CrossDL gradients and WormPropagation

At equilibrium, with \(J=D_xF_\theta(x^*,u)\), implicit differentiation gives

\[
(I-J)D_\theta x^*=D_\theta F_\theta,\qquad
(I-J^\top)\lambda=\nabla_x L,\qquad
\nabla_\theta L=(D_\theta F_\theta)^\top\lambda.
\]

Because \(\|J\|_\infty\leq q<1\), the transpose iteration contracts in the dual 1-norm. The Neumann expansion \(\lambda=\sum_{k=0}^{\infty}(J^\top)^k\nabla_xL\) separates directed derivative walks by length. Keeping terms through length \(K\) leaves a 1-norm error at most \(q^{K+1}\|\nabla_x L\|_1/(1-q)\). The importance sampler chooses a geometric walk length, chooses outgoing contributions with probabilities proportional to absolute Jacobian weight, and corrects for sampling probabilities while preserving coefficient sign. This is unbiased in expectation for the convergent series. Monte Carlo error depends on local weights and the proposal. The measured standard errors and deterministic reference are included in the JSON diagnostics.

![Contraction bounds, measured local spectra and gradient error diagnostics.](figures/04-stability.png){width=92%}

Four checkpoints give maximum tested central-difference discrepancies of \(3.51\times10^{-11}\) to \(1.19\times10^{-10}\) in double precision. Checks compare representative coordinates. RQI estimates a local eigenpair, which can depend on initialization, shift, and spectral structure. The checked global norm certificate remains the acceptance criterion. The code also computes a full local eigenvalue diagnostic for these small cases, independently of RQI.

# Primary inference and fitted parameters

For each graph and seed, the teacher, model initialization, and data random streams are separate. The training, validation, and test partitions have 880, 160 and 320 samples. Training labels have additive Gaussian noise of standard deviation 0.002. Validation and test labels come from the clean equilibrium. Baselines are the training mean, the checkpoint before learning, node-local MLPs, global ridge, and a dense nonlinear MLP. Warm-up minimizes measured equation error, then equilibrium refinement differentiates the inferred state. The validation score selects the checkpoint. Adam is the default and the training command also supports SGD. The test set is evaluated after checkpoint selection.

![Paired test inference across sizes, aggregation families and sensor encoders.](figures/02-inference.png){width=97%}

The primary metric is \(\sqrt{\mathrm{MSE}_{\mathrm{model}}/\mathrm{MSE}_{\mathrm{mean}}}\). The target is 0.15. The top end of the observed NRMSE range corresponds to 8.39% of the training-mean predictor's RMSE. The same test rows were scored for every baseline in each run. The appendix includes per-seed NRMSE, absolute RMSE, bootstrap intervals and a one-sided paired sign-flip test family of 36 comparisons, adjusted by Holm. Bootstrap resampling is over test scenarios within a fitted run. These estimates characterize conditional test variation for the fitted teachers and seeds, with no population guarantee over future graph families.

![Learning curves and distributions of parameter displacement from initialization.](figures/03-training.png){width=93%}

Every primary trainable tensor is audited per scalar, using both displacement and final magnitude at tolerance \(10^{-8}\). History, per-tensor minima and norms are stored with each fitted run. Effective weights are checked after the row constraint, which can change the relation between raw and applied weights. All 8,584 learned translator scalars in the separate path study also pass both thresholds. Identifying individual physical coefficients would require additional evidence beyond parameter movement and prediction accuracy. Sparse discovery intentionally encodes absent support as zero. Tabular Q diagnostics count visited and updated entries separately from unvisited entries.

# Changes to graph size, link support and architecture

## Topology growth and assembly

The expansion study changes a 5-node teacher to a 7-node graph while preserving a compatible teacher subgraph. The expanded students share the same graph, observations, and training budget. Transfer initializes compatible encoders, links, and readout pieces from the smaller graph and learns the rest. The paired test scenario MSE gain is 0.01079, with bootstrap interval [0.00986, 0.01177]. The transfer result remains above the main suite's NRMSE objective. This protocol tests supervised adaptation to a changed graph, where fewer labels and different conditions make the primary reference goal harder to reach.

The architecture race gives candidate topologies, merge operators and message depth a small budget, then continues candidates with lower validation error. It selects a dense layout for both 5 and 8 nodes in the reported runs. The race records validation results and survivor budgets for each candidate. The promoted candidate receives a final held-out score. The implementation also supports a user-supplied directed topology and independent applications of edits.

## Unknown support and translated routes

Sparse interlink recovery uses \(\operatorname{atanh}(x_i)\) as a response in a calibrated scalar tanh system. The drives and intercept are residualized before sparse fitting of incoming state terms. FISTA fits an L1 path, stability projection bounds the fitted rows, and validation picks the penalty. Holdout NRMSE ranges from 0.00147 to 0.00289 and thresholded support F1 from 0.80 to 1.00 across three networks. State accuracy alone leaves differences in support.

![Interlink weight recovery and prediction quality for three generated systems.](figures/06-link-recovery.png){width=95%}

Each route translator learns a nonlinear mapping between adjacent data domains. At inquiry time a finite path search generates simple routes under hop and candidate limits. Predictions compose the fitted maps, and independent validation examples choose a route without viewing test scores. Networks with 5, 9 and 15 nodes have 10, 18 and 30 fitted translators. The trace records direct, chosen, and alternate route outcomes when available. A route across multiple nodes can accumulate approximation error. In an arbitrary input graph, a pair of endpoints may be disconnected or unreachable within the declared budget.

![Architecture selection and finite learned inquiry paths.](figures/10-selection.png){width=94%}

## Transfiguration and four-role feedback

Architecture transfiguration switches among fitted configurations in a stream with hidden regimes, noisy hints, and a fee per switch. The mean held-out objective is 0.25972 for a fixed graph, 0.09211 for the hint and learned unfiltered tabular policy, and 0.06745 for the Bayesian filter. The finite belief tree scores 0.06773, filtered tabular Q 0.06883 and deep Q 0.06828. The optimizer has finite-horizon costs and a noisy-state belief. Its simulations, empirical calibration, and finite planning horizon can create differences with the held-out objective. The hidden-regime reference scores 0.00558 with direct access to the hidden regime.

![Switching-policy costs and one held-out sequence of hidden and chosen layouts.](figures/05-switching.png){width=94%}

The four-role tetrahedron combines LEM1 sensing, LOOM equilibrium data nodes, LAGIM context, and LEM2 prediction through reversible finite feedback relationships. The runnable adapter uses role-labelled graph nodes with different drive widths, state widths, encoders, and merge operators. Its held-out NRMSE is 0.03481 on 320 scenarios. The topology and fitted checkpoint are both included. These role labels are finite realizations of the document's named architecture.

# Time, sensing and second-order links

A two-lag state augments the exogenous input at every node. At test time a 14-step recursive rollout starts with two measured states and then uses the model's previous predictions. On a 4-node ring the rollout MSE is \(6.47\times10^{-5}\), against \(6.59\times10^{-4}\) for a regularized vector autoregression. On an 8-node clustered graph the MSE is \(4.29\times10^{-4}\), against \(7.08\times10^{-4}\) for the autoregression. The included persistence baseline starts from the same history.

![Limited-budget graph transfer and recursive forecast error by lead.](figures/07-growth-temporal.png){width=96%}

The sensing experiment models a traversing observer with noisy measurements and a cost for movement. A Gaussian prior is estimated from independent training observations. The planner favors nodes that lower uncertainty about a hidden target set while obeying directed travel links. On 5, 9, and 15 nodes, finite lookahead beats random and stationary observation on MSE in all three cases. Greedy observation beats lookahead in two of the three cases. Costs and path examples make this behavior inspectable.

In the interlink-lift study a base edge becomes a data node whose state is a vector of regression coefficients. A second-order link indicates which base edges can provide contextual observations. Independent prior episodes estimate how coefficient vectors covary across the lifted graph. At test time only a budgeted subset of noisy coefficient observations is used to predict the output of a withheld interlink on new drive values. Active MSE is 0.00291–0.00348 over graph sizes 12, 20 and 30. It beats random selection in all three recorded cases. The base-4 score is close to the simple nearest-link baseline.

![Traversal policies and active prediction of a withheld first-order interlink.](figures/08-observation.png){width=96%}

# Robustness and resource checks

Split-conformal rectangles use an independent calibration sample and the maximum standardized absolute residual across state coordinates. Exchangeability between calibration and future data is the condition for the finite-sample simultaneous coverage statement. The expanded-drive experiment scales the held-out drive standard deviation from 0.9 to 1.6. The coverage drop shows why the primary benchmark and matched calibration should be read within the generated regime.

![Predictive calibration under drive shift and sensitivity to removal of learned messages.](figures/09-robustness.png){width=96%}

A separate sparse-measurement test compares rigid clamping against Gaussian residual conditioning. Calibration uses the fitted graph's errors on independent rows with partially missing labels. Pairwise covariance is shrunk and projected positive definite before conditioning on available coordinates and their observation variances. The scoring mask excludes all measured coordinates. Across 12 tested checkpoint/measurement combinations, posterior mean squared error on hidden coordinates falls by approximately 2–20% relative to the same equilibrium with no measurements. Rigid clamping sometimes increases error. Approximate marginal intervals from the residual law are tracked separately from simultaneous conformal rectangles.

![Hidden-coordinate error using sparse state measurements and a residual calibration model.](figures/12-conditioning.png){width=96%}

An end-to-end CSV example joins 1,250 shuffled observations from three domains by episode and tick. It holds out 25 of 125 episodes for the synchronized test split and 25 for validation. The fitted model scores 0.0856 NRMSE on measured held-out states and 0.0867 on 350 fresh clean rows. Those fresh episodes are also used to test sparse observation completion, with a separate 320-row calibration set. Conditioning lowers hidden-coordinate MSE by 4.4%. A paired bootstrap over the 35 independent episodes gives an MSE improvement interval of \(4.61\times10^{-6}\) to \(1.35\times10^{-5}\). The bootstrap preserves within-episode dependence.

All-message ablation zeroes message tensors at inference while holding each fitted model's local drive path fixed. This intervention measures how much those fitted models rely on their learned interlinks. Individual-edge ablations are also saved. Packed interlink execution produces predictions within \(5.96\times10^{-8}\) and gradients within \(1.86\times10^{-9}\) of the explicit backend on the tested CPU cases. Median inference speedup of 1.06–1.32× depends on batch shape, compatibility grouping, process load and hardware. Raw repeats and iteration counts are recorded.

![Explicit and packed interlink execution across the tested graph sizes.](figures/11-execution.png){width=93%}

# Reproducing and using the results

Install the package with the report dependencies, then run the suite and verification tests.

```bash
python -m pip install -e '.[report]'
python scripts/run_studies.py --output /tmp/prime-repro
python -m unittest discover -s tests -v
bash report/build.sh
```

The `--quick` mode checks the major entry points with reduced budgets. Use the full suite to reproduce the reported accuracy. The report build uses Python, Matplotlib, Pandoc, XeLaTeX, and the fonts listed in `report/build.sh`. It generates tables from the checked-in results. The repository README lists examples for configuring or editing a graph, synchronizing observation files by episode and tick, fitting with local data, solving, and checking gradients. All 12 primary fits were retrained from their stored specifications and reproduced exactly the scores recorded for each baseline on the reported CPU software stack.

Primary results are in `results/benchmark`, including one error per method and held-out scenario, all 12 checkpoints, model topology, parameter audits, training curves, and the correction for multiple tests. Other subdirectories store their experiment records, full episode or candidate results where relevant, and the learned artifacts that correspond to the reported results. Synthetic datasets can be regenerated deterministically from graph definitions and seeds. Checkpoint files use the weights-only PyTorch load path.

The most important limits are finite synthetic data, small numbers of independent fitted teachers, and the fitted equilibrium model used to generate the target cases. The 0.15 criterion applies to the primary reference suite and is separate from adaptation, shifted inputs, or sensing measures. The runtime is single-machine CPU and tested at 128 nodes for backend equivalence and performance. Sparse identification specializes to the declared scalar tanh equations. More general interlink discovery requires stronger observations and validation criteria. A graph can fit a generated experiment well while allowing multiple parameterizations with similar predictions.
