# Integrated results

This release combines the configurable equilibrium software in *Creation-CCycleI-2-PRIME* with the dark interactive research explorer in *Ali-Al-Habsyi.github.io*. The web interface now runs the trained multi-coordinate models and presents a new, independently fitted topology matrix. The two benchmark suites have 24 fits and 7,680 held-out synthetic scenarios in total.

| Measure | Combined result |
| --- | --- |
| Test normalized RMSE | 0.0101–0.0855 across 24 fits. All pass the 0.15 target. |
| Largest upper endpoint of a per-fit 95% bootstrap interval | 0.0904. |
| Holm-adjusted paired wins | 24 of 24 against local and ridge controls, and 17 of 24 against the dense MLP. |
| Checkpoint parameter movement | 8,862 of 8,862 trainable scalars both moved and ended above absolute magnitude \(10^{-8}\). The smallest move was \(6.94\times10^{-5}\). |
| Trained models executed by the website | 25, including the separate four-role tetrahedron case. |
| JS versus PyTorch float64 | Maximum state difference \(2.78\times 10^{-13}\) across 8,000 inputs. |
| Conditioned prediction parity | Maximum difference \(2.22\times 10^{-13}\) across 200 clamped scenarios. |

## Topology matrix

The new experiment crosses star and directed acyclic graphs at 7, 13, and 21 nodes, with two independent seeds per cell. Stars are bidirectional around a hub. The acyclic graphs send messages to the next one or two nodes in index order. Each family uses two state coordinates, three drive coordinates, shared two-layer interlink stacks, and exogenous attention for multi-input aggregation. The training schedule is fixed across the study. Each fit has 880 training observations, 160 validation observations, and 320 held-out scenarios generated independently for its teacher. The density and arrangement differ across graph families. At the same node count the two sets have similar link totals, and the fitted teacher parameters differ across runs.

![Directed topology patterns and new held-out results. Dots mark separate seed fits and lines connect their means.](figures/13-topology-matrix.png){width=97%}

The new runs score 0.0101–0.0855 NRMSE. A star with seven nodes and an acyclic graph of the same size each have one seed where the dense MLP has lower error. The corresponding 13- and 21-node comparisons favor the graph in both configurations and both seeds. The graph advantage depends on the realized teacher and the available observations. Combined tests compare paired scenario errors against the local, ridge and dense controls and adjust the full family of 72 comparisons with Holm's procedure. Per-fit bootstrap intervals describe conditional predictive error for each case. These generated examples assess graph classes and sizes, so the study leaves open performance for graphs with latent, misspecified or changing data-generating mechanisms.

## Portable fitted inference

The exporter reconstructs each saved PyTorch model, casts its learned tensors to double precision, evaluates the row normalization on interlink weights, and writes a versioned JSON representation. Sharing identifiers tie exported blocks to multiple edges. Linked trees preserve concatenation, sum, mean, learned gating, context attention and optional projections. Node encoders implement affine, feed-forward, convolutional, GRU and temporal-attention transforms. The browser solves the coupled vector map from those trained weights and accepts optional coordinate measurements. The website's Graph lab continues to expose a configurable scalar teaching model for building custom topologies. Its Checkpoint inference page runs the fitted models on the published graph.

The JavaScript solver recomputes an infinity-norm sensitivity bound from the normalized affine layers and recursive aggregation, compares it with the declared graph bound, and uses the larger value. The stopping test is \(\lVert F(x,u)-x\rVert_\infty/(1-q)\le\varepsilon\). A clamped output row is constant, which preserves the same upper bound. The prediction program computes an inference result. Training, implicit gradients, and graph adaptation remain in the Python library.

![Checkpoint parity by graph size and the smallest weight displacement per audited fit.](figures/14-cross-runtime.png){width=95%}

Cross-runtime checks cover the 24 benchmark fits and the separate tetrahedron model. Each of the 8,000 held-out drives uses a regenerated teacher target, the published float32 checkpoint prediction, and a float64 prediction. The package also compares one map evaluation at a non-equilibrium state for each drive and repeats the solve under partial measurement on 200 scenarios. The same JavaScript engine runs in Node and the website. The float64 comparison uses a \(10^{-12}\) stopping tolerance. The maximum map difference is \(3.33\times 10^{-16}\). Differences with published float32 solves are larger because precision and stopping tolerance both differ. The largest NRMSE difference between recorded float32 and JavaScript scores is approximately \(8.4\times 10^{-8}\).

The imported experimental evidence follows. Its figures, numbers and provenance refer to the original six-family suite and the original additional studies. The integration appendix follows the original numerical appendix.
