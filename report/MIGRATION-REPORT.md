# Cycle 23 results

This release combines the finite equilibrium implementation, interactive dark explorer, and portable fitted models from the three source repositories. It adds channel-aligned migration and compares that procedure with two controls on node additions, node removals, and interlink replacements. Each experiment changes the graph after training a donor model.

| Evidence | Observed result |
| --- | --- |
| New edited graphs | 12 configurations and 3,840 distinct held-out scenarios. |
| Aligned inference NRMSE | 0.00331–0.01994. Largest per-case 95% upper endpoint 0.02086. |
| Mean NRMSE across edited graphs | 0.04743 from scratch, 0.01274 with strict reuse, and 0.01079 with alignment. |
| Baseline comparisons | Alignment wins all 12 paired comparisons against each control after Holm adjustment. |
| Learning audit | All 8,832 trainable values in the 36 edited fits moved and finished above \(10^{-8}\). |
| Portable migration models | 36 new exports, 11,520 paired CPU executions, and 288 clamped parity checks. |

## Reusing learned channels across edits

Let each unprojected concatenation expose its leaves in input order. A channel identity records the full directed interlink description, source state width, coordinate within its message, and occurrence among repeated leaves. The algorithm copies entire compatible modules first. For a changed concatenation, it copies the surviving columns of the first layer's effective bounded matrix to the corresponding new positions. The bias and remaining compatible readout layers are copied with the columns. New columns start at zero, so they contribute only after learning. Removed columns disappear. This preserves an unchanged readout under permutation and preserves the retained readout contribution when new inputs have zero coefficients.

The sum of copied absolute coefficients in a row is bounded by the source cap, and the new topology must satisfy the existing global contraction checks. A change to a genuinely different aggregation operation or a projected branch uses strict whole-module compatibility. The mathematical preservation claim applies to the transplanted message-to-readout map. After removing nodes or activating new edges, the global equilibrium can change.

## Controlled graph variation

The starting systems are bidirectional rings with 6 or 10 nodes, with two seeds per size. The expansion adds two nodes of different state or drive width and four links. The contraction deletes two nodes plus their incident interlinks and adds two connecting links. The rewiring replaces two interlinks while keeping both node and link counts fixed. All three treatments use exactly the same target graph, 320 training rows, 144 validation rows, 320 independent test rows, and 184 optimization steps per case. Validation chooses checkpoints. The target teacher inherits compatible roles, activates new channels, and independently perturbs learned tensors. Across the twelve cases, that design moves surviving teacher states by 0.0245–0.0827 RMSE on matched drives.

![Edited ten-node source graphs. Blue arrows mark new interlinks and blue nodes mark newly added data nodes.](figures/15-edited-graphs.png){width=97%}

The controls start from random weights or copy unchanged modules. Alignment has the lowest held-out NRMSE in each case. Its mean NRMSE is about 77% lower than cold initialization and 15% lower than strict reuse. Paired tests compare squared errors on identical scenarios. Holm adjustment covers all 24 comparisons, and the largest adjusted p-value is 0.002. The figure reports per-case paired bootstrap intervals. The conclusions apply to role-preserving synthetic edits. Abrupt changes to the meaning of surviving nodes or to the data-generating mechanism require separate tests.

![Paired gains in test mean squared error across all edits. Each point uses 320 matched scenarios.](figures/16-paired-migration-gains.png){width=95%}

![Validation trajectories for the ten-node donor and seed 101. The dashed marker identifies the transition from equation fitting to implicit refinement.](figures/17-migration-validation.png){width=95%}

The evaluation reconstructs the actual post-transfer starting state for each checkpoint and tests displacement from both that state and the corresponding cold initialization. The smallest observed displacement after initialization is \(4.26\times10^{-6}\). The audit establishes numeric movement and final magnitude. Determining whether every coefficient is independently identifiable requires additional evidence.

## Reproducibility and explorer

The web explorer adds a topology migration view and runs all 36 edited checkpoints with the same portable engine used for the inherited 25 models. JavaScript and PyTorch float64 were compared on the 3,840 distinct held-out inputs for all three treatments, giving 11,520 paired executions. The maximum absolute state difference was \(2.56\times10^{-13}\), including differences from independent stopping iteration choices. With clamped observations, the maximum difference was \(2.17\times10^{-13}\). The research package includes every frozen scenario loss, corrected test, checkpoint, graph specification, and reproduction script used for the new study.

The inherited Cycle 22 results and original studies follow. They use separate protocols and retain their original reported metrics.
