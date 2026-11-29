import { format, label } from "./ui.mjs?v=3";

export const figure = {
  topology: "01-topologies.png",
  inference: "02-inference.png",
  training: "03-training.png",
  stability: "04-stability.png",
  switching: "05-switching.png",
  recovery: "06-link-recovery.png",
  temporal: "07-growth-temporal.png",
  sense: "08-observation.png",
  robustness: "09-robustness.png",
  selection: "10-selection.png",
  packed: "11-execution.png",
  conditioning: "12-conditioning.png",
};
const percent = (v) => `${(100 * v).toFixed(1)}%`;
const nrmse = (x) => x.normalized_rmse;
const range = (items, map, render = format) => {
  const values = items.map(map);
  return `${render(Math.min(...values))}–${render(Math.max(...values))}`;
};
const entries = (x) => Object.entries(x);

export function studyCards(s) {
  return [
    {
      id: "growth",
      title: "Graph expansion",
      tag: "Adaptation",
      figure: figure.temporal,
      description:
        "Compare transferred interlink weights and cold initialization when the topology grows.",
      impact: `${s.growth.graph_change.before_nodes} → ${s.growth.graph_change.after_nodes} nodes`,
      columns: ["Initialization", "Initial NRMSE", "Held-out NRMSE"],
      rows: entries(s.growth.retrained_models).map(([key, result]) => [
        label(key),
        nrmse(result.initial),
        nrmse(result.after_training),
      ]),
    },
    {
      id: "identification",
      title: "Interlink recovery",
      tag: "Structure",
      figure: figure.recovery,
      description:
        "Recover sparse directed links from calibrated observations and compare the inferred support with the teacher.",
      impact: `${range(Object.values(s.identification), (v) => v.test_selected.edge_recovery_at_0_03.f1)} support F1`,
      columns: ["Setting", "State NRMSE", "Support F1"],
      rows: entries(s.identification).map(([key, r]) => [
        label(key),
        nrmse(r.test_selected),
        r.test_selected.edge_recovery_at_0_03.f1,
      ]),
    },
    {
      id: "switch",
      title: "Architecture switching",
      tag: "Adaptation",
      figure: figure.switching,
      description:
        "Replay a hidden-regime study with noisy hints, switching fees, Q-learning and Bayesian control.",
      impact: `${format(s.switch.held_out_cost.filter.mean_cost)} Bayesian filter cost`,
      columns: ["Control policy", "Held-out objective"],
      rows: entries(s.switch.held_out_cost).map(([key, r]) => [
        label(key),
        r.mean_cost,
      ]),
    },
    {
      id: "temporal",
      title: "Recursive forecasting",
      tag: "Inference",
      figure: figure.temporal,
      description:
        "Compare multi-step rollout error for graph inference, regularized autoregression and persistence.",
      impact: `${Object.values(s.temporal)[0].lead_steps} recursive forecast leads`,
      columns: ["Graph", "Model", "Mean squared error"],
      rows: entries(s.temporal).flatMap(([key, r]) =>
        entries(r.accuracy).map(([method, test]) => [
          label(key),
          label(method),
          test.mse,
        ]),
      ),
    },
    {
      id: "sensing",
      title: "Active observation",
      tag: "Inference",
      figure: figure.sense,
      description:
        "Select where to measure next under a directed movement budget and compare observation policies.",
      impact: `${Object.keys(s.sensing).length} graph sizes`,
      columns: ["Graph", "Policy", "Mean squared error"],
      rows: entries(s.sensing).flatMap(([key, r]) =>
        entries(r.test).map(([policy, test]) => [
          label(key),
          label(policy),
          test.mse,
        ]),
      ),
    },
    {
      id: "lift",
      title: "Second-order interlinks",
      tag: "Structure",
      figure: figure.sense,
      description:
        "Lift each first-order interlink into a data node, then predict a withheld interlink from limited observations.",
      impact: `${range(Object.values(s.lift), (r) => r.lifted_nodes)} interlink nodes`,
      columns: ["Base graph", "Lifted nodes", "Active MSE", "Random MSE"],
      rows: entries(s.lift).map(([key, r]) => [
        label(key),
        r.lifted_nodes,
        r.metrics.active.prediction_mse,
        r.metrics.random.prediction_mse,
      ]),
    },
    {
      id: "observations",
      title: "Sparse-state conditioning",
      tag: "Inference",
      figure: figure.conditioning,
      description:
        "Use measured coordinates to refine hidden states with independently calibrated residual covariance.",
      impact: `${Object.values(s.observations).reduce((n, r) => n + Object.keys(r.results).length, 0)} checkpoint and measurement combinations`,
      columns: [
        "Checkpoint",
        "Measurement setting",
        "Prior MSE",
        "Conditioned MSE",
      ],
      rows: entries(s.observations).flatMap(([key, r]) =>
        entries(r.results).map(([name, test]) => [
          key,
          label(name),
          test.mse.unconditioned,
          test.mse.conditional,
        ]),
      ),
    },
    {
      id: "uncertainty",
      title: "Uncertainty under shift",
      tag: "Inference",
      figure: figure.robustness,
      description:
        "Compare simultaneous split-conformal coverage on matched drives and larger unseen drive scales.",
      impact: `${range(Object.values(s.uncertainty), (r) => r.results.expanded_drive_scale.simultaneous_coverage, percent)} shifted coverage`,
      columns: ["Checkpoint", "Matched coverage", "Shifted coverage"],
      rows: entries(s.uncertainty).map(([key, r]) => [
        key,
        percent(r.results.matched.simultaneous_coverage),
        percent(r.results.expanded_drive_scale.simultaneous_coverage),
      ]),
    },
    {
      id: "ablation",
      title: "Interlink ablation",
      tag: "Structure",
      figure: figure.robustness,
      description:
        "Set messages to zero at inference and measure how the fitted equilibrium depends on them.",
      impact: `${Object.keys(s.ablation).length} checkpoint ablations`,
      columns: ["Checkpoint", "Intact NRMSE", "Zeroed-message NRMSE"],
      rows: entries(s.ablation).map(([key, r]) => [
        key,
        nrmse(r.intact),
        nrmse(r.all_messages_zeroed),
      ]),
    },
    {
      id: "assembly",
      title: "Architecture selection",
      tag: "Adaptation",
      figure: figure.selection,
      description:
        "Allocate more training to promising candidates using successive halving and validation scores.",
      impact: `${Object.keys(s.assembly).length} candidate banks`,
      columns: ["Nodes", "Promoted architecture", "Held-out NRMSE"],
      rows: entries(s.assembly).map(([key, r]) => [
        key,
        label(r.winner),
        nrmse(r.held_out_selected),
      ]),
    },
    {
      id: "routes",
      title: "Cross-domain routing",
      tag: "Structure",
      figure: figure.selection,
      description:
        "Compose learned translators along directed paths and choose the path on validation examples.",
      impact: `${range(Object.values(s.routes), (r) => r.links)} learned interlinks`,
      columns: ["Setting", "Links", "Moved scalars", "Nonzero scalars"],
      rows: entries(s.routes).map(([key, r]) => [
        label(key),
        r.links,
        r.changed_scalars,
        r.nonzero_scalars,
      ]),
    },
    {
      id: "packing",
      title: "Packed execution",
      tag: "Execution",
      figure: figure.packed,
      description:
        "Group compatible weight matrices and compare CPU runtime, predictions and gradients.",
      impact: `Up to ${Math.max(...Object.values(s.packing).map((r) => r.nodes))} nodes`,
      columns: [
        "Graph",
        "Explicit median (ms)",
        "Packed median (ms)",
        "Prediction delta",
      ],
      rows: entries(s.packing).map(([key, r]) => [
        label(key),
        1000 * r.median_seconds_explicit,
        1000 * r.median_seconds_packed,
        r.equivalence.max_prediction_error,
      ]),
    },
    {
      id: "diagnostics",
      title: "Stability and derivative walks",
      tag: "Execution",
      figure: figure.stability,
      description:
        "Compare global contraction bounds with local spectra and audit CrossDL implicit gradients.",
      impact: `${Object.keys(s.diagnostics).length} checkpoint diagnostics`,
      columns: [
        "Checkpoint",
        "Global bound",
        "Local spectral radius",
        "Fixed-point residual",
      ],
      rows: entries(s.diagnostics).map(([key, r]) => [
        key,
        r.certified_global_bound,
        r.local_spectral_radius,
        r.fixed_point_residual,
      ]),
    },
    {
      id: "tetrahedron",
      title: "Four-role tetrahedron",
      tag: "Structure",
      figure: figure.topology,
      description:
        "Explore a feedback graph connecting LEM1 sensing, LOOM equilibrium, LAGIM context, and LEM2 prediction.",
      impact: `${s.tetrahedron.data_nodes} nodes · ${s.tetrahedron.edges} links`,
      columns: ["Setting", "Held-out NRMSE", "Test scenarios"],
      rows: [
        [
          "Four-role feedback",
          nrmse(s.tetrahedron.metrics.crystal),
          s.tetrahedron.metrics.crystal.samples,
        ],
      ],
    },
    {
      id: "local-episodes",
      title: "Local episode CSV workflow",
      tag: "Execution",
      figure: figure.conditioning,
      description:
        "Synchronize independent domain tables by episode and tick, then evaluate on new episodes.",
      impact: `${format(nrmse(s["local-episodes"].independent_inputs_only))} independent NRMSE`,
      columns: ["Split", "Samples", "NRMSE"],
      rows: [
        [
          "Alignment test",
          s["local-episodes"].alignment_test.samples,
          nrmse(s["local-episodes"].alignment_test),
        ],
        [
          "Independent holdout",
          s["local-episodes"].independent_inputs_only.samples,
          nrmse(s["local-episodes"].independent_inputs_only),
        ],
      ],
    },
  ];
}

export const proposals = {
  "CREATION_CONSTRUCTION_CYCLE_2_PRIME (1).pdf": [
    "Creation Construction Cycle 2 PRIME",
    "Graph hierarchies, observation budgets, link promotion and configuration switching.",
  ],
  "CREATION__CONSTRUCTION_CYCLE_2 (1).pdf": [
    "Creation Construction Cycle 2",
    "Finite observation and selection policies, repeated episodes and simulation.",
  ],
  "CROSSDL_DERIVATIVES (2).pdf": [
    "CrossDL Derivatives",
    "Implicit derivatives for systems of simultaneous nonlinear equations.",
  ],
  "Creation Notes - Expanded Proposal Style.pdf": [
    "Creation Notes · Expanded Proposal",
    "LOOM, aggregation, RQI diagnostics and the four-role feedback architecture.",
  ],
  "WORMPROPAGATION_PRIME (1).pdf": [
    "WormPropagation PRIME",
    "Sensitivity through directed adjoint walks, higher-order links and finite control.",
  ],
};
