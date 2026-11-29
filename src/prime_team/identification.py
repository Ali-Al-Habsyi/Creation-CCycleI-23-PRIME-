"""Recover a linear cyclic graph from known inputs and partial equilibrium outputs."""

import numpy as np

from prime_solution.equilibrium import solve_linear


def transfer_matrix(weights: np.ndarray, output_map: np.ndarray) -> np.ndarray:
    """Return the map from known full-state drives to measured coordinates."""
    system = np.eye(weights.shape[0]) - weights
    return np.linalg.solve(system.T, output_map.T).T


def recover_weights(
    drives: np.ndarray, observations: np.ndarray, output_map: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Identify known-support weights from noiseless drive-response pairs."""
    drives = np.asarray(drives, dtype=float)
    observations = np.asarray(observations, dtype=float)
    output_map = np.asarray(output_map, dtype=float)
    edges = np.asarray(edges, dtype=bool)
    if drives.ndim != 2 or not drives.size or output_map.ndim != 2 or not output_map.size:
        raise ValueError("Drives and output map must be nonempty matrices")
    samples, states = drives.shape
    if (edges.shape != (states, states) or output_map.shape[1] != states
            or observations.shape != (samples, output_map.shape[0])):
        raise ValueError("Incompatible drive, measurement, or topology dimensions")
    if not all(np.isfinite(array).all() for array in (drives, observations, output_map)):
        raise ValueError("Calibration data must be finite")

    transport, _, drive_rank, _ = np.linalg.lstsq(drives, observations, rcond=None)
    if drive_rank < states:
        raise ValueError("Full input excitation is required to identify the transfer matrix")
    transfer = transport.T
    weights = np.zeros(edges.shape)
    for source, receivers in enumerate(edges.T):
        if receivers.any():
            target = transfer[:, source] - output_map[:, source]
            estimate, _, rank, _ = np.linalg.lstsq(transfer[:, receivers], target, rcond=None)
            if rank != receivers.sum():
                raise ValueError(f"Outputs do not identify the edges leaving source {source}")
            weights[receivers, source] = estimate
    return weights


def identification_demo(seed: int = 7103) -> dict:
    rng = np.random.default_rng(seed)
    dimension = 5
    observed_nodes = [0, 2]
    output_map = np.eye(dimension)[observed_nodes]

    # One directed cycle with one outgoing edge per source.
    cycle = np.zeros((dimension, dimension))
    cycle[np.roll(np.arange(dimension), -1), np.arange(dimension)] = [0.45, -0.30, 0.55, 0.40, -0.33]
    inputs = rng.normal(size=(20, dimension))
    responses = np.stack([output_map @ solve_linear(cycle, drive) for drive in inputs])
    recovered = recover_weights(inputs, responses, output_map, cycle != 0)
    test_inputs = rng.normal(size=(12, dimension))
    actual = test_inputs @ transfer_matrix(cycle, output_map).T
    predicted = test_inputs @ transfer_matrix(recovered, output_map).T

    # With four candidate receivers and two outputs, an entire column is ambiguous.
    dense = rng.normal(size=cycle.shape)
    np.fill_diagonal(dense, 0)
    dense *= 0.5 / np.linalg.norm(dense, np.inf)
    measured = transfer_matrix(dense, output_map)
    _, _, right = np.linalg.svd(measured[:, 1:], full_matrices=True)
    alternative = dense.copy()
    alternative[1:, 0] += 0.1 * right[-1]
    delta_transfer = transfer_matrix(alternative, output_map) - measured
    return {
        "seed": seed,
        "state_width": dimension,
        "observed_nodes_zero_based": observed_nodes,
        "training_drives": len(inputs),
        "test_drives": len(test_inputs),
        "sparse_topology": {
            "max_weight_error": float(np.max(np.abs(recovered - cycle))),
            "held_out_output_rmse": float(np.sqrt(np.mean((actual - predicted)**2))),
        },
        "dense_counterexample": {
            "weight_change_l2": float(np.linalg.norm(alternative - dense)),
            "max_transfer_change": float(np.max(np.abs(delta_transfer))),
            "old_maximum_absolute_row_sum": float(np.linalg.norm(dense, np.inf)),
            "new_maximum_absolute_row_sum": float(np.linalg.norm(alternative, np.inf)),
        },
    }
