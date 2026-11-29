"""Infer missing first-order link parameters in a graph whose nodes are interlinks."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .checkpoint import json_file
from .metrics import paired_gain
from .sensing import Belief, Navigator, SensorRules
from .topology import make_graph, promoted_graph


@dataclass(frozen=True)
class LinkEpisodes:
    """Each episode is a network with a fresh latent coefficient generator."""

    truth: np.ndarray
    estimates: np.ndarray
    design: np.ndarray
    output: np.ndarray

    @property
    def size(self) -> int:
        return len(self.truth)


def estimate_coefficients(design: np.ndarray, labels: np.ndarray, penalty: float = 0.02) -> np.ndarray:
    if design.ndim != 4 or labels.shape != design.shape[:-1] or penalty <= 0:
        raise ValueError("Use episode×interlink×sample designs and aligned readings")
    gram = np.swapaxes(design, -1, -2) @ design
    rhs = np.swapaxes(design, -1, -2) @ labels[..., None]
    return np.linalg.solve(gram + penalty * np.eye(design.shape[-1]), rhs)[..., 0]


def _episodes(
    latent_map: np.ndarray, intercept: np.ndarray, size: int, seed: int,
    *, observations: int = 26, noise: float = 0.12,
) -> LinkEpisodes:
    rng = np.random.default_rng(seed)
    roles, links, width = latent_map.shape
    latent = rng.normal(size=(size, roles))
    state = intercept + np.einsum("id,dkw->ikw", latent, latent_map)
    state += 0.025 * rng.normal(size=state.shape)
    design = rng.normal(size=(size, links, observations, width))
    output = np.einsum("eltd,eld->elt", design, state) + rng.normal(0, noise, size=design.shape[:-1])
    coefficients = estimate_coefficients(design, output)
    external = rng.normal(size=(size, links, 12, width))
    evaluation = np.einsum("eltd,eld->elt", external, state)
    return LinkEpisodes(state, coefficients, external, evaluation)


def _sensor_error(training: LinkEpisodes) -> float:
    return max(1e-4, float(np.sqrt(np.mean((training.estimates - training.truth)**2))))


def _episode_inference(
    nav: Navigator, prior: Belief, values: np.ndarray, target: np.ndarray, traces: np.ndarray,
    *, policy: str, generator: np.random.Generator,
) -> tuple[dict, list]:
    """Each measured link contributes a fitted coefficient vector once."""
    start = nav.rules.origin
    belief = prior
    used = set()
    history = []
    for tick in range(nav.rules.steps):
        possible = [place for place in nav.options[start] if place not in used]
        if not possible or policy == "prior":
            break
        if policy == "random":
            chosen = str(generator.choice(possible))
        elif policy == "nearest":
            chosen = min(possible)
        else:
            possible_updates = [
                (nav.estimate(belief, place).risk(nav.target), place) for place in possible
            ]
            _, chosen = min(possible_updates)
        cells = nav.index[chosen]
        belief = nav.estimate(belief, chosen, values[cells])
        history.append({"tick": tick, "link_node": chosen, "remaining_risk": belief.risk(nav.target)})
        used.add(chosen)
        start = chosen
    prediction = belief.mean[nav.target]
    sample_output = traces @ prediction
    ideal = traces @ target
    return {
        "coefficient_mse": float(np.mean((prediction - target)**2)),
        "prediction_mse": float(np.mean((sample_output - ideal)**2)),
        "measured_interlinks": len(used),
    }, history


def _run_one(nodes: int, *, quick: bool) -> tuple[dict, list[dict]]:
    base = make_graph(nodes, "complete", width=2)
    lifted = promoted_graph(base, "line", width=3, drive=2)
    edges = len(base.edges)
    rng = np.random.default_rng([4011, nodes])
    maps = rng.normal(0, 0.14, size=(4, edges, 3))
    offset = rng.normal(0, 0.22, size=(edges, 3))
    train = _episodes(maps, offset, 110 if quick else 840, seed=817 + nodes)
    test = _episodes(maps, offset, 12 if quick else 300, seed=15_328 + nodes)
    prior = Belief.from_examples(train.estimates.reshape(train.size, -1), ridge=0.008)
    target = "P" + str(edges - 1)
    rules = SensorRules("P0", (target,), noise=_sensor_error(train), steps=3, lookahead=1)
    viewer = Navigator(lifted, rules)
    rows, traces, stats = [], {}, {}
    model_scores = {}
    for name in ("active", "random", "nearest", "prior"):
        policy_rng = np.random.default_rng([704, nodes])
        observations = []
        for episode in range(test.size):
            row, history = _episode_inference(
                viewer, prior, test.estimates[episode].flatten(), test.truth[episode, -1],
                test.design[episode, -1], policy=name, generator=policy_rng,
            )
            if not episode:
                traces[name] = history
            observations.append(row)
            rows.append({"original_nodes": nodes, "policy": name, "episode": episode, **row})
        stats[name] = {
            key: float(np.mean([row[key] for row in observations])) for key in observations[0]
        }
        model_scores[name] = np.array([row["prediction_mse"] for row in observations])
    return {
        "original_nodes": nodes, "lifted_nodes": len(lifted.nodes), "lifted_links": len(lifted.edges),
        "train_networks": train.size, "test_networks": test.size, "query_role": target,
        "calibrated_observation_noise": rules.noise,
        "target_interlink": lifted.metadata["parents"][target],
        "metrics": stats,
        "paired_mse_gain_from_active": {
            name: paired_gain(model_scores["active"], values)
            for name, values in model_scores.items() if name != "active"
        },
        "first_network_plans": traces,
    }, rows


def lift_experiment(out: Path, *, quick: bool = False) -> dict:
    reports, data = {}, []
    for count in (4, 5, 6):
        details, rows = _run_one(count, quick=quick)
        reports[f"base-{count}"] = details
        data.extend(rows)
    json_file(out / "summary.json", reports)
    json_file(out / "episodes.json", data)
    return reports
