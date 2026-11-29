"""Validation-calibrated topology banks and a learned switch controller."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from .benchmark import mean_training
from .checkpoint import json_file, save
from .dataset import generator, synthetic, teacher
from .deep_switch import DeepSwitch, QSettings, Replay, learn
from .metrics import paired_gain, score
from .planning import BeliefPlanner
from .model import Crystal
from .solve import infer
from .regimes import RegimeFilter, belief_symbols, filter_actions, filtered_q_action, train_filtered_q
from .topology import make_graph
from .training import Training, predict, train


@dataclass(frozen=True)
class Switching:
    regimes: tuple[str, ...] = ("ring", "star", "complete")
    nodes: int = 5
    switch_cost: float = 0.045
    regime_change: float = 0.09
    hint_reliability: float = 0.82
    discount: float = 0.93
    step_size: float = 0.12
    training_episodes: int = 1700
    evaluation_episodes: int = 180
    horizon: int = 22
    seed: int = 885

    def __post_init__(self) -> None:
        if len(self.regimes) < 2 or len(set(self.regimes)) != len(self.regimes):
            raise ValueError("Supply at least two different regime graph patterns")
        rates = (self.regime_change, self.hint_reliability, self.discount, self.step_size)
        if any(not 0 < rate < 1 for rate in rates) or self.switch_cost < 0:
            raise ValueError("Invalid switching probabilities, learning rates, or fee")
        if self.nodes < 2 or min(self.training_episodes, self.evaluation_episodes, self.horizon) < 1:
            raise ValueError("Invalid switching graph or episode size")


def draw_regimes(config: Switching, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    k, horizon = len(config.regimes), config.horizon
    regimes = np.empty((n, horizon), dtype=int)
    regimes[:, 0] = rng.integers(k, size=n)
    for t in range(1, horizon):
        switch = rng.random(n) < config.regime_change
        next_ = (regimes[:, t - 1] + rng.integers(1, k, size=n)) % k
        regimes[:, t] = np.where(switch, next_, regimes[:, t - 1])
    correct = rng.random(regimes.shape) < config.hint_reliability
    noisy = (regimes + rng.integers(1, k, size=regimes.shape)) % k
    return regimes, np.where(correct, regimes, noisy)


def learn_switches(reward_table: np.ndarray, config: Switching) -> tuple[np.ndarray, np.ndarray, list]:
    """Tabular off-policy Q-learning on noisy hints and the current architecture."""
    k = len(config.regimes)
    rng = np.random.default_rng([config.seed, 81])
    q = np.zeros((k, k, k), dtype=float)
    counts = np.zeros_like(q, dtype=int)
    regimes, hints = draw_regimes(config, config.training_episodes, rng)
    trend = []
    for i, (path, observed) in enumerate(zip(regimes, hints)):
        current = int(rng.integers(k))
        exploration = 0.35 * (1 - i / config.training_episodes) + 0.08
        cumulative = 0.0
        for t, (state, hint) in enumerate(zip(path, observed)):
            action = int(rng.integers(k)) if rng.random() < exploration else int(q[hint, current].argmax())
            utility = -reward_table[state, action] - config.switch_cost * (current != action)
            continuation = q[observed[t + 1], action].max() if t + 1 < config.horizon else 0.0
            q[hint, current, action] += config.step_size * (
                utility + config.discount * continuation - q[hint, current, action]
            )
            counts[hint, current, action] += 1
            cumulative += utility
            current = action
        if (i + 1) % max(1, config.training_episodes // 20) == 0:
            trend.append({"episode": i + 1, "return": cumulative, "exploration": exploration})
    return q, counts, trend


def copy_compatible(source: Crystal, destination: Crystal) -> dict:
    """Reuse exactly those submodules whose identities and tree semantics agree."""
    source_nodes, other_nodes = source.graph.node_by_id, destination.graph.node_by_id
    original = source.state_dict()
    updated = destination.state_dict()
    compatible = set()
    for name in source_nodes.keys() & other_nodes.keys():
        a, b = source_nodes[name], other_nodes[name]
        drive_a = (a.width, a.drive, a.encoder, a.steps, a.encoder_width)
        drive_b = (b.width, b.drive, b.encoder, b.steps, b.encoder_width)
        if drive_a == drive_b:
            compatible.add(f"drives.node_{name}.")
        if a.tree and a == b and all(
            source.graph.edge_by_id.get(edge_id) == destination.graph.edge_by_id.get(edge_id)
            for edge_id in a.tree.leaves
        ):
            compatible.update((f"trees.node_{name}.", f"integrators.node_{name}."))
    for edge in destination.graph.edges:
        old = source.graph.edge_by_id.get(edge.id)
        if old == edge and source_nodes[edge.source].width == other_nodes[edge.source].width:
            prefix = destination.edge_uses[edge.id]
            compatible.add(f"edge_blocks.{prefix}.")
    copied = []
    for key, tensor in updated.items():
        if key in original and original[key].shape == tensor.shape and any(
            key.startswith(prefix) for prefix in compatible
        ):
            updated[key] = original[key].detach().to(dtype=tensor.dtype, device=tensor.device).clone()
            copied.append(key)
    destination.load_state_dict(updated)
    return {"copied_tensors": copied, "fresh_tensors": [key for key in updated if key not in copied]}


def _test_policies(
    q: np.ndarray, validation: np.ndarray, loss: np.ndarray,
    regimes: np.ndarray, hints: np.ndarray, config: Switching,
    filtered: np.ndarray, filtered_visits: np.ndarray, deep: DeepSwitch,
) -> tuple[dict, list[dict], dict]:
    policies = ("learned", "follow_hint", "fixed", "greedy_fee", "filter", "plan", "filtered_q", "deep_q", "regime_oracle")
    regime_filter = RegimeFilter(len(config.regimes), config.regime_change, config.hint_reliability)
    probabilities = regime_filter.history(hints)
    symbols = belief_symbols(probabilities)
    planner = BeliefPlanner(regime_filter, validation, config.switch_cost, config.discount)
    rows = []
    traces = {}
    measures = {}
    base = int(validation.mean(axis=0).argmin())
    n = regimes.shape[0]
    for policy in policies:
        current = np.full(n, base, dtype=int)
        switches = np.zeros(n, dtype=int)
        totals = np.zeros(n)
        losses = np.zeros(n)
        first_path = []
        for t, (mode, hint) in enumerate(zip(regimes.T, hints.T)):
            if policy == "learned":
                chosen = q[hint, current].argmax(axis=-1)
            elif policy == "follow_hint":
                chosen = hint
            elif policy == "fixed":
                chosen = current
            elif policy == "regime_oracle":
                chosen = validation[mode].argmin(axis=-1)
            elif policy == "plan":
                chosen = planner.choose(probabilities[:, t], current, min(3, config.horizon - t))
            elif policy == "deep_q":
                chosen = deep.choose(probabilities[:, t], current, t, config.horizon)
            elif policy in {"filter", "filtered_q"}:
                chosen = filter_actions(probabilities[:, t], validation, current, config.switch_cost)
                if policy == "filtered_q":
                    chosen = filtered_q_action(
                        filtered, filtered_visits, symbols[:, t], current, chosen,
                    )
            else:
                penalty = config.switch_cost * (np.arange(len(config.regimes)) != current[:, None])
                chosen = np.argmin(validation[hint] + penalty, axis=-1)
            step = loss[np.arange(n), t, chosen]
            cost = step + config.switch_cost * (chosen != current)
            first_path.append({
                "tick": t, "regime": int(mode[0]), "hint": int(hint[0]),
                "action": int(chosen[0]), "cost": float(cost[0]),
            })
            switches += chosen != current
            totals += cost
            losses += step
            current = chosen
        measures[policy] = totals / config.horizon
        traces[policy] = first_path
        rows.extend(
            {"policy": policy, "episode": i, "cost": float(value), "mse": float(error),
             "switches": int(amount)}
            for i, (value, error, amount) in enumerate(zip(totals / config.horizon, losses / config.horizon, switches))
        )
    summary = {
        policy: {
            "mean_cost": float(value.mean()),
            "mean_switches": float(np.mean([row["switches"] for row in rows if row["policy"] == policy])),
            "vs_learned": paired_gain(measures["learned"], value) if policy != "learned" else None,
        }
        for policy, value in measures.items()
    }
    return summary, rows, traces


def experiment(out: Path, config: Switching = Switching(), *, quick: bool = False) -> dict:
    """Calibrate candidate matrices, train Q, then score matched streams at fresh seeds."""
    if quick:
        config = replace(config, training_episodes=100, evaluation_episodes=6, horizon=5)
    out.mkdir(parents=True, exist_ok=True)
    k = len(config.regimes)
    graphs = [make_graph(config.nodes, pattern, name=f"switch-{pattern}") for pattern in config.regimes]
    candidates, targets, held = [], [], []
    fit_details = {}
    for i, graph in enumerate(graphs):
        seed = config.seed + 100 * (i + 1)
        data = synthetic(graph, seed, seed + 15, sizes=(180, 32, 42) if quick else (700, 150, 240))
        torch.manual_seed(seed + 31)
        candidate = Crystal(graph)
        fit = train(candidate, data, Training(
            warmup=28 if quick else 130, refinement=4 if quick else 19,
            validation_every=10 if quick else 20, seed=seed,
        ))
        held.append(data.validation)
        candidates.append(candidate)
        targets.append(teacher(graph, seed))
        fit_details[graph.name] = {
            "parameters": fit["parameters"], "history": fit["history"],
            "test": score(predict(candidate, data.test), data.test, mean_training(data.train)),
        }
        save(out / "checkpoints" / f"{graph.name}.pt", candidate)

    costs = np.array([
        [float((infer(model, data.drives).state - data.targets).square().mean()) for model in candidates]
        for data in held
    ])
    q, visits, trend = learn_switches(costs, config)
    regime_filter = RegimeFilter(k, config.regime_change, config.hint_reliability)
    paths, clues = draw_regimes(
        config, config.training_episodes, np.random.default_rng([config.seed, 61]),
    )
    filtered, filtered_visits = train_filtered_q(
        paths, regime_filter.history(clues), costs, fee=config.switch_cost,
        discount=config.discount, rate=config.step_size, seed=config.seed + 502,
    )
    replay = Replay.from_numpy(regime_filter.history(clues), paths, costs, config.switch_cost, config.discount)
    deep, learned = learn(replay, QSettings(updates=55 if quick else 1800, seed=config.seed + 411))
    torch.save(deep.state_dict(), out / "deep-q.pt")
    rng = np.random.default_rng([config.seed, 93])
    actual, hint = draw_regimes(config, config.evaluation_episodes, rng)
    n = actual.size
    drives = 0.9 * torch.randn(n, graphs[0].drive_width, generator=generator(config.seed, 58))
    outcomes = torch.empty(n, graphs[0].state_width)
    flat = actual.reshape(-1)
    for i, target in enumerate(targets):
        select = np.flatnonzero(flat == i)
        if len(select):
            outcomes[select] = infer(target, drives[select]).state
    errors = np.stack([
        (infer(candidate, drives).state - outcomes).square().mean(dim=1).numpy()
        for candidate in candidates
    ], axis=-1).reshape(*actual.shape, k)
    stats, records, traces = _test_policies(q, costs, errors, actual, hint, config, filtered, filtered_visits, deep)
    report = {
        "settings": asdict(config), "calibration_cost": costs.tolist(),
        "calibrations": fit_details, "q": q.tolist(), "visits": visits.tolist(),
        "visited_entries": int((visits > 0).sum()), "nonzero_entries": int((np.abs(q) > 1e-8).sum()),
        "trend": trend, "held_out_cost": stats, "example_paths": traces,
        "deep_q": learned,
        "filtered_q": filtered.tolist(), "filtered_visits": filtered_visits.tolist(),
        "filtered_visited_entries": int((filtered_visits > 0).sum()),
        "filtered_nonzero_entries": int((np.abs(filtered) > 1e-8).sum()),
    }
    json_file(out / "summary.json", report)
    json_file(out / "episodes.json", records)
    return report
