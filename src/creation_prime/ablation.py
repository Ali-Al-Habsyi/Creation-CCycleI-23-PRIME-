"""Test the predictive contribution of learned interlink messages."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .benchmark import mean_training
from .checkpoint import json_file, load
from .dataset import synthetic
from .metrics import paired_gain, scenario_errors, score
from .model import Crystal
from .training import predict


class Ablated(Crystal):
    """Mask interlink outputs without altering shared parameters or node equations."""

    def __init__(self, model: Crystal, exclude: Iterable[str]):
        super().__init__(model.graph)
        params = next(model.parameters())
        self.to(dtype=params.dtype, device=params.device)
        self.load_state_dict(model.state_dict())
        self.exclude = frozenset(exclude)
        if self.exclude - self.graph.edge_by_id.keys():
            raise ValueError("Ablation includes an unknown interlink")
        self.eval()

    def map_messages(self, values: Tensor) -> dict[str, Tensor]:
        data = super().map_messages(values)
        for name in self.exclude:
            data[name] = torch.zeros_like(data[name])
        return data


def checkpoint_ablation(path: Path, seed: int, *, cap: int = 24) -> dict:
    if cap < 1:
        raise ValueError("Limit ablations to at least one interlink")
    baseline = load(path)
    graph = baseline.graph
    samples = synthetic(graph, seed + 3000, seed + 8000, sizes=(880, 160, 320))
    testing = samples.test
    data_mean = mean_training(samples.train)
    full = predict(baseline, testing)
    original = scenario_errors(full, testing)
    rng = np.random.default_rng([seed, 164])
    selected = list(graph.edge_by_id)
    if len(selected) > cap:
        selected = sorted(rng.choice(selected, cap, replace=False).tolist())
    per_edge = []
    for id_ in selected:
        toggled = predict(Ablated(baseline, [id_]), testing)
        target_id = graph.edge_by_id[id_].target
        target = graph.state_slices[target_id]
        a = (full[:, target] - testing.targets[:, target]).square().mean()
        b = (toggled[:, target] - testing.targets[:, target]).square().mean()
        per_edge.append({
            "interlink": id_, "source": graph.edge_by_id[id_].source, "target": target_id,
            "target_mse_intact": float(a), "target_mse_ablated": float(b),
            "global_paired_mse_change": paired_gain(original, scenario_errors(toggled, testing)),
        })

    all_disabled = predict(Ablated(baseline, graph.edge_by_id), testing)
    return {
        "graph": graph.name, "seed": seed, "interlink_count": len(graph.edges),
        "intact": score(full, testing, data_mean),
        "all_messages_zeroed": score(all_disabled, testing, data_mean),
        "global_gain_vs_all_ablation": paired_gain(original, scenario_errors(all_disabled, testing)),
        "individual": per_edge,
    }


def ablation_experiment(checkpoints: Path, out: Path) -> dict:
    outputs = {}
    for path in sorted(checkpoints.glob("*-7.pt")):
        outputs[path.stem] = checkpoint_ablation(path, 7)
    if not outputs:
        raise ValueError("The directory needs full benchmark checkpoints with seed 7")
    json_file(out / "summary.json", outputs)
    return outputs
