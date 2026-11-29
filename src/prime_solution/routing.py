"""Validation-only route selection for the original five-domain StarSystem."""

from itertools import permutations

import torch

from crossdl.experiment import ExperimentConfig
from crossdl.observer import ObserverConfig, explore, fit_observer
from crossdl.star import StarSystem, star_data


def routes(nodes: tuple[str, ...], start: str, target: str) -> list[tuple[str, ...]]:
    """Enumerate simple directed paths between two endpoints in a complete graph."""
    if start == target or start not in nodes or target not in nodes or len(set(nodes)) != len(nodes):
        raise ValueError("Supply unique nodes and distinct known endpoints")
    middle = tuple(sorted(set(nodes) - {start, target}))
    return [
        (start, *path, target)
        for length in range(len(middle) + 1)
        for path in permutations(middle, length)
    ]


@torch.no_grad()
def validation_routes(
    star: StarSystem, validation: dict[str, torch.Tensor], testing: dict[str, torch.Tensor]
) -> dict:
    targets = {}
    for start in ("D1", "D2"):
        candidates = routes(tuple(validation), start, "D5")

        def mse(path, data):
            return float((star.predict(path, data[path[0]]) - data[path[-1]]).square().mean())

        scores = {path: mse(path, validation) for path in candidates}
        selected = min(candidates, key=lambda path: (scores[path], len(path), path))
        targets[start] = {
            "selected": selected,
            "test_direct_mse": mse((start, "D5"), testing),
            "test_selected_mse": mse(selected, testing),
            "validation_mse": {" -> ".join(path): value for path, value in scores.items()},
        }
    return targets


def run_routing(
    config: ExperimentConfig,
    saved_observer: dict,
    train_seeds: list[int],
    validation_seeds: list[int],
    test_seeds: list[int],
    observer_seed: int,
    star_seed: int,
) -> dict:
    observer, _ = fit_observer(
        ObserverConfig(**{**saved_observer, "channels": tuple(saved_observer["channels"])}),
        explore(config.world, train_seeds),
        explore(config.world, validation_seeds),
        epochs=config.observer_epochs,
        seed=observer_seed,
    )
    star = StarSystem(
        star_data(observer, config.world, train_seeds), epochs=config.star_epochs, seed=star_seed
    )
    validation = star_data(observer, config.world, validation_seeds)
    testing = star_data(observer, config.world, test_seeds)
    return validation_routes(star, validation, testing)
