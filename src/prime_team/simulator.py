"""Two virtual cameras share one field, with independent motion slips."""

from dataclasses import dataclass

import numpy as np

from crossdl.world import PATCH_RADIUS, FieldWorld, Lens, Observation, WorldConfig
from prime_solution.active import FieldDesign

SHIFT_AMPLITUDE = 0.25
RELATIVE_SVD_TOLERANCE = 1e-6


class TeamScene:
    """Evaluator and sensor adapter for a shared, pre-generated FieldWorld."""

    def __init__(self, design: FieldDesign, seed: int, *, shifted: bool, colocated: bool):
        self.design = design
        self.world = FieldWorld(design.config, seed)
        config = design.config
        starts, slip, shift = np.random.SeedSequence([seed, 6523]).spawn(3)
        second = tuple(map(int, np.random.default_rng(starts).integers(config.size, size=config.dimensions)))
        self.positions = self.world.position, self.world.position if colocated else second
        self.lenses = Lens.WIDE, Lens.WIDE
        self.slips = np.random.default_rng(slip).random((config.horizon, 2)) < config.slip_probability
        interior = (slice(None),) + (slice(PATCH_RADIUS, -PATCH_RADIUS),) * config.dimensions
        # Clean frames are accessed here for supervised training and evaluator scoring.
        self.clean = self.world._clean[interior].reshape(config.horizon + 2, -1).astype(float)
        self.delta = None
        if shifted:
            axis = np.arange(config.size) * (2 * np.pi / config.size)
            coordinates = np.meshgrid(*([axis] * config.dimensions), indexing="ij")
            y, x = coordinates[-2:]
            z = coordinates[0] if config.dimensions == 3 else 0.0
            time = np.arange(config.horizon + 2).reshape((-1,) + (1,) * config.dimensions)
            phase = np.random.default_rng(shift).uniform(0, 2 * np.pi)
            self.delta = SHIFT_AMPLITUDE * np.sin(3.0 * x + 1.4 * y + 1.8 * z - 0.41 * time + phase)
            self.clean += self.delta.reshape(self.clean.shape)

    @property
    def tick(self) -> int:
        return self.world.tick

    def read(self) -> tuple[Observation, Observation]:
        samples = []
        for position, lens in zip(self.positions, self.lenses):
            self.world.position = position
            reading = self.world.observe(lens)
            if self.delta is not None:
                window = self.design.window(position)
                pixels = reading.pixels.copy()
                kept = pixels[1].ravel()[window.valid]
                pixels[0].ravel()[window.valid] += self.delta[(self.tick, *window.cells)] * kept
                reading = Observation(self.tick, position, lens, pixels)
            samples.append(reading)
        return samples[0], samples[1]

    def step(self, actions: tuple[int, int]) -> tuple[Observation, Observation]:
        if self.tick >= self.design.config.horizon:
            raise ValueError("The episode has ended")
        if len(actions) != 2 or any(not 0 <= action < self.design.config.action_count for action in actions):
            raise ValueError("Supply one legal action for each camera")
        motions, lenses = zip(*(divmod(action, len(Lens)) for action in actions))
        self.positions = tuple(
            position if slips else self.design.moved(position, motion)
            for position, motion, slips in zip(self.positions, motions, self.slips[self.tick])
        )
        self.lenses = tuple(Lens(lens) for lens in lenses)
        self.world.tick += 1
        return self.read()


@dataclass(frozen=True)
class FieldModel:
    mean: np.ndarray
    features: np.ndarray


def fit_model(design: FieldDesign, seeds: list[int], *, shifted: bool) -> FieldModel:
    """Learn a spatiotemporal basis solely from complete simulator training episodes."""
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Supply at least two distinct training seeds")
    frames = np.stack([
        TeamScene(design, seed, shifted=shifted, colocated=False).clean for seed in seeds
    ])
    mean = frames.mean(axis=0)
    centered = (frames - mean).reshape(len(frames), -1)
    _, singular, right = np.linalg.svd(centered, full_matrices=False)
    rank = int((singular > singular[0] * RELATIVE_SVD_TOLERANCE).sum())
    if rank == 0:
        raise ValueError("Training trajectories contain no variation")
    features = right[:rank].T * (singular[:rank] / np.sqrt(len(frames) - 1))
    return FieldModel(mean, features.reshape(*mean.shape, rank))
