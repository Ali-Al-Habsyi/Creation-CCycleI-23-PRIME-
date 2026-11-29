"""Information fusion and exact one-step joint choices on a finite action set."""

from dataclasses import dataclass

import numpy as np

from crossdl.observer import FORECAST_WEIGHT
from crossdl.world import Lens, Observation

from .evidence import predictive_log_density
from prime_solution.active import FieldDesign, INTERFERENCE_MAX, INTERFERENCE_MIN, INTERFERENCE_RANGE, NOISE_SCALE


@dataclass(frozen=True)
class ActionCost:
    move: float = 0.0002
    focus: float = 0.0002

    def per_camera(self, action: int | np.ndarray) -> float | np.ndarray:
        motion, lens = np.divmod(action, len(Lens))
        return self.move * (motion != 0) + self.focus * (lens == Lens.FOCUSED)


@dataclass(frozen=True)
class SynchronizedBatch:
    tick: int
    indices: np.ndarray
    values: np.ndarray
    levels: np.ndarray
    scales: np.ndarray
    raw_count: int

    @property
    def unique_count(self) -> int:
        return len(self.indices)


def joint_precision(view_a: np.ndarray, view_b: np.ndarray, row_information: np.ndarray) -> np.ndarray:
    """Sum per-reading information over the union of all candidate view pairs."""
    first = view_a @ row_information
    second = view_b @ row_information
    shared = view_a[:, None, :] & view_b[None, :, :]
    return first[:, None, :] + second[None, :, :] - shared @ row_information


class Coordinator:
    def __init__(self, design: FieldDesign, mean: np.ndarray, features: np.ndarray):
        self.design = design
        self.mean = mean
        self.features = features
        self.rank = features.shape[-1]
        self.grid = (design.config.size,) * design.config.dimensions
        self.cell_count = int(np.prod(self.grid))
        self.band_basis = design.band_basis.reshape(design.config.horizon + 2, self.cell_count, 2)
        self.precision = np.eye(self.rank)
        self.information = np.zeros(self.rank)
        self.band_normal = 1e-6 * np.eye(2)
        self.band_rhs = np.zeros(2)
        self.tick = -1

    def _cells(self, position: tuple[int, ...]) -> np.ndarray:
        return np.ravel_multi_index(self.design.window(position).cells, self.grid)

    def update(self, readings: tuple[Observation, ...]) -> tuple[int, int]:
        """Fuse one synchronized group. Return raw and unique reading counts."""
        batch = self.measurements(readings)
        self.assimilate(batch)
        return batch.raw_count, batch.unique_count

    def measurements(self, readings: tuple[Observation, ...]) -> SynchronizedBatch:
        """Index one synchronized group by unique sensor realization."""
        if not readings:
            raise ValueError("Supply at least one camera reading")
        tick = readings[0].tick
        if not self.tick < tick <= self.design.config.horizon or any(r.tick != tick for r in readings):
            raise ValueError("Supply synchronized readings at an increasing tick")

        cells, identifiers, values, levels = [], [], [], []
        for reading in readings:
            window = self.design.window(reading.position)
            pixels = reading.pixels.reshape(4, -1)[:, window.valid]
            visible = pixels[1].astype(bool)
            addresses = self._cells(reading.position)[visible]
            cells.extend(addresses)
            identifiers.extend(int(reading.lens) * self.cell_count + addresses)
            values.extend(pixels[0, visible])
            levels.extend(INTERFERENCE_MAX * pixels[3, visible].astype(float))

        ids, keep = np.unique(identifiers, return_index=True)
        indices = np.asarray(cells)[keep]
        noise_levels = np.asarray(levels)[keep]
        lenses = ids // self.cell_count
        scales = np.array([NOISE_SCALE[lens] for lens in Lens])[lenses] * noise_levels
        return SynchronizedBatch(
            tick, indices, np.asarray(values)[keep], noise_levels, scales, len(identifiers)
        )

    def assimilate(self, batch: SynchronizedBatch, *, evidence: bool = False) -> float | None:
        """Update the posterior and optionally return the pre-update log predictive density."""
        tick, indices = batch.tick, batch.indices
        if not self.tick < tick <= self.design.config.horizon:
            raise ValueError("Batch tick must be within the horizon and increasing")
        weighted = self.features[tick, indices] / batch.scales[:, None]
        centered = (batch.values - self.mean[tick, indices]) / batch.scales
        posterior_precision = self.precision + weighted.T @ weighted
        score = None
        if evidence:
            score = predictive_log_density(
                self.precision, self.information, posterior_precision,
                weighted, centered, batch.scales,
            )
        self.precision = posterior_precision
        self.information += weighted.T @ centered

        # Both lenses report the same interference telemetry for a cell.
        band_cells, unique_cells = np.unique(indices, return_index=True)
        observed_band = 2 * np.sqrt(np.clip(
            (batch.levels[unique_cells] - INTERFERENCE_MIN) / INTERFERENCE_RANGE, 0, 1
        )) - 1
        geometry = self.band_basis[tick, band_cells]
        self.band_normal += geometry.T @ geometry
        self.band_rhs += geometry.T @ observed_band
        self.tick = tick
        return score

    def predict(self, tick: int) -> np.ndarray:
        return self.mean[tick] + self.features[tick] @ np.linalg.solve(self.precision, self.information)

    def _view_masks(self, position: tuple[int, ...]) -> np.ndarray:
        masks = np.zeros((self.design.config.action_count, len(Lens) * self.cell_count), dtype=bool)
        for motion in range(len(self.design.config.motions)):
            landing = self.design.moved(position, motion)
            cells = self._cells(landing)
            for lens in Lens:
                visible = self.design.window(landing).focused if lens == Lens.FOCUSED else slice(None)
                masks[motion * len(Lens) + int(lens), int(lens) * self.cell_count + cells[visible]] = True
        return masks

    def _expected_information(self, tick: int) -> np.ndarray:
        phase = np.linalg.solve(self.band_normal, self.band_rhs)
        length = np.linalg.norm(phase)
        if length > 0:
            phase /= length
        band = (1 + np.clip(self.band_basis[tick] @ phase, -1, 1)) / 2
        levels = INTERFERENCE_MIN + INTERFERENCE_RANGE * band**2
        features = self.features[tick]
        samples = np.concatenate([features / (levels[:, None] * NOISE_SCALE[lens]) for lens in Lens])
        return (samples[:, :, None] * samples[:, None, :]).reshape(len(samples), -1)

    def action_scores(
        self, positions: tuple[tuple[int, ...], tuple[int, ...]], costs: ActionCost
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        """Expected global loss plus fees, jointly and for independent choices."""
        tick = self.tick + 1
        if not 1 <= tick <= self.design.config.horizon:
            raise ValueError("Choose actions after the first reading and before the horizon")
        row_information = self._expected_information(tick)
        first, second = (self._view_masks(position) for position in positions)
        current, future = self.features[tick:tick + 2]
        target = (current.T @ current + FORECAST_WEIGHT * (future.T @ future)) / self.cell_count

        def risk(info: np.ndarray) -> np.ndarray:
            covariance = np.linalg.inv(self.precision + info.reshape(*info.shape[:-1], self.rank, self.rank))
            return np.sum(covariance * target, axis=(-2, -1))

        slip = self.design.config.slip_probability
        move = 1 - slip
        actions = np.arange(self.design.config.action_count)
        stayed = actions % len(Lens)
        fees = costs.per_camera(actions) / 2
        both = risk(joint_precision(first, second, row_information))
        joint = (
            move**2 * both
            + move * slip * (both[stayed, :] + both[:, stayed])
            + slip**2 * both[np.ix_(stayed, stayed)]
            + fees[:, None] + fees[None, :]
        )
        individual = []
        for view in (first, second):
            alone = risk(view @ row_information)
            individual.append(move * alone + slip * alone[stayed] + fees)
        return joint, (individual[0], individual[1])

    def choose(
        self, positions: tuple[tuple[int, ...], tuple[int, ...]], costs: ActionCost, *, joint: bool
    ) -> tuple[int, int]:
        pair_scores, single_scores = self.action_scores(positions, costs)
        if joint:
            first, second = np.unravel_index(np.argmin(pair_scores), pair_scores.shape)
            return int(first), int(second)
        return int(np.argmin(single_scores[0])), int(np.argmin(single_scores[1]))
