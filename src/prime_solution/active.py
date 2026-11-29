"""An observation-only, model-informed controller for FieldWorld."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from crossdl.observer import FORECAST_WEIGHT
from crossdl.walker import RewardConfig
from crossdl.world import PATCH_RADIUS, FieldWorld, Lens, Observation, WorldConfig, action_index

AMPLITUDES = np.array([0.56, 0.30, 0.14])
NOISE_SCALE = {Lens.WIDE: 0.62, Lens.FOCUSED: 0.17}
INTERFERENCE_MIN = 0.20
INTERFERENCE_RANGE = 2.60
INTERFERENCE_MAX = INTERFERENCE_MIN + INTERFERENCE_RANGE
POLICIES = ("rollout", "one_step", "random", "stationary_wide", "stationary_focused")


@dataclass(frozen=True)
class Window:
    valid: np.ndarray
    focused: np.ndarray
    cells: tuple[np.ndarray, ...]


class FieldDesign:
    """Known frequencies and geometry, independent of the episode's hidden phases."""

    def __init__(self, config: WorldConfig):
        self.config = config
        axis = np.arange(config.size) * (2 * np.pi / config.size)
        coordinates = np.meshgrid(*([axis] * config.dimensions), indexing="ij")
        y, x = coordinates[-2:]
        z = coordinates[0] if config.dimensions == 3 else 0
        tick = np.arange(config.horizon + 2).reshape((-1,) + (1,) * config.dimensions)
        angles = (
            x + 0.65 * y + 0.9 * z + 0.16 * tick,
            1.5 * y - 0.7 * x + 1.2 * z - 0.22 * tick,
            2 * x - 2 * y + 2 * z + 0.32 * tick,
        )
        self.field_basis = np.stack(
            [component for angle in angles for component in (np.sin(angle), np.cos(angle))],
            axis=-1,
        )
        band_angle = x - 0.7 * y - 0.85 * z + 0.22 * tick
        self.band_basis = np.stack((np.sin(band_angle), np.cos(band_angle)), axis=-1)
        offsets = np.array(list(product(
            range(-PATCH_RADIUS, PATCH_RADIUS + 1), repeat=config.dimensions
        )))
        focused = (abs(offsets) < PATCH_RADIUS).all(axis=1)
        self._windows = {}
        for position in product(range(config.size), repeat=config.dimensions):
            cells = offsets + position
            valid = ((cells >= 0) & (cells < config.size)).all(axis=1)
            self._windows[position] = Window(valid, focused[valid], tuple(cells[valid].T))

    def window(self, position: tuple[int, ...]) -> Window:
        return self._windows[position]

    def moved(self, position: tuple[int, ...], motion: int) -> tuple[int, ...]:
        edge = self.config.size - 1
        return tuple(
            max(0, min(edge, coordinate + displacement))
            for coordinate, displacement in zip(position, self.config.motions[motion])
        )


class FourierObserver:
    """Keep sufficient statistics of a six-coefficient Gaussian reference model."""

    def __init__(self, design: FieldDesign):
        self.design = design
        self.precision = np.diag(2 / np.repeat(AMPLITUDES**2, 2))
        self.information = np.zeros(6)
        self.band_precision = 1e-6 * np.eye(2)
        self.band_information = np.zeros(2)
        self.latest: Observation | None = None

    def observe(self, reading: Observation) -> None:
        if self.latest is not None and reading.tick <= self.latest.tick:
            raise ValueError("The observer requires one reading per increasing tick")
        window = self.design.window(reading.position)
        pixels = reading.pixels.reshape(4, -1)[:, window.valid]
        visible = pixels[1].astype(bool)
        level = INTERFERENCE_MAX * pixels[3, visible].astype(np.float64)
        index = (reading.tick, *window.cells)
        basis = self.design.field_basis[index][visible]
        weighted_basis = basis / (NOISE_SCALE[reading.lens] * level)[:, None]
        weighted_readings = pixels[0, visible] / (NOISE_SCALE[reading.lens] * level)
        self.precision += weighted_basis.T @ weighted_basis
        self.information += weighted_basis.T @ weighted_readings

        # The clipped inverse accounts for rounding in the float32 telemetry.
        band = 2 * np.sqrt(np.clip((level - INTERFERENCE_MIN) / INTERFERENCE_RANGE, 0, 1)) - 1
        coordinates = self.design.band_basis[index][visible]
        self.band_precision += coordinates.T @ coordinates
        self.band_information += coordinates.T @ band
        self.latest = reading

    def predict(self) -> tuple[np.ndarray, float]:
        if self.latest is None:
            raise ValueError("Take a reading before making predictions")
        tick, position = self.latest.tick, self.latest.position
        window = self.design.window(position)
        coefficients = np.linalg.solve(self.precision, self.information)
        patch = np.zeros_like(window.valid, dtype=np.float64)
        patch[window.valid] = self.design.field_basis[(tick, *window.cells)] @ coefficients
        forecast = self.design.field_basis[(tick + 1, *position)] @ coefficients
        return patch.reshape(self.latest.pixels.shape[1:]), float(forecast)

    def action_costs(self, reward: RewardConfig, *, lookahead: bool) -> np.ndarray:
        """Rank first actions with a one-step or stationary-tail forecast."""
        if self.latest is None:
            raise ValueError("Take a reading before choosing an action")
        config = self.design.config
        tick, start = self.latest.tick + 1, self.latest.position
        if tick > config.horizon:
            raise ValueError("No actions remain at the episode horizon")
        stop = config.horizon + 1 if lookahead else tick + 1
        phase = np.linalg.solve(self.band_precision, self.band_information)
        length = np.linalg.norm(phase)
        if length > 0:
            phase /= length

        intended = [self.design.moved(start, motion) for motion in range(len(config.motions))]
        future_cost = {
            position: self._stationary_tail_costs(position, tick, stop, phase, reward)
            for position in dict.fromkeys(intended)
        }
        slip = config.slip_probability
        return np.array([
            (1 - slip) * future_cost[position][lens]
            + slip * future_cost[start][lens]
            + reward.move_cost * bool(motion)
            + reward.focus_cost * (lens == Lens.FOCUSED)
            for motion, position in enumerate(intended) for lens in Lens
        ])

    def _stationary_tail_costs(
        self, position: tuple[int, ...], tick: int, stop: int, phase: np.ndarray, reward: RewardConfig
    ) -> dict[Lens, float]:
        window = self.design.window(position)
        index = (slice(tick, stop), *window.cells)
        basis = self.design.field_basis[index]
        band = (1 + np.clip(self.design.band_basis[index] @ phase, -1, 1)) / 2
        noise_level = INTERFERENCE_MIN + INTERFERENCE_RANGE * band**2
        information = {}
        for lens in Lens:
            visible = window.focused if lens == Lens.FOCUSED else slice(None)
            sigma = noise_level[:, visible] * NOISE_SCALE[lens]
            weighted = basis[:, visible] / sigma[:, :, None]
            information[lens] = np.swapaxes(weighted, 1, 2) @ weighted

        forecast_basis = self.design.field_basis[(slice(tick + 1, stop + 1), *position)]
        target_gram = (
            (np.swapaxes(basis, 1, 2) @ basis) / basis.shape[1]
            + FORECAST_WEIGHT * forecast_basis[:, :, None] * forecast_basis[:, None, :]
        )
        # Having observed the first landing position, use either stationary lens for the tail.
        costs = {}
        for first in Lens:
            first_precision = self.precision + information[first][0]
            options = []
            for tail in Lens:
                increments = np.cumsum(information[tail][1:], axis=0)
                precisions = np.concatenate((
                    first_precision[None], first_precision + increments
                ))
                expected_loss = np.sum(np.linalg.inv(precisions) * target_gram, axis=(1, 2))
                options.append(
                    reward.loss_weight * expected_loss.sum()
                    + reward.improvement_weight * expected_loss[-1]
                    + reward.focus_cost * (stop - tick - 1) * (tail == Lens.FOCUSED)
                )
            costs[first] = float(min(options))
        return costs

    def choose(self, reward: RewardConfig, *, lookahead: bool) -> int:
        return int(np.argmin(self.action_costs(reward, lookahead=lookahead)))


def _losses(world: FieldWorld, observer: FourierObserver) -> tuple[float, float]:
    # This is the evaluator. The observer and planner have no world reference.
    target = world.target()
    patch, forecast = observer.predict()
    valid = target.mask.astype(bool)
    return (
        float(np.mean((patch[valid] - target.patch[valid]) ** 2)),
        float((forecast - float(target.next_center)) ** 2),
    )


def evaluate_policy(
    design: FieldDesign,
    seeds: list[int],
    policy: str,
    reward: RewardConfig = RewardConfig(),
) -> list[dict]:
    """Score each scenario with identical seeds and the upstream reward."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy {policy!r}")
    config = design.config
    rows = []
    for seed in seeds:
        rng = np.random.default_rng([seed, 3])
        world = FieldWorld(config, seed)
        observer = FourierObserver(design)
        reading = world.observe()
        observer.observe(reading)
        patch_mse, forecast_mse = _losses(world, observer)
        loss = patch_mse + FORECAST_WEIGHT * forecast_mse
        total_return = 0.0
        patch_errors, forecast_errors = [], []
        requested_moves = focused_readings = actual_moves = depth_moves = 0
        for _ in range(config.horizon):
            if policy in ("rollout", "one_step"):
                action = observer.choose(reward, lookahead=policy == "rollout")
            elif policy == "random":
                action = int(rng.integers(config.action_count))
            else:
                lens = Lens.WIDE if policy == "stationary_wide" else Lens.FOCUSED
                action = action_index(0, lens)
            previous_position = reading.position
            reading = world.step(action)
            observer.observe(reading)
            patch_mse, forecast_mse = _losses(world, observer)
            next_loss = patch_mse + FORECAST_WEIGHT * forecast_mse
            total_return += reward.reward(loss, next_loss, action)
            loss = next_loss
            patch_errors.append(patch_mse)
            forecast_errors.append(forecast_mse)
            requested_moves += bool(action // len(Lens))
            focused_readings += reading.lens == Lens.FOCUSED
            actual_moves += previous_position != reading.position
            depth_moves += config.dimensions == 3 and previous_position[0] != reading.position[0]
        rows.append({
            "scenario_seed": seed,
            "return": total_return,
            "patch_mse": float(np.mean(patch_errors)),
            "forecast_mse": float(np.mean(forecast_errors)),
            "move_fraction": requested_moves / config.horizon,
            "actual_move_fraction": actual_moves / config.horizon,
            "focus_fraction": focused_readings / config.horizon,
            "depth_move_fraction": depth_moves / config.horizon,
        })
    return rows
