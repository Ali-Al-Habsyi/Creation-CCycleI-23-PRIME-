"""A finite fitted deep Q controller over a calibrated architecture bank."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from .dataset import generator
from .metrics import audit, snapshot


@dataclass(frozen=True)
class Replay:
    beliefs: Tensor
    regimes: Tensor
    values: Tensor
    switch_fee: float
    discount: float

    @classmethod
    def from_numpy(
        cls, histories: np.ndarray, regimes: np.ndarray, risk: np.ndarray,
        fee: float, discount: float,
    ) -> "Replay":
        if histories.ndim != 3 or histories.shape[:2] != regimes.shape:
            raise ValueError("Belief replay needs aligned scenario and tick coordinates")
        classes = histories.shape[-1]
        if risk.shape != (classes, classes) or (regimes < 0).any() or (regimes >= classes).any():
            raise ValueError("Calibration table and regimes must agree with the number of architectures")
        if not np.allclose(histories.sum(axis=-1), 1.0) or not (histories >= 0).all():
            raise ValueError("Beliefs must form probability distributions")
        if not np.isfinite(risk).all() or fee < 0 or not 0 < discount < 1:
            raise ValueError("Replay needs finite costs and a discount in (0, 1)")
        return cls(
            torch.tensor(histories, dtype=torch.float32), torch.tensor(regimes, dtype=torch.int64),
            torch.tensor(risk, dtype=torch.float32), fee, discount,
        )

    @property
    def width(self) -> int:
        return self.beliefs.shape[-1]

    def draw(self, amount: int, rng: torch.Generator) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        n, horizon, k = self.beliefs.shape
        episode = torch.randint(n, (amount,), generator=rng)
        tick = torch.randint(horizon, (amount,), generator=rng)
        old = torch.randint(k, (amount,), generator=rng)
        selected = torch.randint(k, (amount,), generator=rng)
        current = features(self.beliefs[episode, tick], old, horizon - tick, horizon)
        later_tick = torch.minimum(tick + 1, torch.full_like(tick, horizon - 1))
        later = features(self.beliefs[episode, later_tick], selected, horizon - tick - 1, horizon)
        charge = self.switch_fee * (old != selected)
        reward = -self.values[self.regimes[episode, tick], selected] - charge
        remaining = (tick + 1 < horizon).float() * self.discount
        return current, selected, reward, later, remaining


def features(belief: Tensor, current: Tensor, ticks_remaining: Tensor, horizon: int) -> Tensor:
    architecture = nn.functional.one_hot(current, num_classes=belief.shape[-1]).float()
    time = (ticks_remaining / horizon).float().unsqueeze(-1)
    return torch.cat((belief, architecture, time), dim=-1)


class DeepSwitch(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.maps = nn.Sequential(
            nn.Linear(2 * width + 1, 48), nn.Tanh(),
            nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, width),
        )

    def forward(self, layer: Tensor) -> Tensor:
        return self.maps(layer)

    @torch.no_grad()
    def choose(self, belief: np.ndarray, current: np.ndarray, tick: int, horizon: int) -> np.ndarray:
        b = torch.tensor(belief, dtype=torch.float32)
        a = torch.from_numpy(current)
        remaining = torch.full((len(a),), horizon - tick, dtype=torch.float32)
        return self(features(b, a, remaining, horizon)).argmax(dim=-1).numpy()


@dataclass(frozen=True)
class QSettings:
    updates: int = 1800
    batch: int = 192
    target_update: int = 45
    step: float = 0.002
    seed: int = 85597

    def __post_init__(self) -> None:
        if min(self.updates, self.batch, self.target_update) < 1 or self.step <= 0 or self.seed < 0:
            raise ValueError("Invalid deep Q training settings")


def learn(replay: Replay, settings: QSettings = QSettings()) -> tuple[DeepSwitch, dict]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(settings.seed)
        model = DeepSwitch(replay.width)
        target = DeepSwitch(replay.width).eval()
    target.load_state_dict(model.state_dict())
    before, _ = snapshot(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.step)
    rng = generator(settings.seed, 131)
    metrics = []
    fixed = replay.draw(512, generator(settings.seed, 132))
    for i in range(settings.updates):
        current, selected, reward, later, discounts = replay.draw(settings.batch, rng)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(current).gather(1, selected[:, None]).squeeze(1)
        with torch.no_grad():
            chosen = model(later).argmax(dim=-1)
            future = target(later).gather(1, chosen[:, None]).squeeze(1)
            outcome = reward + discounts * future
        loss = nn.functional.smooth_l1_loss(prediction, outcome)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if (i + 1) % settings.target_update == 0:
            target.load_state_dict(model.state_dict())
        if i % 100 == 0 or i + 1 == settings.updates:
            x, action, instant, future, discount = fixed
            with torch.no_grad():
                estimate = model(x).gather(1, action[:, None]).squeeze(1)
                expected = instant + discount * target(future).amax(dim=-1)
                residual = (estimate - expected).square().mean()
            metrics.append({"step": i + 1, "estimated_bellman_mse_at_snapshot": float(residual)})
    after, _ = snapshot(model)
    return model.eval(), {"parameter_audit": audit(before, after), "trend": metrics}
