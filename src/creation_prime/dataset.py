"""Train/validation/test datasets with explicit observation masks and independent seeds."""

from dataclasses import dataclass
from pathlib import Path
import csv

import numpy as np
import torch
from torch import Tensor

from .layers import BoundedLinear
from .model import Crystal
from .schema import Graph
from .solve import Clamped, SolverOptions, infer


@dataclass(frozen=True)
class Samples:
    drives: Tensor
    targets: Tensor
    mask: Tensor

    def __post_init__(self) -> None:
        if self.drives.ndim != 2 or self.targets.ndim != 2 or not len(self.drives):
            raise ValueError("Sample drives and targets must be nonempty matrices")
        if len(self.drives) != len(self.targets) or self.targets.shape != self.mask.shape:
            raise ValueError("Samples must align across drives, target coordinates, and supervision mask")
        if self.mask.dtype != torch.bool or self.drives.dtype != self.targets.dtype:
            raise ValueError("Use boolean supervision and matching floating drives and targets")
        if not self.drives.is_floating_point() or len({self.mask.device, self.targets.device, self.drives.device}) != 1:
            raise ValueError("Sample tensors must share one device and use floating inputs")
        if not torch.isfinite(self.drives).all() or not torch.isfinite(self.targets[self.mask]).all():
            raise ValueError("Drives and observed targets must be finite")
        if not self.mask.any(dim=1).all():
            raise ValueError("Every sample needs at least one measured target")

    def select(self, index: Tensor) -> "Samples":
        return Samples(self.drives[index], self.targets[index], self.mask[index])


@dataclass(frozen=True)
class Splits:
    train: Samples
    validation: Samples
    test: Samples

    def check(self, graph: Graph) -> None:
        for sample in (self.train, self.validation, self.test):
            if sample.drives.shape[1] != graph.drive_width or sample.targets.shape[1] != graph.state_width:
                raise ValueError("Sample coordinates do not match the declared graph")


def generator(seed: int, stream: int) -> torch.Generator:
    number = int(np.random.SeedSequence([seed, stream]).generate_state(1, dtype=np.uint64)[0])
    return torch.Generator().manual_seed(number)


def teacher(graph: Graph, seed: int, *, interlink_gain: float = 0.87) -> Crystal:
    if not 0 < interlink_gain <= 1:
        raise ValueError("Teacher interlink strength must be in (0, 1]")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        model = Crystal(graph)
        for layer in model.modules():
            if isinstance(layer, BoundedLinear):
                rows = layer.weight.abs().sum(dim=-1, keepdim=True).clamp_min(1e-12)
                layer.weight.mul_(interlink_gain * layer.limit / rows)
        return model.eval()


@torch.no_grad()
def sample(
    model: Crystal, count: int, seed: int, stream: int, *,
    label_noise: float = 0.0, missing: float = 0.0, drive_scale: float = 0.9,
) -> Samples:
    if count < 1 or label_noise < 0 or not 0 <= missing < 1 or drive_scale <= 0:
        raise ValueError("Invalid synthetic sample settings")
    rng = generator(seed, stream)
    graph = model.graph
    drives = drive_scale * torch.randn(count, graph.drive_width, generator=rng)
    labels = torch.cat([
        infer(model, batch, SolverOptions(tolerance=3e-6)).state for batch in drives.split(256)
    ])
    if label_noise:
        labels += label_noise * torch.randn(labels.shape, generator=rng)
    mask = torch.rand(labels.shape, generator=rng) >= missing
    empty = ~mask.any(dim=1)
    if empty.any():
        coordinates = torch.randint(graph.state_width, (int(empty.sum()),), generator=rng)
        mask[empty, coordinates] = True
    return Samples(drives, labels, mask)


def synthetic(
    graph: Graph, teacher_seed: int, seed: int, *, sizes: tuple[int, int, int],
    label_noise: float = 0.002, missing: float = 0.0,
) -> Splits:
    target = teacher(graph, teacher_seed)
    return Splits(
        sample(target, sizes[0], seed, 1, label_noise=label_noise, missing=missing),
        sample(target, sizes[1], seed, 2),
        sample(target, sizes[2], seed, 3),
    )


def columns(graph: Graph) -> tuple[list[str], list[str]]:
    x = [f"{node.id}.input.{i}" for node in graph.nodes for i in range(node.drive)]
    y = [f"{node.id}.state.{i}" for node in graph.nodes for i in range(node.width)]
    return x, y


def _read_columns(path: Path, graph: Graph, with_targets: bool) -> tuple[Tensor, Clamped | None]:
    xcols, ycols = columns(graph)
    inputs, targets, mask = [], [], []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        present = reader.fieldnames or []
        if len(set(present)) != len(present):
            raise ValueError(f"Duplicate column names in {path}")
        required = set(xcols + (ycols if with_targets else []))
        if required - set(present):
            raise ValueError(f"{path} is missing columns {sorted(required - set(present))}")
        for row_number, row in enumerate(reader, 2):
            try:
                inputs.append([float(row[name]) for name in xcols])
                if with_targets:
                    populated = [bool((row[name] or "").strip()) for name in ycols]
                    mask.append(populated)
                    targets.append([float(row[name]) if keep else 0.0 for name, keep in zip(ycols, populated)])
            except (ValueError, TypeError) as error:
                raise ValueError(f"Invalid numeric input at {path}:{row_number}") from error
    if not inputs:
        raise ValueError(f"No data rows in {path}")
    drives = torch.tensor(inputs, dtype=torch.float32)
    if not torch.isfinite(drives).all():
        raise ValueError(f"Nonfinite drive values in {path}")
    if not with_targets:
        return drives, None
    measured = Clamped(torch.tensor(targets, dtype=torch.float32), torch.tensor(mask, dtype=torch.bool))
    measured.check(drives.new_zeros(len(drives), graph.state_width))
    return drives, measured


def load_csv(path: Path, graph: Graph, *, with_targets: bool = True) -> Samples | Tensor:
    """Read explicitly named local columns. A blank target is unobserved."""
    drives, measured = _read_columns(path, graph, with_targets)
    return drives if measured is None else Samples(drives, measured.values, measured.mask)


def load_measurements(path: Path, graph: Graph, *, dtype: torch.dtype = torch.float32) -> tuple[Tensor, Clamped]:
    """Read prediction inputs, allowing rows without observed state coordinates."""
    drives, measured = _read_columns(path, graph, True)
    return drives.to(dtype), Clamped(measured.values.to(dtype), measured.mask)


def save_csv(path: Path, graph: Graph, values: Samples) -> None:
    xcols, ycols = columns(graph)
    with path.open("w", encoding="utf-8", newline="") as stream:
        output = csv.writer(stream, lineterminator="\n")
        output.writerow(xcols + ycols)
        for x, y, mask in zip(values.drives.tolist(), values.targets.tolist(), values.mask.tolist()):
            output.writerow(x + [value if keep else "" for value, keep in zip(y, mask)])
