"""Bounded interlink layers and exogenous sensor encoders."""

from collections.abc import Sequence
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .schema import Node


class Blend(nn.Module):
    """A learned convex combination of activations with Lipschitz constant one."""

    def __init__(self):
        super().__init__()
        self.logit = nn.Parameter(torch.randn(()) * 0.2)

    def forward(self, x: Tensor) -> Tensor:
        weight = torch.sigmoid(self.logit)
        return weight * torch.tanh(x) + (1 - weight) * F.softsign(x)


def activation(name: str) -> nn.Module:
    return {
        "identity": nn.Identity,
        "tanh": nn.Tanh,
        "relu": nn.ReLU,
        "softsign": nn.Softsign,
        "blend": Blend,
    }[name]()


class BoundedLinear(nn.Module):
    """Dense map with a hard infinity-operator-norm bound on its effective weight."""

    def __init__(self, inputs: int, outputs: int, limit: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(outputs, inputs))
        self.bias = nn.Parameter(torch.empty(outputs))
        self.limit = limit
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.weight.uniform_(-1, 1)
            row_sum = self.weight.abs().sum(dim=1, keepdim=True)
            self.weight.mul_(0.60 * self.limit / row_sum.clamp_min(1e-12))
            self.bias.uniform_(-0.04, 0.04)

    def effective_weight(self) -> Tensor:
        size = self.weight.abs().sum(dim=1, keepdim=True)
        scale = self.limit / size.clamp_min(self.limit)
        return self.weight * scale

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.effective_weight(), self.bias)


class BoundedStack(nn.Module):
    """Compose finite affine and activation layers under a product Lipschitz bound."""

    def __init__(
        self, inputs: int, outputs: int, hidden: Sequence[int], function: str, limit: float,
    ):
        super().__init__()
        sizes = (inputs, *hidden, outputs)
        layer_limit = limit ** (1.0 / (len(sizes) - 1))
        blocks = []
        for a, b in zip(sizes, sizes[1:]):
            blocks.extend((BoundedLinear(a, b, layer_limit), activation(function)))
        self.layers = nn.Sequential(*blocks)

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class TemporalConv(nn.Module):
    def __init__(self, channels: int, hidden: int, outputs: int, steps: int):
        super().__init__()
        self.channels = channels
        self.steps = steps
        self.convolve = nn.Conv1d(channels, hidden, kernel_size=3, padding=1)
        self.project = nn.Linear(hidden * steps, outputs)

    def forward(self, x: Tensor) -> Tensor:
        frames = x.reshape(x.shape[0], self.steps, self.channels).transpose(1, 2)
        return self.project(torch.tanh(self.convolve(frames)).flatten(1))


class TemporalGRU(nn.Module):
    def __init__(self, channels: int, hidden: int, outputs: int, steps: int):
        super().__init__()
        self.channels = channels
        self.steps = steps
        self.recurrent = nn.GRU(channels, hidden, batch_first=True)
        self.project = nn.Linear(hidden, outputs)

    def forward(self, x: Tensor) -> Tensor:
        frames = x.reshape(x.shape[0], self.steps, self.channels)
        outputs, _ = self.recurrent(frames)
        return self.project(outputs[:, -1])


class SensorAttention(nn.Module):
    """Scaled dot-product attention across the exogenous sensor sequence."""

    def __init__(self, channels: int, hidden: int, outputs: int, steps: int):
        super().__init__()
        self.channels = channels
        self.steps = steps
        self.hidden = hidden
        self.embed = nn.Linear(channels, hidden)
        self.positions = nn.Parameter(torch.randn(steps, hidden) * 0.1)
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.value = nn.Linear(hidden, hidden)
        self.project = nn.Linear(2 * hidden, outputs)

    def forward(self, x: Tensor) -> Tensor:
        frames = x.reshape(x.shape[0], self.steps, self.channels)
        embedded = torch.tanh(self.embed(frames) + self.positions)
        q = self.query(embedded[:, -1, :])
        k = self.key(embedded)
        v = self.value(embedded)
        weights = torch.softmax(torch.einsum("bth,bh->bt", k, q) / math.sqrt(self.hidden), dim=-1)
        pooled = torch.einsum("bth,bt->bh", v, weights)
        return self.project(torch.cat((embedded[:, -1], pooled), dim=-1))


def encoder(node: Node) -> nn.Module:
    if node.encoder == "linear":
        return nn.Linear(node.drive, node.width)
    if node.encoder == "mlp" or node.steps == 1:
        return nn.Sequential(
            nn.Linear(node.drive, node.encoder_width), nn.Tanh(),
            nn.Linear(node.encoder_width, node.width),
        )
    kind = {"conv": TemporalConv, "gru": TemporalGRU, "attention": SensorAttention}[node.encoder]
    return kind(node.drive // node.steps, node.encoder_width, node.width, node.steps)
