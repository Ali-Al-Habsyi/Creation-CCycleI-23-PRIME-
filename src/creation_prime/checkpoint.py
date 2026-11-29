"""Portable graph and tensor checkpoints with atomic writes."""

from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os

import torch

from .model import Crystal
from .schema import Graph


@contextmanager
def stage(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=f".{path.name}-", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def json_file(path: Path, payload: dict | list) -> None:
    with stage(path) as temporary:
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save(path: Path, model: Crystal) -> None:
    payload = {
        "format": 1,
        "graph": json.dumps(asdict(model.graph), allow_nan=False),
        "weights": {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()},
    }
    with stage(path) as temporary:
        torch.save(payload, temporary)


def load(path: Path, *, device: str = "cpu") -> Crystal:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != 1:
        raise ValueError("Unsupported crystal checkpoint")
    graph = Graph.read(json.loads(payload["graph"]))
    weights = payload["weights"]
    dtype = next(iter(weights.values())).dtype
    if not dtype.is_floating_point:
        raise ValueError("Checkpoint requires floating model parameters")
    model = Crystal(graph).to(device=device, dtype=dtype)
    model.load_state_dict(weights, strict=True)
    return model.eval()
