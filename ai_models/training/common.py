"""Shared training helpers used by all three training scripts.

Keeping the seed handling, the device selection and the metric helpers in
one place guarantees that the three models are trained reproducibly and that
their evaluation code follows the same conventions.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed: int = 42) -> None:
    """Seed every random number generator that influences training."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # deterministic cuDNN algorithms (slower, but reproducible)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover
        pass


def resolve_device(spec: str = "auto"):
    """Return the torch device to train on.

    ``auto`` uses CUDA when it is available and falls back to CPU otherwise,
    which keeps the project usable on machines without a GPU.
    """
    import torch

    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def worker_seed(worker_id: int) -> None:
    """DataLoader worker seeding so that the augmentation is reproducible."""
    seed = torch_initial_seed() % (2 ** 32)
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


def torch_initial_seed() -> int:
    import torch

    return int(torch.initial_seed())


class AverageMeter:
    """Running average of a scalar."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def write_metrics(folder: Path, payload: dict) -> Path:
    """Write the measured metrics next to the checkpoint."""
    import json

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "metrics.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
