"""Reproducibility, configuration, and small shared helpers.

Determinism is a first-class concern here: a benchmark whose numbers move between
runs cannot support a claim about hardware robustness. Every experiment threads a
single integer seed through Python, NumPy, and Torch, and the analog device model
draws its stochastic non-idealities from an explicitly-seeded generator.
"""

from __future__ import annotations

import dataclasses
import os
import random
from typing import Any, Dict

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """Seed every RNG we rely on so a run is bit-reproducible on CPU."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Deterministic CPU math; we never assume a GPU in this project.
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device() -> torch.device:
    """CPU by design. The whole point is that this runs anywhere in minutes."""
    return torch.device("cpu")


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclasses.dataclass
class RunningMean:
    """A tiny numerically-stable running average for loss/accuracy logging."""

    total: float = 0.0
    count: int = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += float(value) * n
        self.count += n

    @property
    def value(self) -> float:
        return self.total / self.count if self.count else 0.0
