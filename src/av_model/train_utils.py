from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not bool(deterministic)


@dataclass
class RunningAverage:
    total: float = 0.0
    count: int = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += value * n
        self.count += n

    @property
    def avg(self) -> float:
        if self.count == 0:
            return 0.0
        return self.total / self.count


def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(pred - target))


def configure_compute_limits_from_env() -> dict[str, int]:
    """Apply optional torch thread limits from environment variables.

    Supported env vars:
    - PX_MAX_CPU_THREADS: value for torch.set_num_threads
    - PX_MAX_INTEROP_THREADS: value for torch.set_num_interop_threads
    """
    applied: dict[str, int] = {}

    max_threads_raw = (os.getenv("PX_MAX_CPU_THREADS") or "").strip()
    if max_threads_raw:
        max_threads = max(1, int(max_threads_raw))
        torch.set_num_threads(max_threads)
        applied["num_threads"] = max_threads

    interop_threads_raw = (os.getenv("PX_MAX_INTEROP_THREADS") or "").strip()
    if interop_threads_raw:
        interop_threads = max(1, int(interop_threads_raw))
        torch.set_num_interop_threads(interop_threads)
        applied["num_interop_threads"] = interop_threads

    return applied
