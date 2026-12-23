"""Small shared helpers: seeding, device, B-spline basis, logging."""
from __future__ import annotations

import json
import os
import random
import time

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def bspline_basis(horizon: int, n_ctrl: int, degree: int = 3) -> np.ndarray:
    """Clamped uniform B-spline basis, shape [horizon, n_ctrl].

    Row t gives the weights of the n_ctrl control points for step t, so a chunk is
    basis @ ctrl. Evaluated at the step centers u = (t + 0.5) / horizon.
    """
    if n_ctrl <= degree:
        raise ValueError("n_ctrl must be > degree")
    n_inner = n_ctrl - degree - 1
    knots = np.concatenate([
        np.zeros(degree + 1),
        np.linspace(0, 1, n_inner + 2)[1:-1],
        np.ones(degree + 1),
    ])
    u = (np.arange(horizon) + 0.5) / horizon

    def N(i, p, x):
        if p == 0:
            return ((knots[i] <= x) & (x < knots[i + 1])).astype(float)
        out = np.zeros_like(x)
        d1 = knots[i + p] - knots[i]
        d2 = knots[i + p + 1] - knots[i + 1]
        if d1 > 0:
            out += (x - knots[i]) / d1 * N(i, p - 1, x)
        if d2 > 0:
            out += (knots[i + p + 1] - x) / d2 * N(i + 1, p - 1, x)
        return out

    B = np.stack([N(i, degree, u) for i in range(n_ctrl)], axis=1)
    B /= B.sum(axis=1, keepdims=True)  # partition of unity (guards the u=1 edge)
    return B.astype(np.float32)


class Logger:
    """Prints and appends JSON lines to a log file."""

    def __init__(self, path: str | None = None, every: int = 100):
        self.path = path
        self.every = every
        self.t0 = time.time()
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def log(self, step: int, metrics: dict, force: bool = False):
        if not force and step % self.every != 0:
            return
        m = {k: (float(v) if hasattr(v, "__float__") else v) for k, v in metrics.items()}
        m["step"] = step
        m["time_s"] = round(time.time() - self.t0, 1)
        msg = " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items())
        print(msg, flush=True)
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(m) + "\n")


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
