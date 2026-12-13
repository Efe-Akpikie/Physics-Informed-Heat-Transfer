"""Analytical reference solution; works with NumPy arrays and torch tensors."""

import math
import numpy as np
import torch


def exact(x, t, alpha: float):
    """Return exp(-alpha*pi²*t) sin(pi*x) on the unit space-time square."""
    if isinstance(x, torch.Tensor):
        return torch.exp(-alpha * math.pi**2 * t) * torch.sin(math.pi * x)
    return np.exp(-alpha * math.pi**2 * t) * np.sin(math.pi * x)
