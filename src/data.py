"""Independent deterministic RNG streams for each training-point category."""

import numpy as np
import torch
from .config import Config
from .physics import exact


def generate(config: Config) -> dict[str, np.ndarray]:
    """Generate labels only for observations, boundaries and initial conditions.

    Noise standard deviation is relative to max_x u(x,0)=1. Changing the
    observation count never changes the collocation/BC/IC random streams.
    """
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(config.seed).spawn(5)]
    # Sample x and t separately so smaller observation sets are nested prefixes.
    obs = np.column_stack([rngs[0].random(config.observations), rngs[1].random(config.observations)])
    values = exact(obs[:, :1], obs[:, 1:], config.true_alpha)
    noise = rngs[4].normal(0, config.noise, values.shape)
    col = rngs[2].uniform(np.finfo(float).eps, 1, (config.collocation, 2))
    bc = np.column_stack([np.arange(config.boundary) % 2, rngs[3].random(config.boundary)])
    ic = np.column_stack([rngs[3].random(config.initial), np.zeros(config.initial)])
    return {
        "observations": obs,
        "temperatures": values + noise,
        "collocation": col,
        "boundary": bc,
        "boundary_targets": np.zeros((len(bc), 1)),
        "initial": ic,
        "initial_targets": np.sin(np.pi * ic[:, :1]),
    }


def tensors(data: dict[str, np.ndarray], precision: str) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(v, dtype=getattr(torch, precision), device="cpu") for k, v in data.items()}


def evaluation_grid(alpha: float, nx: int = 101, nt: int = 101):
    """Separate dense grid; never passed to the trainer."""
    x, t = np.linspace(0, 1, nx), np.linspace(0, 1, nt)
    xx, tt = np.meshgrid(x, t)
    points = np.column_stack([xx.ravel(), tt.ravel()])
    return x, t, points, exact(points[:, :1], points[:, 1:], alpha)
