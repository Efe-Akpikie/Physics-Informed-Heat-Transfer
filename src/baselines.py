"""Conventional solvers exploiting the structure of this simple problem."""
import math
import numpy as np
from scipy.optimize import least_squares
from .physics import exact


def finite_difference(alpha: float, nx: int = 101, nt: int | None = None):
    """Explicit FTCS with r=alpha*dt/dx² <= 1/2; returns x,t,u[t,x].

    With nt omitted, choose the smallest stable time mesh. User-specified
    unstable meshes raise an error instead of silently changing the mesh.
    """
    if not np.isfinite(alpha) or alpha <= 0 or type(nx) is not int or nx < 3:
        raise ValueError("positive finite alpha and integer nx >= 3 required")
    dx = 1 / (nx - 1)
    nt = max(2, math.ceil(2 * alpha / dx**2) + 1) if nt is None else nt
    if type(nt) is not int or nt < 2:
        raise ValueError("nt must be an integer >= 2")
    r = alpha / ((nt - 1) * dx**2)
    if r > 0.5 + 1e-14:
        raise ValueError(f"unstable FTCS grid: alpha*dt/dx²={r:.6g} > 0.5")
    x, t = np.linspace(0, 1, nx), np.linspace(0, 1, nt)
    u = np.zeros((nt, nx))
    u[0, 1:-1] = np.sin(np.pi * x[1:-1])
    for j in range(nt - 1):
        u[j + 1, 1:-1] = u[j, 1:-1] + r * (u[j, 2:] - 2*u[j, 1:-1] + u[j, :-2])
    return x, t, u


def estimate_diffusivity(points: np.ndarray, values: np.ndarray,
                         initial_alpha: float = 0.5) -> float:
    """Positive nonlinear least squares using the closed-form solution."""
    result = least_squares(lambda a: (exact(points[:, :1], points[:, 1:], a[0])
                                      - values.reshape(-1, 1)).ravel(),
                           [initial_alpha], bounds=(1e-10, np.inf))
    if not result.success:
        raise RuntimeError(result.message)
    return float(result.x[0])
