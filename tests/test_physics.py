import numpy as np
import torch
from src.physics import exact
from src.losses import derivatives


def test_initial_and_boundary():
    x = np.linspace(0, 1, 100)
    np.testing.assert_allclose(exact(x, 0, 0.1), np.sin(np.pi * x))
    np.testing.assert_allclose(exact(np.zeros(100), x, 0.1), 0, atol=1e-14)
    np.testing.assert_allclose(exact(np.ones(100), x, 0.1), 0, atol=1e-14)


def test_analytical_pde():
    points = torch.rand(20, 2, dtype=torch.float64)
    ut, uxx = derivatives(lambda p: exact(p[:, :1], p[:, 1:], 0.1), points)
    torch.testing.assert_close(ut, 0.1 * uxx, atol=1e-12, rtol=1e-12)
