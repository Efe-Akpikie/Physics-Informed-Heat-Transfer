import torch
from src.config import Config
from src.data import generate, tensors
from src.losses import components, derivatives
from src.model import HeatPINN


def test_known_derivatives():
    points = torch.rand(9, 2, dtype=torch.float64)
    ut, uxx = derivatives(lambda p: p[:, :1] ** 3 + p[:, 1:] ** 2, points)
    torch.testing.assert_close(ut, 2 * points[:, 1:])
    torch.testing.assert_close(uxx, 6 * points[:, :1])


def test_losses_and_alpha_gradient():
    model = HeatPINN()
    config = Config(collocation=12, observations=8, boundary=8, initial=8)
    total, parts = components(model, tensors(generate(config), config.precision), config.weights)
    assert all(v.ndim == 0 and torch.isfinite(v) for v in parts.values())
    total.backward()
    assert model.raw_alpha.grad is not None
    assert torch.isfinite(model.raw_alpha.grad)
    assert abs(model.raw_alpha.grad.item()) > 0
