"""Differentiable strong-form heat equation residual and independent losses."""

import torch
from .model import HeatPINN


def derivatives(model, points: torch.Tensor):
    """Compute u_t and u_xx, retaining graphs needed for parameter gradients."""
    # Fresh coordinates prevent dependencies between optimization steps.
    points = points.detach().requires_grad_(True)
    u = model(points)
    # MLP samples are independent. Differentiating the sum of their outputs
    # gives the time and spatial gradients for each coordinate row.
    grad = torch.autograd.grad(u, points, torch.ones_like(u), create_graph=True)[0]
    # Differentiate u_x once more, selecting x rather than t afterward.
    second = torch.autograd.grad(grad[:, :1], points, torch.ones_like(grad[:, :1]), create_graph=True)[0]
    return grad[:, 1:], second[:, :1]


def residual(model: HeatPINN, points: torch.Tensor) -> torch.Tensor:
    ut, uxx = derivatives(model, points)
    return ut - model.alpha * uxx


def pde_loss(model, points):
    return residual(model, points).square().mean()


def boundary_loss(model, points, targets):
    return (model(points) - targets).square().mean()


def initial_loss(model, points, targets):
    return (model(points) - targets).square().mean()


def observation_loss(model, points, targets):
    return (model(points) - targets).square().mean()


def components(model, data, weights):
    """Skip zero-weight components, especially derivatives for supervised runs."""
    # Inactive terms incur no derivative work in the observation-only control.
    zero = next(model.parameters()).new_zeros(())
    parts = {
        "pde": pde_loss(model, data["collocation"]) if weights["pde"] else zero,
        "bc": boundary_loss(model, data["boundary"], data["boundary_targets"]) if weights["bc"] else zero,
        "ic": initial_loss(model, data["initial"], data["initial_targets"]) if weights["ic"] else zero,
        "data": observation_loss(model, data["observations"], data["temperatures"])
        if weights["data"]
        else zero,
    }
    return sum(weights[k] * v for k, v in parts.items()), parts
