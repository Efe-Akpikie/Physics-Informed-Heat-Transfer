"""Small, smooth temperature network with a positive diffusivity parameter."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class HeatPINN(nn.Module):
    def __init__(
        self,
        width: int = 32,
        depth: int = 3,
        initial_alpha: float = 0.5,
        inverse: bool = True,
        precision: str = "float32",
    ):
        super().__init__()
        if width < 1 or depth < 1 or not math.isfinite(initial_alpha) or initial_alpha <= 0:
            raise ValueError("positive architecture dimensions and diffusivity required")
        layers = []
        # Smooth Tanh layers permit the second spatial derivatives in the PDE.
        for i in range(depth):
            layers.extend([nn.Linear(2 if i == 0 else width, width), nn.Tanh()])
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
        # Invert softplus stably so the initial physical value is exactly the
        # requested estimate, rather than the raw unconstrained parameter.
        raw = torch.tensor(
            initial_alpha + math.log(-math.expm1(-initial_alpha)), dtype=getattr(torch, precision)
        )
        if inverse:
            self.raw_alpha = nn.Parameter(raw)
        else:
            self.register_buffer("raw_alpha", raw)
        self.to(device="cpu", dtype=getattr(torch, precision))

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha) + torch.finfo(self.raw_alpha.dtype).tiny

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        return self.network(points)

    @property
    def network_parameters(self) -> int:
        return sum(p.numel() for p in self.network.parameters())
