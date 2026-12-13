import pytest
import torch
from src.model import HeatPINN


def test_architecture_and_positivity():
    model = HeatPINN()
    assert model.network_parameters == 2241
    assert sum(p.numel() for p in model.parameters()) == 2242
    assert model(torch.rand(7, 2)).shape == (7, 1)
    for value in (-1000.0, 0.0, 1000.0):
        with torch.no_grad():
            model.raw_alpha.fill_(value)
        assert model.alpha.item() > 0
    assert not HeatPINN(inverse=False).raw_alpha.requires_grad


@pytest.mark.parametrize("alpha", [0, -1, float("nan")])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        HeatPINN(initial_alpha=alpha)
