import numpy as np
import pytest
from src.baselines import finite_difference, estimate_diffusivity
from src.config import Config
from src.data import generate
from src.physics import exact


def test_stability_and_refinement():
    with pytest.raises(ValueError, match="unstable"):
        finite_difference(0.1, nx=51, nt=10)
    errors = []
    for nx in (11, 21, 41):
        x, t, u = finite_difference(0.1, nx)
        errors.append(np.max(np.abs(u[-1] - exact(x, t[-1], 0.1))))
        np.testing.assert_array_equal(u[:, [0, -1]], 0)
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < errors[0] / 10


def test_noise_free_least_squares():
    data = generate(Config(noise=0))
    estimate = estimate_diffusivity(data["observations"], data["temperatures"])
    assert estimate == pytest.approx(0.1, abs=1e-7)
