from dataclasses import replace
import numpy as np
from src.config import Config
from src.data import generate, evaluation_grid
from src.physics import exact


def test_shapes_and_reproducibility():
    config = Config()
    a, b = generate(config), generate(config)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    assert a["observations"].shape == (config.observations, 2)
    assert a["temperatures"].shape == (config.observations, 1)
    assert a["collocation"].shape == (config.collocation, 2)
    assert a["boundary"].shape == (config.boundary, 2)
    assert a["initial"].shape == (config.initial, 2)
    assert np.all((a["collocation"] > 0) & (a["collocation"] < 1))
    c = generate(replace(config, observations=25))
    np.testing.assert_array_equal(c["observations"], a["observations"][:25])
    np.testing.assert_array_equal(c["collocation"], a["collocation"])
    assert evaluation_grid(0.1)[3].shape == (10201, 1)


def test_noise_distribution():
    clean = generate(Config(noise=0, observations=20000))
    noisy = generate(Config(noise=0.05, observations=20000))
    noise = noisy["temperatures"] - clean["temperatures"]
    assert abs(noise.mean()) < 0.002
    assert abs(noise.std() - 0.05) < 0.002
    np.testing.assert_array_equal(
        clean["temperatures"], exact(clean["observations"][:, :1], clean["observations"][:, 1:], 0.1)
    )
