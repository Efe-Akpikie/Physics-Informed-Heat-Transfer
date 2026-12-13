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
    assert a['observations'].shape == (100, 2)
    assert a['temperatures'].shape == (100, 1)
    assert a['collocation'].shape == (1000, 2)
    assert a['boundary'].shape == (100, 2)
    assert a['initial'].shape == (100, 2)
    assert np.all((a['collocation'] > 0) & (a['collocation'] < 1))
    c = generate(replace(config, observations=25))
    np.testing.assert_array_equal(c['observations'], a['observations'][:25])
    np.testing.assert_array_equal(c['collocation'], a['collocation'])
    assert evaluation_grid(.1)[3].shape == (10201, 1)


def test_noise_distribution():
    clean = generate(Config(noise=0, observations=20000))
    noisy = generate(Config(noise=.05, observations=20000))
    noise = noisy['temperatures'] - clean['temperatures']
    assert abs(noise.mean()) < .002
    assert abs(noise.std() - .05) < .002
    np.testing.assert_array_equal(clean['temperatures'], exact(
        clean['observations'][:, :1], clean['observations'][:, 1:], .1))
