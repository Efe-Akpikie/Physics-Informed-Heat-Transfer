from dataclasses import replace
import os
import numpy as np
import pytest
import torch
from src.config import Config
from src.evaluate import predict, run_and_save, solution_metrics
from src.train import train_config
from src.utils import save_checkpoint, load_checkpoint


@pytest.mark.parametrize('strategy,precision', [('adam', 'float32'), ('lbfgs', 'float32'),
                                              ('hybrid', 'float32'), ('hybrid', 'float64')])
def test_short_run_and_checkpoint(strategy, precision, tmp_path):
    config = Config(strategy=strategy, collocation=12, observations=8, boundary=8,
                    initial=8, adam_iterations=3, lbfgs_iterations=3, threads=1, precision=precision)
    model, data, history, timing = train_config(config, verbose=False)
    assert np.isfinite(history['total']).all()
    assert timing['objective_evaluations'] == len(history)
    assert timing['objective_evaluations'] >= timing['optimizer_steps']
    assert model.alpha.item() > 0
    path = tmp_path / 'model.pt'
    save_checkpoint(path, model, config)
    restored = load_checkpoint(path)
    np.testing.assert_array_equal(predict(model, data['observations']),
                                  predict(restored, data['observations']))
    torch.testing.assert_close(model.alpha, restored.alpha)


@pytest.mark.parametrize('value', [0, -1, 1.5, True, (os.cpu_count() or 1)+1])
def test_invalid_threads(value):
    with pytest.raises(ValueError):
        Config(threads=value)


def test_forward_and_supervised():
    base = Config(collocation=8, observations=8, boundary=8, initial=8,
                  adam_iterations=2, lbfgs_iterations=0, threads=1)
    forward, _, h, _ = train_config(replace(base, problem='forward'), verbose=False)
    assert forward.alpha.item() == pytest.approx(.1)
    assert (h['data'] == 0).all()
    _, _, h, _ = train_config(replace(base, problem='supervised'), verbose=False)
    assert (h[['pde', 'bc', 'ic']] == 0).all().all()


def test_saved_run(tmp_path):
    config = Config(collocation=8, observations=8, boundary=8, initial=8,
                    adam_iterations=2, lbfgs_iterations=0, threads=1)
    report = run_and_save(config, tmp_path, verbose=False)
    assert report['metrics']['pde_residual_mse'] >= 0
    assert (tmp_path / 'report.json').exists()
    assert (tmp_path / 'evaluation.npz').exists()
    assert solution_metrics(np.array([2., 4.]), np.array([1., 2.]))['relative_l2'] == 1
