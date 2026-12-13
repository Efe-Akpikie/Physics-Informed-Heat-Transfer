"""Small numerical regressions for the two gradient-update methods."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from src.config import Config
from src.evaluate import predict, run_and_save, solution_metrics
from src.train import train_config
from src.utils import load_checkpoint, save_checkpoint


@pytest.mark.parametrize(
    "strategy,precision",
    [
        ("gd", "float32"),
        ("sgd", "float32"),
        ("gd", "float64"),
        ("sgd", "float64"),
    ],
)
def test_short_run_and_checkpoint(strategy, precision, tmp_path):
    config = Config(
        strategy=strategy,
        precision=precision,
        collocation=12,
        observations=8,
        boundary=8,
        initial=8,
        iterations=3,
        batch_size=4,
        eval_every=1,
    )
    model, data, history, timing, replay = train_config(config, verbose=False)

    assert np.isfinite(history["total"]).all()
    assert timing["objective_evaluations"] == config.iterations + len(history)
    points_per_update = 36 if strategy == "gd" else 16
    assert timing["training_points_processed"] == config.iterations * points_per_update
    assert history.iteration.tolist() == [0, 1, 2, 3]
    assert replay["iterations"].tolist() == [0, 1, 2, 3]
    assert model.alpha.item() > 0

    path = tmp_path / "model.pt"
    save_checkpoint(path, model, config)
    restored = load_checkpoint(path)
    np.testing.assert_array_equal(
        predict(model, data["observations"]), predict(restored, data["observations"])
    )
    torch.testing.assert_close(model.alpha, restored.alpha)


def test_forward_and_supervised():
    base = Config(collocation=8, observations=8, boundary=8, initial=8, iterations=2)
    forward, _, history, _, _ = train_config(replace(base, problem="forward"), verbose=False)
    assert forward.alpha.item() == pytest.approx(0.1)
    assert (history["data"] == 0).all()

    _, _, history, _, _ = train_config(replace(base, problem="supervised"), verbose=False)
    assert (history[["pde", "bc", "ic"]] == 0).all().all()


def test_saved_run(tmp_path):
    config = Config(collocation=8, observations=8, boundary=8, initial=8, iterations=2)
    report = run_and_save(config, tmp_path, verbose=False)
    assert report["schema_version"] == 2
    assert report["metrics"]["pde_residual_mse"] >= 0
    assert (tmp_path / "report.json").exists()
    assert (tmp_path / "replay.npz").exists()
    assert solution_metrics(np.array([2.0, 4.0]), np.array([1.0, 2.0]))["relative_l2"] == 1


@pytest.mark.parametrize("patience,confirmation_step", [(1, 0), (3, 2)])
def test_convergence_uses_consecutive_full_objective_checks(patience, confirmation_step):
    config = Config(
        observations=8,
        collocation=8,
        boundary=8,
        initial=8,
        iterations=10,
        eval_every=1,
        convergence_loss=100.0,
        convergence_patience=patience,
        early_stopping=True,
    )
    model, _, history, timing, replay = train_config(config, verbose=False)
    assert timing["convergence_step"] == confirmation_step
    assert timing["optimizer_steps"] == confirmation_step
    assert history.iteration.tolist() == list(range(confirmation_step + 1))
    assert replay["iterations"][-1] == confirmation_step
    if confirmation_step == 0:
        assert timing["training_points_processed"] == 0
        assert all(parameter.grad is None for parameter in model.parameters())
