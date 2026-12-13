"""Held-out numerical validation and complete reproducible run artifacts."""

from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from scipy.interpolate import RegularGridInterpolator
from .baselines import estimate_diffusivity, finite_difference
from .config import Config
from .data import evaluation_grid
from .losses import residual
from .physics import exact
from .utils import save_checkpoint, write_json


def solution_metrics(predicted: np.ndarray, target: np.ndarray) -> dict[str, float]:
    predicted, target = np.asarray(predicted).ravel(), np.asarray(target).ravel()
    if predicted.shape != target.shape or not len(target):
        raise ValueError("equal nonempty prediction and target shapes required")
    error = predicted - target
    denominator = np.linalg.norm(target)
    if denominator == 0:
        raise ValueError("relative L2 is undefined for a zero reference field")
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "relative_l2": float(np.linalg.norm(error) / denominator),
        "max_absolute_error": float(np.max(np.abs(error))),
    }


def parameter_metrics(estimate: float, truth: float) -> dict[str, float]:
    return {
        "alpha": estimate,
        "alpha_absolute_error": abs(estimate - truth),
        "alpha_relative_error": abs(estimate - truth) / truth,
    }


def predict(model, points: np.ndarray) -> np.ndarray:
    """Predict temperatures without retaining a gradient graph."""
    with torch.inference_mode():
        return model(torch.as_tensor(points, dtype=next(model.parameters()).dtype, device="cpu")).numpy()


def evaluate(model, config: Config) -> tuple[dict, dict]:
    x, t, points, target = evaluation_grid(config.true_alpha)
    predict(model, points[:10])  # inference warm-up excluded from timing
    start = perf_counter()
    prediction = predict(model, points)
    inference_seconds = perf_counter() - start
    metrics = {**solution_metrics(prediction, target), "inference_seconds": inference_seconds}
    if config.problem != "supervised":
        metrics.update(parameter_metrics(float(model.alpha.detach()), config.true_alpha))
        # Different seed stream and unseen random coordinates; gradients only here.
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, 987654]))
        dtype = next(model.parameters()).dtype
        col = torch.tensor(rng.random((1000, 2)), dtype=dtype)
        metrics["pde_residual_mse"] = float(residual(model, col).detach().square().mean())
    xx = np.linspace(0, 1, 201)
    bc = np.column_stack([np.tile([0.0, 1.0], 201), np.repeat(xx, 2)])
    ic = np.column_stack([xx, np.zeros_like(xx)])
    metrics["boundary_mse"] = float(np.mean(predict(model, bc) ** 2))
    metrics["initial_mse"] = float(np.mean((predict(model, ic) - np.sin(np.pi * xx[:, None])) ** 2))
    return metrics, {"x": x, "t": t, "points": points, "exact": target, "prediction": prediction}


def run_and_save(config: Config, output: Path, verbose: bool = True, progress=None) -> dict:
    """Train, validate and save a self-contained run directory (never used as labels)."""
    from .train import train_config

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # A report marks completion; failed reruns must not leave an old report.
    (output / "report.json").unlink(missing_ok=True)
    model, data, history, timing, replay = train_config(config, verbose, progress)
    metrics, grid = evaluate(model, config)
    metrics.update(timing)
    start = perf_counter()
    ls_alpha = estimate_diffusivity(data["observations"], data["temperatures"], config.initial_alpha)
    ls_seconds = perf_counter() - start
    ls_metrics = parameter_metrics(ls_alpha, config.true_alpha)
    ls_metrics.update(
        solution_metrics(exact(grid["points"][:, :1], grid["points"][:, 1:], ls_alpha), grid["exact"])
    )
    ls_metrics["estimation_seconds"] = ls_seconds
    start = perf_counter()
    fx, ft, fu = finite_difference(config.true_alpha)
    fd_seconds = perf_counter() - start
    fd = RegularGridInterpolator((ft, fx), fu)(grid["points"][:, [1, 0]])[:, None]
    fd_metrics = solution_metrics(fd, grid["exact"])
    fd_metrics["solve_seconds"] = fd_seconds
    grid["finite_difference"] = fd
    save_checkpoint(output / "model.pt", model, config)
    np.savez_compressed(output / "data.npz", **data)
    np.savez_compressed(output / "evaluation.npz", **grid)
    np.savez_compressed(output / "replay.npz", **replay)
    history.to_csv(output / "history.csv", index=False)
    report = {
        "config": config.to_dict(),
        "metrics": metrics,
        "least_squares": ls_metrics,
        "finite_difference": fd_metrics,
        "schema_version": 2,
    }
    pd.DataFrame([{**config.to_dict(), **metrics}]).drop(columns="weights").to_csv(
        output / "metrics.csv", index=False
    )
    # Publish the completion marker only after all other artifacts were saved.
    write_json(output / "report.json", report)
    if verbose:
        print(
            f"Saved {output}: relative L2={metrics['relative_l2']:.4g}, "
            f"alpha={metrics.get('alpha', 'not estimated')}, train={timing['training_seconds']:.2f}s",
            flush=True,
        )
    return report
