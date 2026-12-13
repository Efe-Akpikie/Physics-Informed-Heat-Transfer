"""Plain gradient descent and mini-batch stochastic gradient descent.

Both methods use the same gradient update, without momentum or adaptive
learning rates. Only the selection of training points differs.
"""

import argparse
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .config import Config
from .data import generate, tensors
from .losses import components
from .model import HeatPINN
from .utils import configure_runtime


# Coordinates and targets must stay paired when we sample mini-batches.
POINT_GROUPS = (
    ("observations", "temperatures", "data"),
    ("collocation", None, "pde"),
    ("boundary", "boundary_targets", "bc"),
    ("initial", "initial_targets", "ic"),
)


def sample_batch(data: dict, batch_size: int, generator: torch.Generator) -> dict:
    """Sample each category uniformly, preserving the full objective's weights.

    Each loss is a separate sample mean, so these mini-batches estimate the
    same weighted objective as GD. Small categories are used in full.
    """
    batch = {}
    for coordinates, targets, _ in POINT_GROUPS:
        count = len(data[coordinates])
        indices = (
            torch.arange(count)
            if batch_size >= count
            else torch.randperm(count, generator=generator)[:batch_size]
        )
        batch[coordinates] = data[coordinates][indices]
        if targets is not None:
            batch[targets] = data[targets][indices]
    return batch


def point_count(data: dict, weights: dict) -> int:
    """Count the points participating in active loss components."""
    return sum(len(data[name]) for name, _, loss in POINT_GROUPS if weights[loss] > 0)


def fit(
    model: HeatPINN,
    data: dict,
    *,
    strategy: str = "gd",
    iterations: int = 6000,
    learning_rate: float = 0.01,
    batch_size: int = 32,
    seed: int = 42,
    weights: dict | None = None,
    eval_every: int = 100,
    convergence_loss: float = 0.001,
    convergence_patience: int = 3,
    early_stopping: bool = False,
    verbose: bool = True,
    progress: Callable[[dict], None] | None = None,
):
    """Train without knowing the reference diffusivity or evaluation field.

    We measure both methods on the complete fixed training set at common
    intervals. SGD's noisy mini-batch losses do not determine convergence.
    """
    if strategy not in {"gd", "sgd"}:
        raise ValueError("strategy must be gd or sgd")

    weights = dict(weights) if weights is not None else dict(pde=1.0, bc=1.0, ic=1.0, data=1.0)
    generator = torch.Generator().manual_seed(seed + 1729)
    # The same library update implements GD when the batch is the whole dataset.
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.0)

    start = perf_counter()
    history = []
    training_points = diagnostic_points = diagnostic_evaluations = 0
    consecutive_passes = 0
    convergence_step = convergence_seconds = None
    gradient_norm = 0.0
    update_loss = None

    # These small grids contain predictions only and are used for animation.
    replay_x, replay_t = np.linspace(0, 1, 41), np.linspace(0, 1, 31)
    xx, tt = np.meshgrid(replay_x, replay_t)
    replay_points = torch.tensor(
        np.column_stack([xx.ravel(), tt.ravel()]), dtype=next(model.parameters()).dtype
    )
    replay_steps, replay_fields, replay_alphas = [], [], []
    snapshot_every = max(1, int(np.ceil(iterations / (eval_every * 24)))) * eval_every

    def record(step: int) -> bool:
        nonlocal diagnostic_points, diagnostic_evaluations, consecutive_passes
        nonlocal convergence_step, convergence_seconds

        # Input derivatives still need autograd, but diagnostics never call
        # backward or update the model. Stored values retain no graph.
        total, parts = components(model, data, weights)
        total_value = float(total.detach())
        if not np.isfinite(total_value):
            raise FloatingPointError("Loss became non-finite. Try a smaller learning rate.")

        diagnostic_evaluations += 1
        diagnostic_points += point_count(data, weights)
        elapsed = perf_counter() - start
        consecutive_passes = consecutive_passes + 1 if total_value <= convergence_loss else 0
        if consecutive_passes >= convergence_patience and convergence_step is None:
            convergence_step, convergence_seconds = step, elapsed

        row = {
            "iteration": step,
            "total": total_value,
            **{name: float(value.detach()) for name, value in parts.items()},
            "alpha": float(model.alpha.detach()),
            "gradient_norm": gradient_norm,
            "update_loss": update_loss,
            "elapsed_seconds": elapsed,
            "training_points_processed": training_points,
            "diagnostic_points_processed": diagnostic_points,
            "points_processed": training_points + diagnostic_points,
            "objective_evaluations": step + diagnostic_evaluations,
        }
        history.append(row)

        stopping = early_stopping and convergence_step is not None
        if step == 0 or step % snapshot_every == 0 or step == iterations or stopping:
            with torch.inference_mode():
                field = model(replay_points).numpy().reshape(len(replay_t), len(replay_x))
            replay_fields.append(field)
            replay_steps.append(step)
            replay_alphas.append(row["alpha"])

        if verbose:
            print(
                f"{strategy.upper():3s} update={step:6d} full_loss={total_value:.4e} "
                f"alpha={row['alpha']:.5f} elapsed={elapsed:.1f}s",
                flush=True,
            )
        if progress is not None:
            progress(dict(row))
        return stopping

    initial_stopping = record(0)
    step = 0
    # Initialization is a genuine check too: an already-satisfied early-stop
    # criterion should not cause an unnecessary parameter update.
    update_indices = () if initial_stopping else range(1, iterations + 1)
    for step in update_indices:
        batch = data if strategy == "gd" else sample_batch(data, batch_size, generator)
        optimizer.zero_grad(set_to_none=True)

        # Differentiate the PDE and all active conditions together.
        loss, _ = components(model, batch, weights)
        if not torch.isfinite(loss):
            raise FloatingPointError("Loss became non-finite. Try a smaller learning rate.")
        loss.backward()
        gradient_norm = float(
            torch.sqrt(
                sum(
                    parameter.grad.detach().square().sum()
                    for parameter in model.parameters()
                    if parameter.grad is not None
                )
            )
        )
        if not np.isfinite(gradient_norm):
            raise FloatingPointError("Gradients became non-finite. Try a smaller learning rate.")

        update_loss = float(loss.detach())
        optimizer.step()
        training_points += point_count(batch, weights)

        if step % eval_every == 0 or step == iterations:
            if record(step):
                break

    timing = {
        "training_seconds": perf_counter() - start,
        "optimizer_steps": step,
        "objective_evaluations": step + diagnostic_evaluations,
        "diagnostic_evaluations": diagnostic_evaluations,
        "training_points_processed": training_points,
        "diagnostic_points_processed": diagnostic_points,
        "points_processed": training_points + diagnostic_points,
        "converged": convergence_step is not None,
        "convergence_step": convergence_step,
        "convergence_seconds": convergence_seconds,
        "stopping_reason": "criterion reached"
        if early_stopping and convergence_step is not None
        else "update budget reached",
    }
    replay = {
        "x": replay_x,
        "t": replay_t,
        "iterations": np.asarray(replay_steps),
        "fields": np.asarray(replay_fields),
        "alphas": np.asarray(replay_alphas),
    }
    return pd.DataFrame(history), timing, replay


def train_config(config: Config, verbose: bool = True, progress=None):
    configure_runtime(config.seed)
    arrays = generate(config)
    model = HeatPINN(
        width=config.width,
        depth=config.depth,
        initial_alpha=config.true_alpha if config.problem == "forward" else config.initial_alpha,
        inverse=config.problem == "inverse",
        precision=config.precision,
    )
    weights = dict(config.weights)
    if config.problem == "supervised":
        weights = dict(pde=0.0, bc=0.0, ic=0.0, data=1.0)
    elif config.problem == "forward":
        weights["data"] = 0.0

    history, timing, replay = fit(
        model,
        tensors(arrays, config.precision),
        strategy=config.strategy,
        iterations=config.iterations,
        learning_rate=config.learning_rate,
        batch_size=config.batch_size,
        seed=config.seed,
        weights=weights,
        eval_every=config.eval_every,
        convergence_loss=config.convergence_loss,
        convergence_patience=config.convergence_patience,
        early_stopping=config.early_stopping,
        verbose=verbose,
        progress=progress,
    )
    return model, arrays, history, timing, replay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--output", default="results/research/default")
    parser.add_argument("--problem", choices=["inverse", "forward", "supervised"])
    parser.add_argument("--strategy", choices=["gd", "sgd"])
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--learning-rate", type=float)
    args = parser.parse_args()
    updates = {
        name: getattr(args, name)
        for name in ("problem", "strategy", "iterations", "learning_rate")
        if getattr(args, name) is not None
    }
    config = replace(Config.load(args.config), **updates)

    from .evaluate import run_and_save

    run_and_save(config, Path(args.output))


if __name__ == "__main__":
    main()
