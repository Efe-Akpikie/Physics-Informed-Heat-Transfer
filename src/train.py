"""Full-batch CPU Adam and persistent-state L-BFGS training.

The trainer receives no reference diffusivity for inverse problems. Every
history row represents one backward objective evaluation at its trial point.
"""
import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import pandas as pd
import torch
from .config import Config
from .data import generate, tensors
from .losses import components
from .model import HeatPINN
from .utils import configure_cpu


def fit(model: HeatPINN, data: dict, *, strategy: str = "hybrid", adam_iterations: int = 2000,
        lbfgs_iterations: int = 500, adam_lr: float = 0.001, weights: dict | None = None,
        log_every: int = 100, early_stopping_loss: float = 0, verbose: bool = True):
    """Train with first/second input derivatives and gradients to softplus(alpha).

    One L-BFGS outer step requests at most one quasi-Newton iteration, with
    strong-Wolfe line search and persistent curvature history across steps.
    Its closure may be called several times, including rejected trial points.
    """
    if strategy not in {"adam", "lbfgs", "hybrid"}:
        raise ValueError("unknown strategy")
    weights = weights or dict(pde=1., bc=1., ic=1., data=1.)
    start, history, evaluation, step = perf_counter(), [], 0, 0
    parameters = list(model.parameters())

    def objective(optimizer, phase, iteration):
        nonlocal evaluation
        optimizer.zero_grad(set_to_none=True)
        loss, parts = components(model, data, weights)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        norm = torch.sqrt(sum(p.grad.detach().square().sum() for p in parameters if p.grad is not None))
        evaluation += 1
        row = {"phase": phase, "optimizer_step": step, "phase_iteration": iteration,
               "objective_evaluations": evaluation, "total": float(loss.detach()),
               **{k: float(v.detach()) for k, v in parts.items()},
               "alpha": float(model.alpha.detach()), "gradient_norm": float(norm),
               "elapsed_seconds": perf_counter() - start}
        history.append(row)
        if verbose and (evaluation == 1 or evaluation % log_every == 0):
            print(f"{phase:5s} step={step:5d} eval={evaluation:5d} "
                  f"loss={row['total']:.3e} alpha={row['alpha']:.6f} "
                  f"elapsed={row['elapsed_seconds']:.2f}s", flush=True)
        return loss

    if strategy in {"adam", "hybrid"}:
        optimizer = torch.optim.Adam(parameters, lr=adam_lr)
        for iteration in range(1, adam_iterations + 1):
            step += 1
            loss = objective(optimizer, "adam", iteration)
            optimizer.step()
            if early_stopping_loss and float(loss.detach()) <= early_stopping_loss:
                break
    if strategy in {"lbfgs", "hybrid"}:
        optimizer = torch.optim.LBFGS(parameters, max_iter=1, max_eval=25,
                                     history_size=50, line_search_fn="strong_wolfe")
        for iteration in range(1, lbfgs_iterations + 1):
            step += 1
            before = [p.detach().clone() for p in parameters]
            optimizer.step(lambda: objective(optimizer, "lbfgs", iteration))
            if early_stopping_loss and history[-1]["total"] <= early_stopping_loss:
                break
            if all(torch.equal(a, b) for a, b in zip(before, parameters)):
                break
    return pd.DataFrame(history), {"training_seconds": perf_counter()-start,
                                   "optimizer_steps": step, "objective_evaluations": evaluation}


def train_config(config: Config, verbose: bool = True):
    configure_cpu(config)
    arrays = generate(config)
    model = HeatPINN(config.width, config.depth,
                     config.true_alpha if config.problem == "forward" else config.initial_alpha,
                     inverse=config.problem == "inverse", precision=config.precision)
    weights = dict(config.weights)
    if config.problem == "supervised":
        weights = dict(pde=0., bc=0., ic=0., data=1.)
    if config.problem == "forward":
        weights["data"] = 0.  # Forward solver uses only known physics/IC/BC.
    history, timing = fit(model, tensors(arrays, config.precision), strategy=config.strategy,
                          adam_iterations=config.adam_iterations,
                          lbfgs_iterations=config.lbfgs_iterations, adam_lr=config.adam_lr,
                          weights=weights, log_every=config.log_every,
                          early_stopping_loss=config.early_stopping_loss, verbose=verbose)
    return model, arrays, history, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--output", default="results/default")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--problem", choices=["inverse", "forward", "supervised"])
    parser.add_argument("--strategy", choices=["adam", "lbfgs", "hybrid"])
    args = parser.parse_args()
    config = Config.load(args.config)
    updates = {k: getattr(args, k) for k in ("threads", "problem", "strategy") if getattr(args, k) is not None}
    config = replace(config, **updates)
    from .evaluate import run_and_save
    run_and_save(config, Path(args.output))


if __name__ == "__main__":
    main()
