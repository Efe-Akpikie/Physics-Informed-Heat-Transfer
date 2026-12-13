"""Warm-up then repeated fixed-length Adam benchmarks; no simultaneous workers."""
import argparse
from dataclasses import replace
import os
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from src.config import Config
from src.data import generate, tensors, evaluation_grid
from src.evaluate import predict
from src.model import HeatPINN
from src.train import fit
from src.utils import configure_cpu, hardware, write_json


def benchmark(output="results/cpu_benchmark", iterations=100, repeats=3,
              threads=None, collocations=None, widths=None):
    if iterations < 1 or repeats < 1:
        raise ValueError("iterations and repeats must be positive")
    threads = threads or [v for v in (1, 2, 4, 8) if v <= (os.cpu_count() or 1)]
    collocations = collocations or [100, 250, 500, 1000, 2000]
    widths = widths or [16, 32, 64]
    # One-factor-at-a-time design: avoid an expensive full Cartesian sweep.
    cases = {(t, 1000, 32) for t in threads}
    cases |= {(1, n, 32) for n in collocations}
    cases |= {(1, 1000, w) for w in widths}
    rows = []
    for nthreads, ncol, width in sorted(cases):
        for repeat in range(repeats):
            config = replace(Config(), threads=nthreads, collocation=ncol, width=width)
            configure_cpu(config)
            data = tensors(generate(config), config.precision)
            model = HeatPINN(width=width)
            fit(model, data, strategy="adam", adam_iterations=10, verbose=False)
            _, timing = fit(model, data, strategy="adam", adam_iterations=iterations, verbose=False)
            points = evaluation_grid(.1)[2]
            predict(model, points)
            start = perf_counter()
            predict(model, points)
            inference = perf_counter() - start
            per_iteration = timing["training_seconds"] / iterations
            row = {"threads": nthreads, "collocation": ncol, "width": width,
                   "repeat": repeat, "iterations": iterations, "warmup_iterations": 10,
                   "seconds_per_iteration": per_iteration,
                   "seconds_per_objective_evaluation": timing["training_seconds"] / timing["objective_evaluations"],
                   "iterations_per_second": 1 / per_iteration,
                   "inference_seconds": inference, "precision": "float32"}
            rows.append(row)
        print(f"CPU threads={nthreads}, collocation={ncol}, width={width}: "
              f"{np.mean([r['seconds_per_iteration'] for r in rows[-repeats:]])*1000:.3f} ms/iteration", flush=True)
    frame = pd.DataFrame(rows)
    group = ["threads", "collocation", "width"]
    summary = frame.groupby(group).agg(seconds_per_iteration=("seconds_per_iteration", "mean"),
              iteration_std=("seconds_per_iteration", "std"),
              seconds_per_objective_evaluation=("seconds_per_objective_evaluation", "mean"),
              iterations_per_second=("iterations_per_second", "mean"),
              inference_seconds=("inference_seconds", "mean")).reset_index()
    reference = summary.query("threads == 1 and collocation == 1000 and width == 32")["seconds_per_iteration"]
    summary["speedup_vs_one_thread"] = np.nan
    if len(reference):
        mask = (summary.collocation == 1000) & (summary.width == 32)
        summary.loc[mask, "speedup_vs_one_thread"] = float(reference.iloc[0]) / summary.loc[mask, "seconds_per_iteration"]
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path / "trials.csv", index=False)
    summary.to_csv(path / "summary.csv", index=False)
    write_json(path / "metadata.json", {"hardware": hardware(), "iterations": iterations,
               "repeats": repeats, "warmup": 10, "timing": "Adam objective/backward/update + history recording",
               "design": "one factor at a time; independent reinitialization per repeat; no full convergence claims",
               "default_adam_seconds_estimate": float(summary.query("threads == 2 and collocation == 1000 and width == 32")["seconds_per_iteration"].iloc[0]*2000) if 2 in threads else None})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/cpu_benchmark")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, nargs="+")
    parser.add_argument("--collocations", type=int, nargs="+")
    parser.add_argument("--widths", type=int, nargs="+")
    benchmark(**vars(parser.parse_args()))
