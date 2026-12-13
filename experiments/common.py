"""Matched experiment plans and reusable, recorded scientific trials."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.config import Config
from src.evaluate import run_and_save
from src.utils import write_json


STUDIES = {
    "single": (None, []),
    "optimizer_comparison": ("strategy", ["gd", "sgd"]),
    "noise_sensitivity": ("noise", [0.0, 0.01, 0.05, 0.10]),
    "data_efficiency": ("observations", [10, 25, 50, 100]),
    "diffusivity_recovery": ("true_alpha", [0.05, 0.10, 0.20]),
    "initialization_sensitivity": ("initial_alpha", [0.05, 0.20, 0.50]),
    "learning_rate": ("learning_rate", [0.005, 0.02, 0.05]),
    "batch_size": ("batch_size", [8, 32, 64]),
    "supervised_comparison": ("problem", ["inverse", "supervised"]),
}


def variants(name: str, base: Config, values: list | None = None) -> list[Config]:
    """Vary one factor while preserving the other experimental settings."""
    if name not in STUDIES:
        raise ValueError(f"Unknown study: {name}")
    field, defaults = STUDIES[name]
    if field is None:
        return [base]
    if name == "batch_size":
        base = replace(base, strategy="sgd")
    levels = defaults if values is None else values
    if not levels:
        raise ValueError("Select at least one experimental value")
    return [replace(base, **{field: value}) for value in levels]


def plan(name: str, base: Config, seeds: list[int], values: list | None = None) -> list[Config]:
    return [trial for seed in seeds for trial in variants(name, replace(base, seed=seed), values)]


def source_signature() -> str:
    sources = sorted((Path(__file__).resolve().parents[1] / "src").glob("*.py"))
    return hashlib.sha256(b"".join(path.read_bytes() for path in sources)).hexdigest()


def run_signature(config: Config) -> str:
    specification = json.dumps(config.to_dict(), sort_keys=True) + source_signature()
    return hashlib.sha256(specification.encode()).hexdigest()[:16]


def result_row(report: dict, folder: Path, root: Path, experiment: str) -> dict:
    """Flatten measured results for downloads and comparisons."""
    return {
        "experiment": experiment,
        "run": folder.relative_to(root).as_posix(),
        **{key: value for key, value in report["config"].items() if key != "weights"},
        "loss_weights": json.dumps(report["config"]["weights"], sort_keys=True),
        **report["metrics"],
        "least_squares_alpha": report["least_squares"]["alpha"],
        "least_squares_alpha_relative_error": report["least_squares"]["alpha_relative_error"],
        "least_squares_relative_l2": report["least_squares"]["relative_l2"],
        "fd_relative_l2": report["finite_difference"]["relative_l2"],
    }


def execute(
    names: list[str],
    mode: str = "quick",
    seeds: list[int] | None = None,
    root: str | Path = "results/research",
    force: bool = False,
    strategy: str | None = None,
):
    """Run CLI studies, sharing identical trials across related questions."""
    root = Path(root)
    base = Config.load("configs/quickstart.json" if mode == "quick" else "configs/default.json")
    if strategy is not None:
        base = replace(base, strategy=strategy)
    seeds = seeds or [42]
    completed = []

    for name in names:
        rows = []
        for config in plan(name, base, seeds):
            folder = root / "runs" / run_signature(config)
            report_path = folder / "report.json"
            if report_path.exists() and not force:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                print(f"Reusing {folder}", flush=True)
            else:
                report = run_and_save(config, folder)

            rows.append(result_row(report, folder, root, name))
            root.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(root / f"{name}.csv", index=False)

        completed.extend(rows)
        frame = pd.DataFrame(rows)
        factors = [
            "problem",
            "strategy",
            "noise",
            "observations",
            "true_alpha",
            "initial_alpha",
            "learning_rate",
            "batch_size",
            "iterations",
        ]
        metrics = ["relative_l2", "rmse", "training_seconds", "points_processed", "convergence_step"]
        if "alpha_relative_error" in frame:
            metrics.append("alpha_relative_error")
        summary = frame.groupby(factors, dropna=False)[metrics].agg(["mean", "std", "count"])
        summary.columns = ["_".join(column) for column in summary.columns]
        summary.to_csv(root / f"{name}_summary.csv")

    write_json(root / "suite_manifest.json", {"mode": mode, "seeds": seeds, "experiments": names})
    return pd.DataFrame(completed)


def add_arguments(parser) -> None:
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--root", default="results/research")
    parser.add_argument("--strategy", choices=["gd", "sgd"])
    parser.add_argument("--force", action="store_true")


def entry(name: str) -> None:
    parser = argparse.ArgumentParser(description=f"Run the {name} study")
    add_arguments(parser)
    execute([name], **vars(parser.parse_args()))
