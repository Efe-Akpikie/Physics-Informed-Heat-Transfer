"""Experiment selection, configuration deduplication and seed summaries."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import pandas as pd
from src.config import Config
from src.evaluate import run_and_save
from src.utils import write_json


def variants(name: str, base: Config):
    if name == "optimizer_comparison":
        return [replace(base, strategy=v) for v in ("adam", "lbfgs", "hybrid")]
    if name == "noise_sensitivity":
        return [replace(base, noise=v) for v in (0., .01, .05, .1)]
    if name == "data_efficiency":
        return [replace(base, observations=v) for v in (10, 25, 50, 100)]
    if name == "diffusivity_recovery":
        return [replace(base, true_alpha=v) for v in (.05, .1, .2)]
    if name == "supervised_comparison":
        return [base, replace(base, problem="supervised")]
    raise ValueError(name)


def execute(names: list[str], mode: str = "quick", seeds: list[int] | None = None,
            root: str | Path = "results", threads: int | None = None, force: bool = False):
    root = Path(root)
    config_path = "configs/quickstart.json" if mode == "quick" else "configs/default.json"
    base = Config.load(config_path)
    if threads is not None:
        base = replace(base, threads=threads)
    all_rows = []
    # Invalidate cached trials if any mathematical/training implementation changes.
    sources = sorted((Path(__file__).resolve().parents[1] / 'src').glob('*.py'))
    version = hashlib.sha256(b''.join(p.read_bytes() for p in sources)).hexdigest()
    for name in names:
        rows = []
        for seed in seeds or [42]:
            for config in variants(name, replace(base, seed=seed)):
                signature = hashlib.sha256(json.dumps(config.to_dict(), sort_keys=True).encode()).hexdigest()[:12]
                folder = root / "runs" / signature
                report_path = folder / "report.json"
                # Configuration + implementation version must match to reuse results.
                if report_path.exists() and (folder / "version.txt").exists() and (folder / "version.txt").read_text() == version and not force:
                    report = json.loads(report_path.read_text())
                    print(f"Reusing {folder}", flush=True)
                else:
                    report = run_and_save(config, folder)
                    (folder / "version.txt").write_text(version)
                row = {"experiment": name, "run": str(folder.relative_to(root)).replace("\\", "/"),
                       **{k: v for k, v in config.to_dict().items() if k != "weights"},
                       **report["metrics"], "least_squares_alpha": report["least_squares"]["alpha"],
                       "least_squares_alpha_relative_error": report["least_squares"]["alpha_relative_error"],
                       "least_squares_relative_l2": report["least_squares"]["relative_l2"],
                       "fd_relative_l2": report["finite_difference"]["relative_l2"]}
                rows.append(row)
                all_rows.append(row)
        frame = pd.DataFrame(rows)
        root.mkdir(parents=True, exist_ok=True)
        frame.to_csv(root / f"{name}.csv", index=False)
        group = ["problem", "strategy", "noise", "observations", "true_alpha", "threads", "width", "depth", "collocation"]
        metrics = ["relative_l2", "rmse", "training_seconds", "objective_evaluations"]
        if "alpha_relative_error" in frame:
            metrics.append("alpha_relative_error")
        summary = frame.groupby(group)[metrics].agg(["mean", "std", "count"])
        summary.columns = ["_".join(c) for c in summary.columns]
        summary.to_csv(root / f"{name}_summary.csv")
    write_json(root / "suite_manifest.json", {"mode": mode, "seeds": seeds or [42], "experiments": names,
                "note": "Only completed trials appear in CSVs; standard deviations require >=2 seeds."})
    return pd.DataFrame(all_rows)


def entry(name: str):
    parser = argparse.ArgumentParser(description=f"Run {name} on CPU")
    add_arguments(parser)
    args = parser.parse_args()
    execute([name], **vars(args))


def add_arguments(parser):
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--root", default="results")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--force", action="store_true")
