"""Build a current-format report from measured GD/SGD records only."""

import argparse
import json
from pathlib import Path

import pandas as pd


def summarize(root: Path) -> None:
    lines = [
        "# Learning how heat moves: measured experiments",
        "",
        "These results come from completed GD and SGD trials. Historical runs outside this "
        "directory are not included or relabeled.",
        "",
        "| Trial | Method | Updates | Full final loss | Relative field error | Estimated α | Relative α error | Training (s) | Convergence update |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    trials = []
    for path in sorted(root.rglob("report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("schema_version") != 2 or report["config"]["strategy"] not in {"gd", "sgd"}:
            continue
        config, metrics = report["config"], report["metrics"]
        history = pd.read_csv(path.parent / "history.csv")
        alpha = f"{metrics['alpha']:.6f}" if config["problem"] == "inverse" else "—"
        alpha_error = f"{metrics['alpha_relative_error']:.2%}" if config["problem"] == "inverse" else "—"
        convergence = (
            metrics["convergence_step"] if metrics["convergence_step"] is not None else "not reached"
        )
        lines.append(
            f"| [{path.parent.name}]({path.parent.relative_to(root).as_posix()}/report.json) | "
            f"{config['strategy'].upper()} | {metrics['optimizer_steps']:,} | "
            f"{history.total.iloc[-1]:.5g} | {metrics['relative_l2']:.2%} | {alpha} | "
            f"{alpha_error} | {metrics['training_seconds']:.2f} | {convergence} |"
        )
        trials.append((path, report))

    lines += [
        "",
        "## What these runs establish",
        "",
        "The study asks whether physical constraints and sparse noisy measurements can "
        "jointly recover a temperature field and thermal diffusivity. GD/SGD comparisons "
        "support that investigation; they are not the central scientific question.",
        "",
        "A missing convergence update means the specified full-loss criterion was not "
        "reached within the budget. We still report the measured outcome. A small training "
        "loss is not itself a guarantee of an accurate diffusivity estimate.",
        "",
    ]
    for path, report in trials:
        config = report["config"]
        lines += [
            f"### {path.parent.name}",
            "",
            f"Noise σ={config['noise']:g}; {config['observations']} measurements; "
            f"{config['collocation']} equation points; true α={config['true_alpha']:g}; "
            f"starting α={config['initial_alpha']:g}; learning rate={config['learning_rate']:g}; "
            f"seed={config['seed']}; SGD batch/category={config['batch_size']}; "
            f"criterion={config['convergence_loss']:g} for {config['convergence_patience']} "
            f"consecutive checks, every {config['eval_every']} updates.",
            "",
            f"Points processed: {report['metrics']['points_processed']:,} (training plus "
            f"diagnostics). Reference field labels and true α were not supplied to inverse training.",
            "",
        ]

    lines += [
        "## Reproduction",
        "",
        "```bash",
        "python -m src.train --config configs/reconstruction.json --strategy gd --output results/research/reconstruction-gd",
        "python -m src.train --config configs/reconstruction.json --strategy sgd --output results/research/reconstruction-sgd",
        "streamlit run app.py",
        "```",
        "",
        "The reconstruction configuration checks losses every 200 updates. Runtime varies with "
        "software versions and other activity. The paper also accepts explicit reader-run "
        "experiments and stores their full settings beside each result.",
        "",
    ]
    root.mkdir(parents=True, exist_ok=True)
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/research"))
    summarize(parser.parse_args().root)
