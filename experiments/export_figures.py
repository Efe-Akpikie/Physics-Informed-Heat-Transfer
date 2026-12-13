"""Export static scientific figures from completed artifacts using Matplotlib."""

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def export(root: Path):
    folder = root / "reconstruction-gd"
    if not (folder / "report.json").exists():
        raise FileNotFoundError("Train results/research/reconstruction-gd first")
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    with np.load(folder / "evaluation.npz") as grid:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
        for ax, key, title in zip(
            axes, ["exact", "prediction", "error"], ["Analytical", "Inverse PINN", "Absolute error"]
        ):
            values = abs(grid["prediction"] - grid["exact"]) if key == "error" else grid[key]
            image = ax.imshow(
                values.reshape(len(grid["t"]), len(grid["x"])),
                origin="lower",
                extent=(0, 1, 0, 1),
                aspect="auto",
                cmap="magma" if key == "error" else "viridis",
            )
            ax.set(xlabel="Position x", ylabel="Time t", title=title)
            fig.colorbar(image, ax=ax, label="|error|" if key == "error" else "Temperature u")
        fig.savefig(figures / "temperature_fields.png", dpi=160)
        plt.close(fig)
    history = pd.read_csv(folder / "history.csv")
    report = json.loads((folder / "report.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    for key in ["total", "pde", "bc", "ic", "data"]:
        axes[0].semilogy(history.iteration, history[key], label=key)
    axes[0].set(xlabel="Gradient updates", ylabel="Full training loss", title="Training convergence")
    axes[0].legend()
    axes[1].plot(history.iteration, history.alpha, label="PINN")
    axes[1].axhline(report["config"]["true_alpha"], color="black", linestyle="--", label="True α")
    axes[1].set(xlabel="Gradient updates", ylabel="Diffusivity α", title="Inverse recovery")
    axes[1].legend()
    fig.savefig(figures / "training_convergence.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/research"))
    export(parser.parse_args().root)
