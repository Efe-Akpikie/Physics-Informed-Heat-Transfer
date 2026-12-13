"""Reproducible initialization and portable experiment artifacts."""

import json
from pathlib import Path

import torch

from .config import Config
from .model import HeatPINN


def configure_runtime(seed: int) -> None:
    """Make initialization repeatable and small-network execution lightweight."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_checkpoint(path: Path, model: HeatPINN, config: Config) -> None:
    # Inference needs only the learned parameters and network architecture.
    torch.save(
        {
            "state_dict": model.state_dict(),
            "width": config.width,
            "depth": config.depth,
            "inverse": config.problem == "inverse",
            "precision": config.precision,
        },
        path,
    )


def load_checkpoint(path: str | Path) -> HeatPINN:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = HeatPINN(
        width=checkpoint["width"],
        depth=checkpoint["depth"],
        inverse=checkpoint["inverse"],
        precision=checkpoint["precision"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()
