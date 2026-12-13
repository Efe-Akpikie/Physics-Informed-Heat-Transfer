"""Reproducibility, CPU metadata and safe checkpoint I/O."""
import json
import os
import platform
import subprocess
from pathlib import Path
import numpy as np
import torch
from .config import Config
from .model import HeatPINN


def configure_cpu(config: Config) -> None:
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)


def hardware() -> dict:
    cpu = platform.processor()
    if platform.system() == "Windows":
        try:
            cpu = subprocess.check_output(["powershell", "-NoProfile", "-Command",
                "(Get-CimInstance Win32_Processor).Name"], text=True).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return {"cpu": cpu, "logical_cores": os.cpu_count(), "platform": platform.platform(),
            "python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__, "device": "cpu", "threads": torch.get_num_threads()}


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_checkpoint(path: Path, model: HeatPINN, config: Config) -> None:
    # Store only inference state and architecture: optimizer state is not needed.
    torch.save({"state_dict": model.state_dict(), "width": config.width, "depth": config.depth,
                "inverse": config.problem == "inverse", "precision": config.precision}, path)


def load_checkpoint(path: str | Path) -> HeatPINN:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = HeatPINN(width=checkpoint["width"], depth=checkpoint["depth"],
                     inverse=checkpoint["inverse"], precision=checkpoint["precision"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()
