"""Validated, serializable experiment configuration."""
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path


@dataclass
class Config:
    true_alpha: float = 0.1
    initial_alpha: float = 0.5
    observations: int = 100
    collocation: int = 1000
    boundary: int = 100
    initial: int = 100
    noise: float = 0.01
    seed: int = 42
    width: int = 32
    depth: int = 3
    strategy: str = "hybrid"
    problem: str = "inverse"
    adam_lr: float = 0.001
    adam_iterations: int = 2000
    lbfgs_iterations: int = 500
    threads: int = 2
    precision: str = "float32"
    log_every: int = 100
    early_stopping_loss: float = 0.0
    weights: dict[str, float] = field(default_factory=lambda: {
        "pde": 1.0, "bc": 1.0, "ic": 1.0, "data": 1.0})

    def __post_init__(self):
        for key in ("observations", "collocation", "boundary", "initial", "width", "depth",
                    "threads", "log_every"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.threads > (os.cpu_count() or 1):
            raise ValueError("threads exceeds available logical CPUs")
        for key in ("adam_iterations", "lbfgs_iterations"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        for key in ("true_alpha", "initial_alpha", "adam_lr"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if not math.isfinite(self.noise) or self.noise < 0:
            raise ValueError("noise must be finite and nonnegative")
        if not math.isfinite(self.early_stopping_loss) or self.early_stopping_loss < 0:
            raise ValueError("early stopping loss must be finite and nonnegative")
        if self.strategy not in {"adam", "lbfgs", "hybrid"}:
            raise ValueError("unknown optimizer strategy")
        if self.problem not in {"inverse", "forward", "supervised"}:
            raise ValueError("unknown problem")
        if self.precision not in {"float32", "float64"}:
            raise ValueError("precision must be float32 or float64")
        if set(self.weights) != {"pde", "bc", "ic", "data"}:
            raise ValueError("provide all four loss weights")
        if any(not math.isfinite(v) or v < 0 for v in self.weights.values()):
            raise ValueError("loss weights must be finite and nonnegative")
        if sum(self.weights.values()) == 0:
            raise ValueError("at least one loss weight must be positive")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls(**json.loads(Path(path).read_text()))
