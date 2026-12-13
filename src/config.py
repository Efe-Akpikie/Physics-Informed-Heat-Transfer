"""Readable, validated settings for a heat-transfer experiment."""

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path


@dataclass
class Config:
    # The reference value manufactures measurements and evaluates recovery.
    # The inverse network receives initial_alpha, never true_alpha.
    true_alpha: float = 0.1
    initial_alpha: float = 0.5
    observations: int = 50
    collocation: int = 250
    boundary: int = 50
    initial: int = 50
    noise: float = 0.01
    seed: int = 42
    width: int = 32
    depth: int = 3
    problem: str = "inverse"
    precision: str = "float32"

    # GD uses all points; SGD draws up to batch_size from each category.
    strategy: str = "gd"
    learning_rate: float = 0.01
    iterations: int = 6000
    batch_size: int = 32
    eval_every: int = 100
    convergence_loss: float = 0.001
    convergence_patience: int = 3
    early_stopping: bool = False
    weights: dict[str, float] = field(default_factory=lambda: {"pde": 1.0, "bc": 1.0, "ic": 1.0, "data": 1.0})

    def __post_init__(self) -> None:
        for name in (
            "observations",
            "collocation",
            "boundary",
            "initial",
            "width",
            "depth",
            "iterations",
            "batch_size",
            "eval_every",
            "convergence_patience",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")

        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in ("true_alpha", "initial_alpha", "learning_rate", "convergence_loss"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.noise) or self.noise < 0:
            raise ValueError("noise must be finite and nonnegative")
        if self.strategy not in {"gd", "sgd"}:
            raise ValueError("strategy must be gd or sgd")
        if self.problem not in {"inverse", "forward", "supervised"}:
            raise ValueError("unknown problem")
        if self.precision not in {"float32", "float64"}:
            raise ValueError("precision must be float32 or float64")
        if type(self.early_stopping) is not bool:
            raise ValueError("early_stopping must be true or false")
        if set(self.weights) != {"pde", "bc", "ic", "data"}:
            raise ValueError("provide all four loss weights")
        if any(not math.isfinite(value) or value < 0 for value in self.weights.values()):
            raise ValueError("loss weights must be finite and nonnegative")
        if sum(self.weights.values()) == 0:
            raise ValueError("at least one loss weight must be positive")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
