"""Load completed research runs; historical studies are never relabeled."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.utils import load_checkpoint


ROOT = Path(
    os.environ.get("HEAT_RESULTS_DIR", Path(__file__).resolve().parents[1] / "results" / "research")
).resolve()


@st.cache_data
def read_json(path: str, modified: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data
def read_arrays(path: str, modified: int) -> dict:
    with np.load(path) as arrays:
        return dict(arrays)


@st.cache_data
def read_csv(path: str, modified: int) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def read_model(path: str, modified: int):
    return load_checkpoint(path)


def load(path: Path, kind: str):
    readers = {"json": read_json, "npz": read_arrays, "csv": read_csv, "model": read_model}
    return readers[kind](str(path), path.stat().st_mtime_ns)


def available_runs(root: Path = ROOT) -> list[dict]:
    runs = []
    for path in sorted(root.rglob("report.json")):
        try:
            report = load(path, "json")
            if report.get("schema_version") != 2:
                continue
            if report["config"]["strategy"] not in {"gd", "sgd"}:
                continue
            required = ("model.pt", "history.csv", "evaluation.npz", "data.npz", "replay.npz")
            if not all((path.parent / name).exists() for name in required):
                continue
            runs.append({"folder": path.parent, **report})
        except (OSError, ValueError, KeyError):
            # An interrupted or partially copied experiment is not a result.
            continue

    return sorted(runs, key=lambda run: (run["folder"].name != "reconstruction-gd", str(run["folder"])))


def label(run: dict) -> str:
    config = run["config"]
    return (
        f"{config['strategy'].upper()} · {config['problem']} · noise {config['noise']:g} · "
        f"{config['observations']} measurements · α₀ {config['initial_alpha']:g} · "
        f"η {config['learning_rate']:g} · seed {config['seed']} · {run['folder'].name[:16]}"
    )
