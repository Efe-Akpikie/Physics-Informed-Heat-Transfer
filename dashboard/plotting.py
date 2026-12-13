"""Shared artifact loaders and a consistent scientific plotting palette."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.utils import load_checkpoint

COLORS = {"Analytical": "#64748b", "PINN": "#2563eb", "Finite difference": "#e69f00",
          "Least squares": "#009e73", "Supervised": "#cc79a7"}
ROOT = Path(__file__).resolve().parents[1] / "results"


@st.cache_data
def read_report(path: str, stamp: int):
    return json.loads(Path(path).read_text())


@st.cache_data
def read_arrays(path: str, stamp: int):
    with np.load(path) as values:
        return dict(values)


@st.cache_data
def read_csv(path: str, stamp: int):
    return pd.read_csv(path)


@st.cache_resource
def read_model(path: str, stamp: int):
    return load_checkpoint(path)


def load(path: Path, kind: str):
    functions = {"csv": read_csv, "npz": read_arrays, "model": read_model, "json": read_report}
    return functions[kind](str(path), path.stat().st_mtime_ns)


def available_runs():
    runs = []
    if not ROOT.exists():
        return runs
    for path in sorted(ROOT.rglob("report.json")):
        folder = path.parent
        if not all((folder / name).exists() for name in ("model.pt", "history.csv", "evaluation.npz", "data.npz")):
            continue
        try:
            report = load(path, "json")
            runs.append({"folder": folder, **report})
        except (ValueError, OSError, KeyError):
            continue
    # Prefer the fully trained demonstration to short experiment trials.
    return sorted(runs, key=lambda r: r["folder"].name != "default")


def label(run):
    c = run["config"]
    return (f"{c['problem']} · α={c['true_alpha']:g} · σ={c['noise']:g} · "
            f"N={c['observations']} · {c['strategy']} · seed {c['seed']} · {run['folder'].name}")


def heatmap(x, t, field, title: str, error: bool = False):
    fig = go.Figure(go.Heatmap(x=x, y=t, z=field.reshape(len(t), len(x)),
                    colorscale="Magma" if error else "Viridis", colorbar_title="|error|" if error else "u"))
    fig.update_layout(title=title, xaxis_title="Position x", yaxis_title="Time t",
                      margin=dict(l=20, r=20, t=45, b=20), height=360)
    return fig


def show_plot(fig, key: str):
    st.plotly_chart(fig, width="stretch", key=key)
