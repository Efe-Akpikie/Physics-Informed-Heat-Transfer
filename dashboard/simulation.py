"""Temperature fields and continuous space/time inference from saved models."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from src.baselines import finite_difference
from scipy.interpolate import RegularGridInterpolator
from src.evaluate import predict
from src.physics import exact
from .plotting import COLORS, label, load, heatmap, show_plot


@st.cache_data
def fd_field(alpha):
    return finite_difference(alpha)


def render(runs):
    st.subheader("Heat transfer simulation")
    eligible = [r for r in runs if r['config']['problem'] in {'inverse', 'forward'}]
    if not eligible:
        st.info("Train a model with `python -m src.train` to enable the simulation.")
        return
    alphas = sorted({r['config']['true_alpha'] for r in eligible})
    alpha = st.selectbox("Available reference diffusivity", alphas,
                         index=alphas.index(eligible[0]['config']['true_alpha']), key="sim_alpha")
    choices = [r for r in eligible if r['config']['true_alpha'] == alpha]
    index = st.selectbox("Saved model", range(len(choices)), format_func=lambda i: label(choices[i]), key="sim_run")
    run = choices[index]
    st.caption("Each model represents one experiment. Diffusivity choices come only from saved checkpoints.")
    model = load(run['folder'] / 'model.pt', 'model')
    st.caption(f"Selected architecture: {run['config']['depth']} hidden layers × "
               f"{run['config']['width']} Tanh units; {model.network_parameters:,} neural parameters.")
    grid = load(run['folder'] / 'evaluation.npz', 'npz')
    time = st.slider("Time", 0., 1., .5, .001, key="sim_time")
    position = st.slider("Probe position", 0., 1., .5, .001, key="sim_position")
    x = grid['x']
    line = np.column_stack([x, np.full_like(x, time)])
    fx, ft, fu = fd_field(alpha)
    fd = RegularGridInterpolator((ft, fx), fu)(line[:, [1, 0]])
    predicted = predict(model, line).ravel()
    fig = go.Figure()
    for name, y in [('Analytical', exact(x, time, alpha)), ('PINN', predicted), ('Finite difference', fd)]:
        fig.add_trace(go.Scatter(x=x, y=y, name=name, line_color=COLORS[name]))
    fig.update_layout(xaxis_title="Position x", yaxis_title="Temperature u", title=f"Rod temperature at t={time:.3f}", height=370)
    show_plot(fig, "sim_line")
    cols = st.columns(5)
    values = [('Maximum u (PINN)', f'{predicted.max():.4f}'), ('Mean u (PINN)', f'{predicted.mean():.4f}'),
              ('Grid relative L2', f"{run['metrics']['relative_l2']:.2%}"), ('Grid RMSE', f"{run['metrics']['rmse']:.4g}"),
              ('Probe u (PINN)', f"{predict(model, np.array([[position, time]])).item():.4f}")]
    for col, (name, value) in zip(cols, values):
        col.metric(name, value)
    left, right = st.columns(2)
    with left:
        show_plot(heatmap(x, grid['t'], grid['exact'], 'Analytical field'), 'sim_exact')
        show_plot(heatmap(x, grid['t'], grid['finite_difference'], 'Finite-difference field'), 'sim_fd')
    with right:
        show_plot(heatmap(x, grid['t'], grid['prediction'], 'PINN field'), 'sim_pinn')
        show_plot(heatmap(x, grid['t'], np.abs(grid['prediction']-grid['exact']), 'Absolute PINN error', True), 'sim_error')
    st.caption(f"Finite-difference relative L2: {run['finite_difference']['relative_l2']:.3g}; "
               f"PINN grid inference: {run['metrics']['inference_seconds']*1000:.2f} ms (saved measurement).")
