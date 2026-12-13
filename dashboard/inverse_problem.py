"""Sparse sensor reconstruction and parameter recovery views."""
import plotly.graph_objects as go
import streamlit as st
from src.evaluate import predict
from .plotting import COLORS, label, load, heatmap, show_plot


def render(runs):
    st.subheader("Inverse parameter estimation")
    eligible = [r for r in runs if r['config']['problem'] == 'inverse']
    if not eligible:
        st.info("No completed inverse checkpoints found.")
        return
    a, b = st.columns(2)
    with a:
        noises = sorted({r['config']['noise'] for r in eligible})
        noise = st.selectbox("Available noise σ", noises,
                             index=noises.index(eligible[0]['config']['noise']), key="inv_noise")
    eligible = [r for r in eligible if r['config']['noise'] == noise]
    with b:
        counts = sorted({r['config']['observations'] for r in eligible})
        count = st.selectbox("Available observation count", counts,
                             index=counts.index(eligible[0]['config']['observations']), key="inv_count")
    choices = [r for r in eligible if r['config']['observations'] == count]
    index = st.selectbox("Experiment", range(len(choices)), format_func=lambda i: label(choices[i]), key="inv_run")
    run = choices[index]
    c, m, ls = run['config'], run['metrics'], run['least_squares']
    st.caption(label(run))
    cols = st.columns(3)
    cols[0].metric("True α (evaluation only)", f"{c['true_alpha']:.5f}")
    cols[1].metric("PINN α", f"{m['alpha']:.5f}")
    cols[2].metric("Least-squares α", f"{ls['alpha']:.5f}")
    st.dataframe({'Method': ['PINN', 'Least squares'],
                  'Absolute α error': [m['alpha_absolute_error'], ls['alpha_absolute_error']],
                  'Relative α error': [m['alpha_relative_error'], ls['alpha_relative_error']]}, hide_index=True, width="stretch")
    data = load(run['folder'] / 'data.npz', 'npz')
    history = load(run['folder'] / 'history.csv', 'csv')
    grid = load(run['folder'] / 'evaluation.npz', 'npz')
    model = load(run['folder'] / 'model.pt', 'model')
    left, right = st.columns(2)
    with left:
        sensors = go.Figure(go.Scatter(x=data['observations'][:, 0], y=data['observations'][:, 1], mode='markers',
                    marker=dict(color=data['temperatures'].ravel(), colorscale='Viridis', showscale=True),
                    customdata=data['temperatures'], hovertemplate='x=%{x:.3f}<br>t=%{y:.3f}<br>observed u=%{customdata[0]:.3f}'))
        sensors.update_layout(title='Sparse noisy measurements', xaxis_title='Position x', yaxis_title='Time t')
        show_plot(sensors, 'inv_sensors')
        show_plot(heatmap(grid['x'], grid['t'], grid['prediction'], 'Reconstructed temperature'), 'inv_field')
    with right:
        fig = go.Figure(go.Scatter(x=history.objective_evaluations, y=history.alpha, name='PINN α', line_color=COLORS['PINN']))
        fig.add_hline(y=c['true_alpha'], line_dash='dash', annotation_text='True α')
        fig.update_layout(title='Diffusivity convergence (closure trial points)', xaxis_title='Objective evaluation', yaxis_title='α')
        show_plot(fig, 'inv_alpha')
        predicted = predict(model, data['observations']).ravel()
        observed = data['temperatures'].ravel()
        fig = go.Figure(go.Scatter(x=observed, y=predicted, mode='markers', name='Sensors', marker_color=COLORS['PINN']))
        limits = [float(min(observed.min(), predicted.min())), float(max(observed.max(), predicted.max()))]
        fig.add_trace(go.Scatter(x=limits, y=limits, mode='lines', name='Agreement', line_color=COLORS['Analytical']))
        fig.update_layout(title='Observed versus reconstructed', xaxis_title='Observed temperature', yaxis_title='Reconstructed temperature')
        show_plot(fig, 'inv_agreement')
    st.caption("Least squares has access to the analytical expression. PINN training uses the PDE, IC, BC and observations; true α is reserved for evaluation.")
