"""Optimizer convergence, objective accounting and CPU performance."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from .plotting import ROOT, label, load, show_plot


def render(runs):
    st.subheader("Numerical optimization")
    suite = ROOT / 'optimizer_comparison.csv'
    choices = runs
    if suite.exists():
        frame = load(suite, 'csv')
        folders = {str(ROOT / p) for p in frame.run}
        choices = [r for r in runs if str(r['folder']) in folders]
        st.dataframe(frame[['strategy', 'seed', 'training_seconds', 'optimizer_steps', 'objective_evaluations',
                                'relative_l2', 'alpha_relative_error']], hide_index=True, width='stretch')
        summary = frame.groupby('strategy')[['training_seconds', 'objective_evaluations']].agg(['mean', 'std'])
        summary.columns = ['_'.join(c) for c in summary.columns]
        summary = summary.reset_index()
        show_plot(px.bar(summary, x='strategy', y='training_seconds_mean', error_y='training_seconds_std',
                         color='strategy', title='Training runtime: mean ± seed SD'), 'opt_runtime')
        show_plot(px.bar(summary, x='strategy', y='objective_evaluations_mean', error_y='objective_evaluations_std',
                         color='strategy', title='Backward objective evaluations: mean ± seed SD'), 'opt_evals')
    else:
        st.info('Run `python -m experiments.optimizer_comparison` for matched optimizer comparisons.')
    if choices:
        axis = st.radio('Convergence horizontal axis', ['objective_evaluations', 'optimizer_step', 'elapsed_seconds'], horizontal=True)
        fig = go.Figure()
        alpha_fig = go.Figure()
        for run in choices:
            if run['config']['problem'] != 'inverse':
                continue
            h = load(run['folder'] / 'history.csv', 'csv')
            name = f"{run['config']['strategy']} / seed {run['config']['seed']} / {run['folder'].name}"
            fig.add_trace(go.Scatter(x=h[axis], y=h.total, name=name))
            alpha_fig.add_trace(go.Scatter(x=h[axis], y=h.alpha, name=name))
        fig.update_layout(title='Total loss at objective evaluations', yaxis_type='log', xaxis_title=axis, yaxis_title='Weighted loss')
        alpha_fig.update_layout(title='Physical parameter convergence', xaxis_title=axis, yaxis_title='α')
        show_plot(fig, 'opt_loss')
        show_plot(alpha_fig, 'opt_alpha')
        index = st.selectbox('Inspect component losses', range(len(choices)), format_func=lambda i: label(choices[i]), key='opt_components')
        h = load(choices[index]['folder'] / 'history.csv', 'csv')
        fig = go.Figure()
        for key in ['pde', 'bc', 'ic', 'data']:
            fig.add_trace(go.Scatter(x=h[axis], y=h[key], name=key))
        fig.update_layout(title='Unweighted loss components', xaxis_title=axis, yaxis_type='log')
        show_plot(fig, 'opt_parts')
    st.caption('Adam performs one objective/backward evaluation per update. L-BFGS can evaluate multiple trial points per update; trial losses need not decrease monotonically. One outer L-BFGS step requests one quasi-Newton iteration.')
    benchmark_path = ROOT / 'cpu_benchmark' / 'summary.csv'
    if benchmark_path.exists():
        frame = load(benchmark_path, 'csv')
        st.subheader('CPU scaling measurements')
        st.dataframe(frame, hide_index=True, width='stretch')
        thread = frame[(frame.collocation == 1000) & (frame.width == 32)]
        show_plot(px.bar(thread, x='threads', y='seconds_per_iteration', error_y='iteration_std', title='CPU threads: mean ± repeat standard deviation'), 'opt_threads')
        col = frame[(frame.threads == 1) & (frame.width == 32)]
        show_plot(px.line(col, x='collocation', y='seconds_per_iteration', markers=True, error_y='iteration_std', title='Collocation scaling (one thread)'), 'opt_col')
        widths = frame[(frame.threads == 1) & (frame.collocation == 1000)]
        show_plot(px.line(widths, x='width', y='seconds_per_iteration', markers=True, error_y='iteration_std', title='Network width versus iteration runtime'), 'opt_width')
        st.caption('Fixed-length runs measure computational cost, not converged accuracy. Warm-up is excluded. Factors vary independently; no full Cartesian sweep.')
        metadata_path = benchmark_path.parent / 'metadata.json'
        if metadata_path.exists():
            with st.expander('Benchmark hardware and methodology'):
                st.json(load(metadata_path, 'json'))
    else:
        st.info('CPU benchmark results are not available yet.')
