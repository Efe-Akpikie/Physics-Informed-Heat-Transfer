"""Measured sensitivity studies with honest single-seed / repeated-seed reporting."""
import plotly.express as px
import streamlit as st
from .plotting import ROOT, load, show_plot

STUDIES = {'Noise sensitivity': ('noise_sensitivity', 'noise'),
           'Data efficiency': ('data_efficiency', 'observations'),
           'Diffusivity recovery': ('diffusivity_recovery', 'true_alpha'),
           'Physics versus observations alone': ('supervised_comparison', 'problem')}


def render(runs):
    st.subheader('Scientific experiments')
    st.write('Each point below comes from a completed saved training run. Error bars show sample standard deviation only when multiple seeds are available.')
    for title, (name, axis) in STUDIES.items():
        path = ROOT / f'{name}.csv'
        with st.expander(title, expanded=name == 'noise_sensitivity'):
            if not path.exists():
                st.info(f'No saved results. Run `python -m experiments.{name}`.')
                continue
            frame = load(path, 'csv')
            metrics = ['relative_l2', 'training_seconds']
            if 'alpha_relative_error' in frame:
                metrics.append('alpha_relative_error')
            metric = st.selectbox('Metric', metrics, key=f'exp_metric_{name}')
            summary = frame.groupby(axis)[metric].agg(['mean', 'std', 'count']).reset_index()
            if frame.seed.nunique() > 1:
                fig = px.line(summary, x=axis, y='mean', error_y='std', markers=True, title=f'{metric}: mean ± SD')
            else:
                fig = px.line(summary, x=axis, y='mean', markers=True, title=f'{metric}: single-seed measurements')
            show_plot(fig, f'exp_plot_{name}')
            if name == 'noise_sensitivity':
                melted = frame.melt(id_vars=[axis, 'seed'], value_vars=['alpha_relative_error', 'least_squares_alpha_relative_error'],
                                    var_name='Method', value_name='Relative α error')
                compare = melted.groupby([axis, 'Method'])['Relative α error'].agg(['mean', 'std', 'count']).reset_index()
                show_plot(px.line(compare, x=axis, y='mean', color='Method', markers=True,
                                  error_y='std' if frame.seed.nunique() > 1 else None,
                                  title='PINN versus analytical least squares'), f'exp_ls_{name}')
            st.dataframe(frame, hide_index=True, width='stretch')
            st.dataframe(summary, hide_index=True, width='stretch')
            st.download_button('Download CSV', path.read_bytes(), f'{name}.csv', 'text/csv', key=f'download_{name}')
    if runs:
        st.subheader('Conventional numerical methods')
        run = runs[0]
        st.dataframe({'Method': ['PINN', 'Finite difference (known α)', 'Analytical least squares'],
                      'Relative solution L2': [run['metrics']['relative_l2'], run['finite_difference']['relative_l2'],
                                                run['least_squares']['relative_l2']]}, hide_index=True, width='stretch')
        st.caption(f"Configuration: {run['folder'].name}, α={run['config']['true_alpha']}, "
                   f"noise={run['config']['noise']}, N={run['config']['observations']}, seed={run['config']['seed']}. "
                   'Finite differences use known α; least squares estimates α using the analytical expression.')
    with st.expander('Experimental methodology'):
        st.write('Optimizer trials reuse the same initial weights and point sets. Observation-count trials use nested sensor sets; other point sets remain fixed. Noise levels reuse standardized Gaussian draws. Quick mode uses 500 Adam updates and up to 100 L-BFGS iterations. Full mode uses 2,000 and 500. Runs with identical configurations are reused. A single seed cannot quantify uncertainty. Supervised runs have no diffusivity estimation procedure.')
