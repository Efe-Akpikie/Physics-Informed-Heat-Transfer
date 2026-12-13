"""Read-only scientific dashboard. Launch with streamlit run app.py."""
import streamlit as st
import torch
from dashboard import simulation, inverse_problem, optimization, experiments
from dashboard.plotting import available_runs

st.set_page_config(page_title='Heat Transfer | Physics-Informed Learning', page_icon='🌡️', layout='wide')
torch.set_num_threads(2)
st.title('Physics-informed heat transfer')
st.caption('A CPU study of temperature reconstruction, inverse diffusivity estimation, and numerical optimization')
st.latex(r'\frac{\partial u}{\partial t}=\alpha\frac{\partial^2u}{\partial x^2},\qquad u(x,0)=\sin(\pi x),\quad u(0,t)=u(1,t)=0')
with st.sidebar:
    st.header('The experiment')
    st.write('The forward problem predicts temperature for known diffusivity. The inverse problem estimates diffusivity from sparse temperature measurements while enforcing the heat equation.')
    st.markdown('**Default architecture:** 2 → 32 → 32 → 32 → 1, Tanh; 2,241 neural parameters and one inverse physical parameter.')
    st.write('Saved checkpoints only. Changing a control performs inference and never starts training.')
    with st.expander('How PINNs learn'):
        st.latex(r'\mathcal{L}=\lambda_f\mathcal{L}_{PDE}+\lambda_b\mathcal{L}_{BC}+\lambda_i\mathcal{L}_{IC}+\lambda_d\mathcal{L}_{data}')
        st.write('Automatic differentiation supplies time and second spatial derivatives. Adam takes gradient steps; L-BFGS uses curvature estimates and a line search. Softplus keeps the inferred diffusivity positive.')
runs = available_runs()
if not runs:
    st.info('No complete model artifacts found. Run `python -m src.train --config configs/quickstart.json --output results/default` from the repository root.')
tabs = st.tabs(['Heat Transfer Simulation', 'Inverse Parameter Estimation', 'Numerical Optimization', 'Scientific Experiments'])
for tab, renderer in zip(tabs, [simulation.render, inverse_problem.render, optimization.render, experiments.render]):
    with tab:
        renderer(runs)
