# Physics-Informed Deep Learning for Inverse Heat Transfer

A small, reproducible computational science project: solve the one-dimensional
heat equation and recover positive thermal diffusivity from sparse, noisy
temperature measurements. PyTorch automatic differentiation enforces the PDE;
NumPy/SciPy provide analytical, finite-difference and least-squares references.
Everything runs on a conventional CPU, including experiments, tests and the
read-only Streamlit dashboard. No external dataset or accelerator is required.

## Scientific model

On $x,t\in[0,1]$,

$$u_t=\alpha u_{xx},\qquad u(x,0)=\sin(\pi x),\qquad u(0,t)=u(1,t)=0,$$
$$u(x,t)=e^{-\alpha\pi^2t}\sin(\pi x).$$

The **forward problem** uses known diffusivity and learns the field from
physics, boundary and initial conditions. The **inverse problem** learns the
field and diffusivity jointly from those constraints and noisy observations.
The inverse trainer receives no true diffusivity or analytical evaluation
targets. True diffusivity is used only to manufacture data and evaluate errors.

The default MLP is **2 → 32 → 32 → 32 → 1**, with Tanh activations and Xavier
initialization: **2,241 neural parameters**. Inverse training adds one scalar
with positive softplus parameterization. Depth, width, float32/float64,
loss weights, data counts and CPU threads are configurable.

$$\mathcal L=\lambda_f\operatorname{MSE}(u_t-\alpha u_{xx})
+\lambda_b\operatorname{MSE}(u|_{\partial\Omega})
+\lambda_i\operatorname{MSE}(u(x,0)-\sin(\pi x))
+\lambda_d\operatorname{MSE}(u(x_d,t_d)-y_d).$$

Adam, persistent-state L-BFGS with strong-Wolfe line search, and Adam followed
by L-BFGS are supported. Logs distinguish outer optimizer steps from backward
objective evaluations, including L-BFGS line-search trials. Every run saves
component losses, gradient norms, diffusivity trajectory, timing, CPU metadata,
configuration, predictions, measurements and a reloadable checkpoint.

## Install

Python **3.11+** is required. Inspect your environment first; compatible
installed packages need no replacement. A clean virtual environment is
recommended for a new installation:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Install CPU PyTorch first so dependency resolution reuses that build. The
project itself always creates CPU tensors. Required libraries are PyTorch,
NumPy, SciPy, Pandas, Matplotlib, Plotly, Streamlit, Pytest and Ruff. Commands
below run from the repository root; an editable install is optional.

## Launch the dashboard

The repository includes small pretrained checkpoints and actual saved results.

```bash
streamlit run app.py
```

The four tabs provide:

1. **Heat Transfer Simulation:** continuous time and position controls,
   analytical/PINN/finite-difference overlays, temperature/error heatmaps and
   numerical metrics. Diffusivity selection is limited to saved configurations.
2. **Inverse Parameter Estimation:** noisy sensors, PINN and least-squares
   estimates, errors, convergence and reconstructed-versus-observed values.
3. **Numerical Optimization:** optimizer histories, component losses, runtimes,
   objective counts and CPU thread/collocation/network-width scaling.
4. **Scientific Experiments:** noise, observation count, diffusivity and
   supervised-control studies, seed summaries, error bars and CSV downloads.

Models are cached with `st.cache_resource`; numerical artifacts use
`st.cache_data`, keyed by modification time. Ordinary inference disables
gradients. The app never trains or reruns experiments when controls change.
If artifacts are missing, it explains the command needed to create them.

For deployment, install CPU dependencies and launch:

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
```

Use a host that allows CPU-only PyTorch installation. No secrets or databases
are needed; retain the `results/` directory for pretrained demonstrations.

## Train and reproduce

First benchmark the initial 100 iterations before planning longer jobs:

```bash
python -m experiments.cpu_benchmark --iterations 100 --repeats 3
python -m src.train --config configs/quickstart.json --threads 1 --output results/quickstart
python -m src.train --config configs/default.json --threads 1 --output results/default
python -m src.train --config configs/quickstart.json --problem forward --threads 1 --output results/forward
python -m src.train --config configs/quickstart.json --strategy lbfgs --threads 1 --output results/lbfgs
```

`configs/default.json` uses α=0.1, initial estimate 0.5, 100 observations,
1,000 collocation, 100 boundary and 100 initial points, σ=0.01, seed 42,
float32, 2,000 Adam updates and up to 500 L-BFGS iterations. CPU threads
default to two; `--threads 1` reproduces the saved runs on this machine.
The quick configuration uses 50/250/50/50 points and 500/100 optimizer limits.
All four loss weights default to one. Forward mode disables observation loss;
supervised mode uses observation loss alone. Edit a JSON config for other
settings, including optional `early_stopping_loss` (zero disables it).

The 1–10 minute full-training target depends on hardware and configuration;
the included demonstration ran in roughly one minute. Early stopping may
finish L-BFGS before its maximum budget when parameters stop changing.

Run individual studies or the deduplicated suite:

```bash
python -m experiments.optimizer_comparison --mode quick --threads 1 --seeds 42 43
python -m experiments.noise_sensitivity --mode quick --threads 1 --seeds 42 43
python -m experiments.data_efficiency --mode quick --threads 1 --seeds 42 43
python -m experiments.diffusivity_recovery --mode quick --threads 1 --seeds 42 43
python -m experiments.supervised_comparison --mode quick --threads 1 --seeds 42 43
python -m experiments.run_all --mode quick --threads 1 --seeds 42 43
python -m experiments.export_figures
python -m experiments.summarize_results
```

Use `--mode full` for full-budget studies, `--root results/full` to keep them
separate, and `--force` to bypass cached trials. Quick mode with one seed is
the manageable CLI default; the saved suite uses two seeds. Identical
configurations are reused across studies. Full sweeps are available but need
not be run to use the app. `run_all` includes sequential CPU benchmarks.

## Actual results

The longer inverse demonstration uses seed 42, σ=0.01, 100 observations,
1,000 collocation points, float32 and one CPU thread on an **Intel Core
i7-1255U (12 logical cores), Windows, Python 3.11.0, PyTorch 2.8.0+cpu**.

| Method | Relative field L2 error | Estimated α | Relative α error | Measured time |
| --- | ---: | ---: | ---: | ---: |
| Inverse PINN, hybrid | 0.3112% | 0.099229 | 0.7712% | 60.20 s training |
| Analytical nonlinear least squares | 0.2822% | 0.099341 | 0.6587% | 0.00660 s estimation |
| Explicit finite differences, known α | 0.00703% | known 0.1 | — | 0.0282 s solve |

PINN RMSE is **0.001448**, maximum absolute field error **0.004488**, and
unseen PDE residual MSE **3.17×10⁻⁶**. Its 10,201-point inference took
**13.49 ms** after warm-up. Training performed **2,400 outer optimizer
steps and 2,834 backward objective evaluations**. These timings are local
measurements, not guarantees. Finite differences know true α; analytical
least squares knows the closed-form field. Their advantages are explicit.

![Analytical, PINN and absolute error fields](results/figures/temperature_fields.png)

![Loss and diffusivity convergence](results/figures/training_convergence.png)

See [the measured experiment report](results/RESULTS.md) for completed
two-seed optimizer, noise, data-efficiency, diffusivity and supervised
comparisons, final CPU benchmark tables and exact execution scope. Raw
metrics and hardware metadata are in [the demonstration report](results/default/report.json).
No metric is synthesized to fill missing experiments.

## CPU performance and limitations

The initial 100-step benchmark measured approximately 19 ms/iteration at
one thread and 37 ms at two for the default MLP and 1,000 collocation points.
This informed the one-thread saved training runs. Final repeat measurements
are in [the CPU benchmark CSV](results/cpu_benchmark/summary.csv) and the
experiment report. The benchmark warms up ten iterations and repeats each
100-iteration case three times, varying threads, collocation count and width
one factor at a time. Timing uses `time.perf_counter()` and includes training
bookkeeping; short benchmarks do not establish converged model accuracy.

More CPU threads can cost more coordination time than they save on this
small network. More collocation points increase derivative work; larger
networks increase matrix and gradient costs. L-BFGS has variable closure
counts, so its runtime cannot be inferred directly from Adam steps.
Float64 is supported for numerical investigations but costs more memory/work.

This smooth manufactured example favors conventional solvers: finite
differences are fast and accurate, and a one-parameter analytical fit has a
major advantage over learning a full field. PINNs remain useful to investigate
for inverse problems with differential constraints and no closed-form field,
but this repository makes no general superiority or novelty claim. Only two
seeds are insufficient for broad statistical conclusions. Random sensors,
independent Gaussian noise, an exact PDE and known IC/BC are strong assumptions.
Every checkpoint is specific to its trained configuration; selecting a time
or position does not imply generalization to arbitrary diffusivity.

## Tests and repository layout

```bash
python -m pytest -q
python -m ruff check .
```

Tests cover analytical IC/BC/PDE consistency, deterministic data and Gaussian
noise, parameter count and positivity, known derivatives, loss finiteness,
physical gradients, FTCS stability/refinement, noise-free least squares,
short runs of all optimizers, forward/supervised modes, CPU thread validation,
checkpoint round trips, evaluation artifacts and all four dashboard tabs.
GitHub Actions installs CPU PyTorch, lints and runs the small tests without
full training. Local test outcomes are recorded in the measured report;
remote CI status must be assessed from GitHub after pushing.

```text
src/           Physics, data, baselines, model, losses, training, evaluation, config
experiments/   Five scientific studies, CPU scaling, deduplicated runner, figure export
dashboard/     Four Streamlit views and cached artifact/plot helpers
tests/         Mathematical, numerical, training and dashboard checks
configs/       Default and quick-start JSON configurations
results/       Saved measured runs, CSV summaries, figures and execution report
checkpoints/   Note explaining co-located run checkpoints
docs/          Mathematical derivations and experimental methodology
.github/       CPU-only test/lint workflow
app.py         Dashboard entry point
```

See [mathematical details](docs/mathematical_formulation.md) and
[experimental methodology](docs/experimental_methodology.md) for derivative
graphs, positivity, stability, metric definitions, optimizer accounting and
benchmark assumptions.

## Reference and license

Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed
neural networks: A deep learning framework for solving forward and inverse
problems involving nonlinear partial differential equations. *Journal of
Computational Physics*, 378, 686–707.
[doi:10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045).
See also the [authors' original repository](https://github.com/maziarraissi/PINNs).

[MIT License](LICENSE).
