# Learning how heat moves

**Can a physics-informed neural network use a few noisy temperature measurements
to predict temperatures throughout a rod and estimate how quickly heat spreads
through it?**

This project investigates that question through an interactive research note.
We generate sparse measurements, combine them with the heat equation, and learn
both a temperature field and thermal diffusivity. The Streamlit app reads as
one connected paper: question, mathematical model, measurements, method,
experiment, results and interpretation.

## Read and run the experiment

Python 3.11 or newer is required. Install the dependencies in your environment:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The page includes equations with plain-language explanations, small annotated
code excerpts, and animations of physical heat flow and actual saved training
predictions. The excerpts are static illustrations. The **Run experiment**
button is the explicit action that starts training; changing a figure, selecting
a completed result or playing an animation does not retrain a model.

Visual guides accompany the derivation and method: a cooling rod, a segment's
energy balance, the decaying analytical mode, sampling and measurement noise,
the separate network and diffusivity branches, the four loss requirements,
backpropagation and updates, GD/SGD point selection, the convergence counter,
and the separation of training from evaluation. Animations have play, pause
and frame-selection controls. Captions distinguish teaching illustrations,
analytical previews and the selected experiment's saved observations/results.

The opening builds the model from the research question: motivate assumptions,
identify temperature as a field, balance energy, introduce Fourier's law, and
derive the heat equation. It then explains the chosen conditions, the unknown
diffusivity and dimensionless scaling. It introduces inverse problems and builds the network
from individual neurons to its full layer structure. It includes the softplus
formula, matrix shapes, initialization, GD/SGD update rules and a numbered
training walkthrough so readers can reproduce the method.

Before generating data, the paper solves the specified heat equation by
separation of variables: the endpoint conditions select sine modes, their
amplitudes decay exponentially, and the initial sine profile selects the
first mode. Synthetic observations then follow by sampling that derived
field and adding Gaussian noise.

The loss is built in the same order: turn the equation, endpoint temperatures,
initial profile and sensor readings into residuals; square and average each
category; then combine the terms with explicit weights. The explanation
distinguishes input derivatives used to check the equation from parameter
gradients used by GD and SGD to train the network.

The training section follows those gradients through automatic differentiation
and backpropagation, derives the diffusivity gradient through softplus, and
shows the updates for every layer's weights and biases alongside the raw
physical scalar. Annotated excerpts explain why gradients are cleared and
why the new positive diffusivity is read after the parameter update.

The next step separates convergence from accuracy: full-loss checks and a
consecutive-check threshold determine the recorded stopping outcome, then an
independent clean field and the known synthetic coefficient quantify the
temperature and diffusivity errors. The results explain both the final
checkpoint's stopping status and its measured performance.

Completed trials are saved to disk and remain available after restarting the
app. Readers can compare selected trials and download their measured results.
If no models have been trained, the narrative and data illustration remain
available, and Section 04 creates the first experiment.

## What we model

On the dimensionless rod $x\in[0,1]$, over time $t\in[0,1]$,

$$u_t=\alpha u_{xx},\qquad u(x,0)=\sin(\pi x),\qquad u(0,t)=u(1,t)=0.$$

Thermal diffusivity $\alpha$ determines how quickly heat spreads. We use the
known solution $u(x,t)=e^{-\alpha\pi^2t}\sin(\pi x)$ to manufacture observations
and evaluate reconstructions. Inverse training receives neither the true
diffusivity nor analytical evaluation labels.

The network has two inputs, three 32-unit Tanh hidden layers, one temperature
output and 2,241 neural parameters. The inverse problem adds one trainable
scalar with a positive softplus parameterization. We minimize a weighted sum
of mean squared equation residuals, boundary errors, initial-condition errors
and sensor disagreements. All four default weights are one.

## The investigations

The central experiment reconstructs temperature and estimates diffusivity.
Supporting studies investigate:

- Measurement noise and the number of available measurements.
- The starting diffusivity estimate and the true material diffusivity.
- Learning rate and stochastic mini-batch size.
- GD versus SGD: convergence, accuracy, updates, points processed and time.
- Physics-informed training versus learning from measurements alone.

**GD** evaluates every active training point for each update. **SGD** samples
up to the configured mini-batch size separately from each point category;
categories smaller than that size are used in full. Both use ordinary gradient
updates, without momentum or adaptive learning rates. Random draws and
initialization are reproducible from the seed.

We check both methods on the full, fixed training objective at common intervals.
The convergence criterion requires the loss to stay below a chosen threshold
for a specified number of consecutive checks. The app uses three checks,
100 updates apart. A trial that never meets the criterion is labeled accordingly;
its convergence count remains missing rather than being reported as zero.
Checks use training constraints, not the reference diffusivity or evaluation field.

One GD update and one SGD update do different amounts of work. Comparisons
therefore show updates, elapsed time and points processed, including diagnostic
evaluations. These remain descriptive comparisons; point counts do not measure
identical arithmetic work. Repeated seeds provide means and sample standard
deviations only for otherwise matching configurations.

## Reproduce from the command line

```bash
python -m src.train --config configs/quickstart.json --strategy gd --output results/research/quick-gd
python -m src.train --config configs/quickstart.json --strategy sgd --output results/research/quick-sgd
python -m experiments.optimizer_comparison --mode full --seeds 42 43
python -m experiments.noise_sensitivity --strategy gd --mode quick
python -m experiments.data_efficiency --strategy sgd --mode quick
python -m experiments.diffusivity_recovery --mode quick
python -m experiments.supervised_comparison --mode quick
python -m experiments.run_all --mode quick --seeds 42 43
```

The quick configuration limits training to 1,000 updates; it is a short
demonstration and may not converge. Edit the JSON configuration or use
`--iterations` and `--learning-rate` with `src.train` for a longer run.
Use `--problem forward` to solve for a known diffusivity, or
`--problem supervised` to train only against measurements. The supervised
control does not estimate diffusivity.

Matching configurations are reused by CLI studies. `--force` retrains them.
Interactive submissions receive separate directories so earlier results remain
available. Ordinary model inference disables gradient recording. Automatic
differentiation remains enabled where derivatives of temperature are required.

## Results and interpretation

Current GD/SGD artifacts live under `results/research/`. Each completed run
contains its exact configuration, model weights, observations, independent
evaluation grid, component-loss history, convergence accounting and recorded
training fields for animation. Only completed current-format runs appear in
the paper. Earlier experimental artifacts in `results/archive/initial_study/` are historical
and are never presented as GD or SGD results.

See [the current measured report](results/research/RESULTS.md) for actual
outcomes and reproduction commands. The app calculates all displayed metrics
from completed runs rather than filling unavailable results with examples.

We also include explicit finite differences with the stability constraint
$\alpha\Delta t/(\Delta x)^2\leq1/2$, and positive nonlinear least squares
using the analytical temperature expression. Finite differences know the
true diffusivity; analytical fitting knows the exact solution family. These
methods have a strong advantage on this simple manufactured problem and may
be both faster and more accurate than the PINN.

The value of this investigation is understanding how differential constraints
and sparse observations can work together in an inverse problem. It is not
evidence of superiority across arbitrary problems. Synthetic Gaussian noise,
an exact equation, known initial/boundary conditions and a small number of
seeds limit the conclusions. A loss threshold does not guarantee an accurate
parameter estimate. Every checkpoint describes its own configuration.

## Organization

```text
app.py                  Research-note entry point
dashboard/              Narrative, explicit controls, figures and artifact loading
src/                    Equation, data, model, losses, GD/SGD training and evaluation
experiments/            Matched scientific comparisons and reporting scripts
configs/                Quick and longer experiment settings
results/research/       Current measured runs and training replays
docs/                   Mathematical formulation and experimental methodology
```

Code uses consistent formatting, descriptive names and comments explaining
the mathematical steps. The workflow checks code style. Further detail is in
[the mathematical formulation](docs/mathematical_formulation.md) and
[the experimental methodology](docs/experimental_methodology.md).

## Reference

Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural
networks: A deep learning framework for solving forward and inverse problems
involving nonlinear partial differential equations. *Journal of Computational
Physics*, 378, 686–707.
[doi:10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045).

[MIT License](LICENSE).
