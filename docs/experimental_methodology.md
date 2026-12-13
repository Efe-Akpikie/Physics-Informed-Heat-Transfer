# Experimental methodology

## Reproducibility and artifacts

Run commands from the repository root with Python 3.11 or newer. Configuration
files record all point counts, loss weights, initialization, optimizer budgets,
precision, seed and CPU thread count. No training uses accelerators.
`torch.set_num_threads` sets the requested thread count before model creation.
NumPy uses independently spawned RNG streams for x, t, collocation, BC/IC and
noise. PyTorch seeds model initialization and uses deterministic algorithms.
Exact bitwise reproduction across PyTorch versions or CPU platforms is not
promised. Numerical metrics and timing should be compared with that context.

Each completed run directory contains:

| File | Contents |
| --- | --- |
| `report.json` | Configuration, metrics, baseline results and CPU/software metadata |
| `metrics.csv` | Flat configuration and PINN metrics |
| `history.csv` | Every backward objective evaluation and its trial-point losses |
| `model.pt` | CPU weights, physical parameter and architecture; weights-only load |
| `data.npz` | Training coordinates and targets actually used |
| `evaluation.npz` | Independent 101×101 reference, predictions and finite differences |

`results/default` is the longer demonstration. The experiment runner stores
shared runs under configuration hashes and reuses them across studies.
A source-code digest invalidates cached experiment runs after core changes.
`--force` explicitly retrains selected configurations. Summary CSVs preserve
mean, sample standard deviation and trial count. One-seed standard deviations
are undefined and appear as missing values; the dashboard omits their error
bars. Checkpoint files are small because the MLP has only 2,241 weights/biases.
The provided archive is deliberately a small research dataset, not generated
large training data. Checkpoints are for inference, not optimizer resumption.

## Optimizer accounting

All training is full-batch. Adam uses learning rate 0.001 by default. L-BFGS
uses persistent PyTorch optimizer state, history size 50, one requested
quasi-Newton iteration per outer call, and a strong-Wolfe line search.
The total objective includes all active loss components; a closure zeros
gradients, recomputes the objective and calls backward. A closure can be
evaluated multiple times per outer step. Every such backward call is counted.

History rows describe the parameter vector *at the objective evaluation*,
before an Adam update or at an L-BFGS trial point. The final checkpoint
is the accepted parameter vector after the final update. Thus the last
history row may differ slightly from the final reported estimate. Gradient
norm is the Euclidean norm over all active trainable parameter gradients.
`optimizer_step` identifies the outer call; `phase_iteration` identifies its
position in Adam or L-BFGS; `objective_evaluations` is the convergence axis
that accounts for line-search work. Line-search trial histories need not be
monotonic. Elapsed training time uses `time.perf_counter()` and includes
optimizer creation, logging and bookkeeping, but excludes data generation,
evaluation and artifact writing. PyTorch may take extra initialization time
in the first optimizer call of a fresh process. That startup cost is included.

The L-BFGS stage ends on its configured limit or an unchanged parameter vector.
An optional positive `early_stopping_loss` activates convergence-based
stopping. Defaults leave it disabled. Zero-weight loss components are skipped
and recorded as zero (inactive), rather than incurring unused derivative work.

## Studies

1. **Optimizers:** Adam, L-BFGS and hybrid use identical data, architecture,
   seed and initialization. Their different evaluation budgets are reported,
   not presented as equal-compute comparisons.
2. **Noise:** σ ∈ {0, .01, .05, .10}; matched coordinates and standardized
   Gaussian draws. Compare against positive analytical least squares.
3. **Data:** N ∈ {10, 25, 50, 100}; nested observation-coordinate and noise
   prefixes, with other point sets held fixed.
4. **Diffusivity:** α ∈ {.05, .10, .20}, with common initial estimate .5.
5. **Supervised control:** identical MLP and optimizer budgets, observation
   loss only. No diffusivity recovery is reported for this control.
6. **CPU cost:** representative thread counts and one-factor-at-a-time
   collocation and width sweeps. See below.

Quick mode uses 50 observations, 250 collocation, 50 boundary and 50 initial
points, 500 Adam steps and up to 100 L-BFGS iterations. Full mode uses
100/1000/100/100 points and 2000/500 optimizer limits. `--seeds 42 43`
provides two independent trials of each scientific configuration. Overlapping
trials are reused; the baseline quick inverse run participates in all relevant
studies. The manifest records what was requested. CSVs contain only completed
trials; interrupted configurations without a complete report are not shown.

## Evaluation

The evaluation field uses a 101×101 uniform grid, never supplied to training.
Metrics are MAE, RMSE, maximum absolute error and
$\|u_{pred}-u_{exact}\|_2/\|u_{exact}\|_2$. Diffusivity errors are absolute
and relative to the positive true value. PDE residual MSE is evaluated at
1,000 unseen random coordinates using the model's inferred/fixed diffusivity.
BC and IC MSEs use independent deterministic 201-point time/spatial slices.
Inferred residual is skipped for the observation-only control because it
has no physical estimation procedure. Ordinary field inference is warmed
up, then timed separately with gradients disabled.

Finite differences use known true diffusivity and are a forward baseline.
Analytical least squares uses noisy training observations to estimate
diffusivity and predicts its associated exact field. Baseline runtimes are
saved separately; these are not neural training runtimes. The dashboard
displays actual completed metrics with method assumptions made explicit.

## CPU benchmark protocol

Representative counts are 1, 2, 4 and 8 threads, restricted to available
logical cores. Baseline width is 32, depth 3, collocation count 1,000.
Separate sweeps vary collocation count over 100/250/500/1000/2000 and width
over 16/32/64 at one thread. Each independent trial initializes the model,
warms up with ten Adam updates, then times 100 updates with terminal output
disabled. Three repeats give a mean and sample standard deviation. The
throughput includes derivative evaluation, backward, optimizer update and
history recording. Adam has one backward objective evaluation per iteration,
so the corresponding average evaluation cost includes that same overhead.
Inference uses a warmed-up 10,201-point grid. No accuracy claim is made from
these short performance trials.

Only matching width-32, 1,000-collocation trials get a speedup relative to
one thread. CPU trials run sequentially to avoid oversubscription. Other
desktop activity, frequency scaling and operating-system scheduling can
still affect the results. Hardware and precision are recorded in benchmark
metadata. The initial 100-iteration measurements estimate the Adam portion
of a longer training job; L-BFGS line-search cost is variable and cannot be
predicted from Adam timing alone.

Small MLPs can spend more time coordinating threads than doing arithmetic.
Increasing collocation count expands derivative work, and increasing width
increases matrix and automatic-differentiation cost. Reducing threads and
logging, or using quick-mode datasets, can help. Aggressive point reduction
may compromise enforcement between training points. Float64 is configurable
but float32 remains the default. No reduced-precision computation is used.

## Scope of conclusions

This is a smooth, well-specified, low-dimensional manufactured problem.
Conventional methods have a strong structural advantage and may be both
faster and more accurate. Physics-informed learning is still of interest
when observations are sparse and governing differential equations are
available without a closed-form solution. That motivation is not evidence
of superiority on arbitrary inverse problems. Two seeds provide only a
limited view of variability. Full-budget noise/data sweeps and real-world
experiments are not implied by the quick results. See `results/RESULTS.md`
for the precise executed configurations and measured outcomes.
