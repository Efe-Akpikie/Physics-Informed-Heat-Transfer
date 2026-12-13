# Experimental methodology

## The research question

Can a physics-informed neural network use a few noisy temperature measurements
to predict temperatures throughout a rod and estimate how quickly heat spreads
through it? Optimizer comparisons support this inverse-problem investigation.

## Measurements and physical constraints

We generate observations from the analytical solution at uniformly sampled
positions and times. Noise is independent, additive and Gaussian. Its standard
deviation is expressed relative to the initial maximum temperature, one.
Independent NumPy random streams generate sensor coordinates, collocation
points, conditions and noise. Smaller observation sets are nested prefixes;
changing their count preserves the other training sets.

The inverse model receives noisy observations, boundary and initial targets,
and unlabeled collocation coordinates. The true diffusivity and evaluation
labels do not enter its loss. The three-hidden-layer Tanh MLP has 2,241
parameters; positive diffusivity adds one scalar. Xavier initialization and
a fixed seed match the initial weights in controlled comparisons.

## GD and SGD

Both methods use the update $w_{k+1}=w_k-\eta\nabla\mathcal L(w_k)$, including
the unconstrained physical parameter. There is no momentum, line search,
adaptive scaling or optimizer-specific pretraining.

GD evaluates all training points in every active loss component. SGD uniformly
samples without replacement up to `batch_size` points within each category
per update, then independently samples again at the next update. Categories
smaller than the batch size are used completely. Each component remains a
separate mean, preserving its weight and giving an unbiased stochastic
estimate of the full objective. If every category fits in the batch, SGD is
equivalent to GD. Zero-weight components are skipped.

## What counts as convergence?

At initialization, every `eval_every` updates and at the final update, we
compute the full weighted training objective for both methods. Convergence
is confirmed when it is at or below `convergence_loss` at
`convergence_patience` consecutive checks. The reported convergence update
is the confirmation update, not an interpolated crossing. A missing value
means the criterion was not reached within the budget. With `early_stopping`
disabled, we continue to the common budget and preserve the first confirmed
criterion; the final loss may subsequently rise. The paper reports both.

This is an operational optimization criterion. It neither uses reference
diffusivity nor proves solution or parameter accuracy. Comparisons should
hold threshold, patience and check intervals fixed. Different check intervals
change the resolution and cost of convergence detection. The counter starts
at zero before the initialization check, increments for a passing check and
resets to zero whenever the full loss exceeds the threshold. SGD mini-batch
loss is never used as a substitute for this full-objective criterion. A flat
loss, small gradient norm or stable parameter trajectory is not an additional
automatic stopping rule in this implementation.

The reported accuracy belongs to the final saved checkpoint, whether training
ended by early stopping or by the update budget. With fixed-budget training,
the criterion can have been met earlier even though the final loss is above
the threshold; this is disclosed beside the recorded outcome. Reference
accuracy is not used to select an earlier checkpoint after the fact.

## Accounting for work

We count gradient updates, objective evaluations, training points processed
and diagnostic points processed separately. The total points-processed axis
includes both categories. Each diagnostic evaluates the complete training
set without parameter backward. Updating the network evaluates its current
batch and calls backward. Thus one diagnostic and one update are counted
as objective evaluations but have different costs; point counts are not
claimed to be floating-point operation counts.

History rows correspond to post-update full-objective checks. The
`update_loss` and gradient norm describe the most recent update's pre-update
batch, and are undefined/zero before the first update. This avoids confusing
SGD's random batch loss with the common convergence objective.

Training timing uses `time.perf_counter()` after optimizer creation. It
includes update work, diagnostics, recording predictions, progress callbacks
and logging. Data generation, optimizer construction, evaluation and file
writing are excluded; the visible end-to-end wait is consequently longer.
Package versions, system load and stochastic trajectories affect reproduction.

## Evaluation and animations

We compare the final field with the analytical reference on an independent
101×101 grid. Metrics include MAE, RMSE, maximum absolute error and relative
L2 error $\|u_{pred}-u_{exact}\|_2/\|u_{exact}\|_2$. Diffusivity errors are
absolute and relative to its true value. Additional diagnostics use 1,000
unseen random residual points and separate boundary/initial slices.

The grid covers the training domain, so it assesses reconstruction within that
domain rather than extrapolation. It provides clean reference temperatures,
not noisy sensor readings. For predictions $\widehat u_j$, reference values
$u_j^*$ and errors $e_j=\widehat u_j-u_j^*$, MAE averages $|e_j|$, RMSE is the
square root of the mean $e_j^2$, and maximum absolute error is $\max_j|e_j|$.
Relative L2 is a ratio of whole-field norms, not a mean of pointwise relative
errors; this avoids dividing by zero at zero-temperature endpoints. Its
displayed percentage is 100 times the ratio. These metrics differ from the
weighted training objective, which also contains physics, conditions and
noisy-observation disagreement.

For inverse runs, the final coefficient is
$\widehat\alpha=\operatorname{softplus}(\rho_{final})$, with absolute error
$|\widehat\alpha-\alpha_{true}|$ and relative error
$|\widehat\alpha-\alpha_{true}|/\alpha_{true}$. True diffusivity is revealed for
this calculation only after training. A forward solve has a known coefficient;
the observation-only control has no diffusivity-estimation procedure. Their
outputs are not presented as recovered inverse parameters.

Residual assessment uses the model's estimated or fixed coefficient at 1,000
fresh random interior coordinates. Boundary MSE uses both endpoints at 201
times (402 predictions); initial MSE uses 201 spatial positions at time zero.
Parameters are unchanged during these checks. Input differentiation remains
enabled only where the equation residual requires it. Low residual does not
prove an accurate coefficient or agreement with the initial condition and
measurements, so it is interpreted alongside the field and parameter errors.

Ordinary dense-grid inference disables gradient recording. Inference timing is
measured after a small prediction warm-up and separately from training time.
Neither these post-training diagnostics nor their reference labels determine
the stopping decision.

Heat-flow animation advances physical time in the completed field. Training
animation instead advances recorded model updates on a fixed 41×31 grid.
Every frame contains a prediction actually recorded during that trial, with
a fixed scale across frames. Neither animation trains the model or invents
intermediate optimization states.

## Controlled studies and repeated seeds

Noise, sensor count, initial estimate, diffusivity, learning rate and mini-batch
studies vary one factor at a time. GD/SGD comparisons preserve data and initial
weights when seeds match. The supervised control has the same MLP and sees
only observation labels; it has no diffusivity estimation procedure.

Compare update counts, elapsed time and processed points alongside final
accuracy. Selected runs that also differ in other settings are identified in
the paper. Repeated-trial summaries group matching configurations across seeds
and use the sample standard deviation. One trial cannot estimate variability.
Small seed counts support only limited conclusions.

## Saved records and interpretation

Every completed run contains `report.json`, `metrics.csv`, `history.csv`,
`model.pt`, `data.npz`, `evaluation.npz` and `replay.npz`. A report is written
only after completion. Interactive submissions get new directories so they
preserve prior trials; CLI studies reuse configuration-and-source signatures.
Only schema-version-two GD/SGD records under `results/research/` appear in
the research page. Earlier records are historical, with their original labels.

Conventional comparisons explicitly distinguish known-diffusivity finite
differences from analytical parameter fitting. This smooth one-dimensional
problem favors both methods. Real-world robustness, uncertain equations,
non-Gaussian sensors and arbitrary-diffusivity surrogates are outside the
claims of this study.
