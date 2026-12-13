# Mathematical formulation

## From the research question to a model

We observe a few temperatures while a rod, initially warmest near its center,
cools with both ends held at the same reference temperature. We want to
reconstruct temperatures between the sensors and infer how quickly heat
spreads through the material. To do this, we first need a model connecting
the local temperature changes to heat transfer.

### Choosing the physical assumptions

We approximate the rod as thin enough that temperature is uniform across
its cross-sections, and assume its sides are insulated. This lets us model
heat flow along one coordinate and heat exchange with the surroundings
through the endpoints. Thinness alone does not establish one-dimensional
heat flow; these are explicit idealizations of our experiment.

We choose constant area and uniform material properties, with no internal
heating after the initial warming. These choices make temperature changes
in a segment depend on the heat entering and leaving it. They are modeling
assumptions, not deductions from a handful of measurements.

### Identifying the temperature field

Let $X$ be distance along a rod of length $L$, and let $\tau$ be time since
cooling began. Our unknown field is physical temperature $\vartheta(X,\tau)$.
A field, rather than only sensor values, allows predictions at unmeasured
positions and times.

### Balancing energy in a segment

A segment of area $A$ and length $\Delta X$ has mass $\rho_m A\Delta X$.
Density is $\rho_m$ and specific heat capacity is $c$. Let $q$ denote heat
transfer rate per unit area, positive toward increasing $X$. Conservation
requires the rate of energy storage to equal heat entering minus heat leaving:

$$\rho_m c A\Delta X\,\frac{\partial\bar\vartheta}{\partial\tau}
=Aq(X,\tau)-Aq(X+\Delta X,\tau).$$

The bar denotes the segment's mean temperature. Divide by $A\Delta X$ and
let $\Delta X\to0$; the average tends to the local temperature and the flux
difference becomes a derivative:

$$\rho_m c\,\vartheta_\tau=-q_X.$$

### Describing heat flow between neighboring segments

To relate flux to temperature, we use Fourier's law:

$$q=-k\vartheta_X.$$

Conductivity $k$ measures how readily the material conducts heat; the negative
sign directs flow toward lower temperature. Substitute this constitutive
relation into the energy balance. With constant conductivity,

$$\rho_m c\,\vartheta_\tau=(k\vartheta_X)_X=k\vartheta_{XX}.$$

Dividing by the volumetric heat capacity gives the governing heat equation:

$$\boxed{\vartheta_\tau=a\vartheta_{XX}},\qquad a=\frac{k}{\rho_m c}>0.$$

Physical diffusivity $a$ has units of length squared per time. The equation
has now emerged from conservation plus the chosen heat-flux law and assumptions.

### Completing this particular cooling experiment

The differential equation alone does not determine a unique temperature field.
Both endpoints are held at a common reference temperature:

$$\vartheta(0,\tau)=\vartheta(L,\tau)=\vartheta_{ref}.$$

A warm center does not uniquely imply a sine-shaped profile. For this synthetic
experiment we deliberately choose

$$\vartheta(X,0)=\vartheta_{ref}+\Delta\vartheta\sin(\pi X/L),\qquad\Delta\vartheta>0.$$

This smooth initial condition matches the endpoints and is warmest at the center.
It is an experimental choice, not a consequence of the conservation law. It also
provides a convenient analytical reference for evaluating the reconstruction.

The equation and conditions now predict temperatures for any positive $a$.
Our research question asks us to infer that coefficient from the observations
while reconstructing the field. We estimate the ratio $k/(\rho_m c)$ rather
than trying to recover all three material properties independently.

### Rescaling the completed model

Only after establishing the physical model do we simplify its units. Choose
an observation interval $\tau_c$ and define

$$x=X/L,\quad t=\tau/\tau_c,\quad
u=(\vartheta-\vartheta_{ref})/\Delta\vartheta.$$

The chain rule gives

$$\frac{\Delta\vartheta}{\tau_c}u_t
=a\frac{\Delta\vartheta}{L^2}u_{xx}.$$

Cancel the temperature scale and define the dimensionless diffusivity:

$$u_t=\alpha u_{xx},\qquad\alpha=a\tau_c/L^2.$$

The endpoint and initial conditions transform with the same scaling:

$$u(0,t)=u(1,t)=0,\qquad u(x,0)=\sin(\pi x),\qquad x,t\in[0,1].$$

The PDE applies in the rod's interior after the initial time. Zero temperature
means the endpoint reference, not absolute zero. The numerical reference value
0.1 is dimensionless; it is not a material diffusivity in physical units.
Density $\rho_m$ remains distinct from the trainable raw scalar $\rho$ used later.

## Connecting the model to forward and inverse problems

Given $\alpha$ and the specified initial/boundary conditions, predicting the
field is a forward problem. Our research question reverses that direction:
given sparse noisy observations, estimate $\alpha$ and reconstruct the field
through the model. This is an inverse problem because we infer an unknown
coefficient from its observed effects. Sparse observations may allow several
plausible reconstructions; adding physical constraints does not guarantee
accurate or unique recovery.

In forward PINN training diffusivity is fixed and only PDE, boundary and
initial losses are active. In inverse training diffusivity and network weights
are learned jointly. The trainer receives sensor labels, known initial and
boundary targets, and unlabeled equation-checking coordinates. Neither true
inverse diffusivity nor dense evaluation labels enters its objective. The
supervised control uses observation loss alone and has no parameter-estimation
procedure.

## Obtaining a known reference for the experiment

We now solve the completed forward problem for any fixed $\alpha>0$, before
choosing the reference diffusivity used to manufacture sensor observations:

$$u_t=\alpha u_{xx},\qquad u(0,t)=u(1,t)=0,\qquad u(x,0)=\sin(\pi x).$$

### Separating position and time

Seek a nonzero separated solution $u(x,t)=\phi(x)g(t)$. Substitution gives
$\phi g'=\alpha\phi''g$. Wherever the factors are nonzero,

$$\frac{g'}{\alpha g}=\frac{\phi''}{\phi}=-\lambda.$$

The two sides depend on independent variables, so they must equal a constant.
The resulting ordinary differential equations, which extend across factor
zeros, are $\phi''+\lambda\phi=0$ and $g'+\alpha\lambda g=0$.

### Applying the boundary conditions

For a nontrivial separated solution, the zero endpoints require
$\phi(0)=\phi(1)=0$. When $\lambda>0$,

$$\phi(x)=C\cos(\sqrt\lambda x)+D\sin(\sqrt\lambda x).$$

The left boundary makes $C=0$. The right boundary then gives
$D\sin(\sqrt\lambda)=0$. A nonzero shape needs $D\ne0$, so
$\sqrt\lambda=n\pi$, $n=1,2,\ldots$. Nonpositive $\lambda$ gives only the
zero solution under both endpoint conditions. We therefore obtain sine modes

$$\phi_n(x)=\sin(n\pi x),\qquad\lambda_n=n^2\pi^2.$$

### Finding time dependence and combining the modes

Each mode has a time factor satisfying

$$g_n'=-\alpha n^2\pi^2g_n,\qquad g_n(t)=K_n e^{-\alpha n^2\pi^2t}.$$

Linearity allows these separated solutions to be combined. The sine modes
form the basis for expanding the initial profile, giving

$$u(x,t)=\sum_{n=1}^{\infty}b_n e^{-\alpha n^2\pi^2t}\sin(n\pi x).$$

The constants $b_n$ absorb the spatial and temporal amplitudes.

### Applying the initial condition

At time zero the series must reproduce $u(x,0)$. Orthogonality of the sine
modes isolates their coefficients:

$$b_n=2\int_0^1u(x,0)\sin(n\pi x)\,dx.$$

For our chosen initial sine profile,

$$b_n=2\int_0^1\sin(\pi x)\sin(n\pi x)\,dx
=\begin{cases}1,&n=1,\\0,&n\ge2.\end{cases}$$

Only the first mode survives, so the temperature field is

$$u(x,t)=e^{-\alpha\pi^2t}\sin(\pi x).$$

The initial spatial shape retains its form while its amplitude decays
exponentially. Its derivatives satisfy $u_t=-\alpha\pi^2u$ and
$u_{xx}=-\pi^2u$, verifying the PDE. At time zero it gives the prescribed
initial profile, and its sine factor vanishes at both endpoints.

### Generating measurements from the derived field

Choose a reference $\alpha_{true}>0$ solely for the synthetic experiment.
Sample positions and times independently and uniformly over the unit interval.
Evaluate the derived field, then add independent Gaussian noise:

$$y_i^{clean}=e^{-\alpha_{true}\pi^2t_i}\sin(\pi x_i),\qquad
y_i=y_i^{clean}+\varepsilon_i,\quad\varepsilon_i\sim\mathcal N(0,\sigma^2).$$

The initial maximum temperature is one, so $\sigma$ is relative to that peak.
Record the random seed to reproduce sensor coordinates and noise. Evaluate
the reference separately on the dense grid reserved for final assessment.
The inverse PINN receives sparse noisy observations and physical constraints;
neither the analytical expression, reference diffusivity nor dense evaluation
labels is supplied to its training objective.

## Neural network structure

A neural network is a parameterized function built from layers of weighted
sums, biases and nonlinear activation functions. A first-layer neuron forms
$h=\tanh(w_x x+w_t t+b)$. The weights determine how inputs contribute; the
bias shifts the sum; Tanh provides a smooth nonlinear transformation. Hidden
neurons are intermediate computations, not separately observed targets.

The network maps $(x,t)$ to a scalar temperature through three 32-unit Tanh
hidden layers. For a column input $\mathbf z=[x,t]^\mathsf T$, its operations are

$$\mathbf h_1=\tanh(W_1\mathbf z+\mathbf b_1),\quad
\mathbf h_\ell=\tanh(W_\ell\mathbf h_{\ell-1}+\mathbf b_\ell),\ \ell=2,3,$$
$$u_\theta=W_{out}\mathbf h_3+b_{out},\qquad
\tanh(s)=\frac{e^s-e^{-s}}{e^s+e^{-s}}.$$

The output is linear; boundary and initial constraints are learned through
the loss rather than built into this architecture. The network output is
temperature alone. Diffusivity is a separate physical parameter, not a second
output neuron.

| Layer | Weight shape | Bias shape | Trainable values |
| --- | --- | --- | ---: |
| Hidden 1 | (32, 2) | (32,) | 96 |
| Hidden 2 | (32, 32) | (32,) | 1,056 |
| Hidden 3 | (32, 32) | (32,) | 1,056 |
| Output | (1, 32) | (1,) | 33 |

The neural parameter count is

$$ (2\cdot32+32)+2(32\cdot32+32)+(32\cdot1+1)=2241.$$

Xavier-normal weights and zero biases initialize the MLP. Smooth Tanh
activations support the second derivatives required by the strong-form PDE.
Xavier-normal initialization sets weight variance to $2/(n_{in}+n_{out})$;
set the seed before constructing the network to reproduce these draws.
In code, inputs have shape $(N,2)$ with columns $[x,t]$ and predictions have
shape $(N,1)$. PyTorch stores weights with shape (outputs, inputs), so a batched
layer evaluates $H=ZW^\mathsf T+b$ before its activation. Biases broadcast over
the $N$ samples.

## Positive diffusivity through softplus

For the inverse model, an additional unrestricted scalar $\rho$ defines

$$\alpha=\operatorname{softplus}(\rho)=\ln(1+e^\rho)>0,\qquad
\frac{d\alpha}{d\rho}=\frac{1}{1+e^{-\rho}}.$$

The logarithm is natural and the derivative is the sigmoid function, allowing
the raw parameter to be learned through this differentiable transformation.
We optimize $\rho$ and read the transformed $\alpha$; these are not two
independent trainable parameters. Together with the default network this
gives 2,242 trainable scalar values.

The implementation uses numerically stable PyTorch softplus and computes
$\alpha=\operatorname{softplus}(\rho)+\epsilon_{tiny}$. The tiny positive
machine value protects against numerical underflow in extreme negative
parameters; at ordinary values it has no measurable effect. The inverse
softplus initialization for a chosen initial estimate is
$\rho_0=\ln(e^{\alpha_0}-1)=\alpha_0+\ln(1-e^{-\alpha_0})$.
The code evaluates it as $\alpha_0+\log(-\operatorname{expm1}(-\alpha_0))$
to avoid cancellation. The true reference diffusivity is not used to choose
the inverse model's initial estimate.

## Objective and derivatives

The neural network and transformed physical parameter provide a candidate
field $u_\theta$ and diffusivity $\alpha=\operatorname{softplus}(\rho)$. Before
training these need not satisfy the model or observations. We construct a
residual for each requirement, turn it into a mean squared loss, and combine
the terms only after defining them.

### From the equation to an interior residual

Substitute the predicted field and estimated coefficient into the heat equation:

$$r_f(x,t;\theta,\rho)=\partial_tu_\theta(x,t)-\alpha\partial_{xx}u_\theta(x,t).$$

A field/coefficient pair satisfying the equation makes this residual zero.
At $N_f$ interior collocation coordinates we penalize its mean square:

$$\mathcal L_f=\frac1{N_f}\sum_{j=1}^{N_f}r_f(x_j,t_j;\theta,\rho)^2.$$

Collocation points have no temperature labels. Input derivatives come from the
network, not the analytical reference, and $\alpha$ is its current estimate,
not the true diffusivity used to manufacture observations.

### From endpoint temperatures to a boundary residual

The prescribed endpoints remain at zero after scaling, so predicted minus
target temperature is

$$r_b(x,t;\theta)=u_\theta(x,t)-0,\quad x\in\{0,1\},\qquad
\mathcal L_b=\frac1{N_b}\sum_{j=1}^{N_b}r_b(x_j,t_j;\theta)^2.$$

This term penalizes disagreement with either endpoint condition over time.

### From the initial profile to an initial-condition residual

At time zero, the candidate must agree with the chosen initial sine profile:

$$r_i(x;\theta)=u_\theta(x,0)-\sin(\pi x),\qquad
\mathcal L_i=\frac1{N_i}\sum_{j=1}^{N_i}r_i(x_j;\theta)^2.$$

Boundary and initial targets are assumed known without noise in this experiment.
They are distinct from the sparse, noisy temperature observations.

### From noisy measurements to a data residual

At each sensor coordinate subtract the recorded value $y_j$ from the prediction:

$$r_d(x_j,t_j;\theta)=u_\theta(x_j,t_j)-y_j,\qquad
\mathcal L_d=\frac1{N_d}\sum_{j=1}^{N_d}r_d(x_j,t_j;\theta)^2.$$

Only the recorded observations appear here. Neither their noise-free values
nor the analytical expression is supplied to the inverse objective. Because
readings contain noise, matching every one exactly is not necessarily desirable;
even an exact physical reconstruction generally has nonzero noisy-sensor errors.

For independent Gaussian noise with a fixed $\sigma>0$, the negative
log-likelihood of the observations is

$$-\log p(\mathbf y\mid\theta)=\mathrm{constant}+
\frac1{2\sigma^2}\sum_{j=1}^{N_d}r_d(x_j,t_j;\theta)^2.$$

Thus squared sensor errors are motivated by the assumed noise distribution.
The constant positive rescaling to a mean leaves this component's minimizer
unchanged. Its relative weighting against the physics terms remains a separate
choice. The implemented mean squared loss also applies at $\sigma=0$; the
positive-variance likelihood expression is not used for that case.

### Combining the requirements

Squaring prevents positive and negative residuals from canceling and penalizes
larger discrepancies more strongly. Taking a separate mean per category avoids
weighting it more simply because it contains more points. The four sums use
different point sets even though $j$ indexes each locally.

We then introduce nonnegative weights, with at least one active term:

$$\boxed{\mathcal L(\theta,\rho)=\lambda_f\mathcal L_f+\lambda_b\mathcal L_b+
\lambda_i\mathcal L_i+\lambda_d\mathcal L_d}.$$

Defaults set all four weights to one. Equal weights neither ensure equal
numerical scales nor establish an optimal statistical balance. These are soft
penalties: finite loss encourages the equation and conditions rather than
enforcing them exactly.

### Turning the combined objective into parameter updates

There are two distinct differentiation operations. First, input derivatives
$\partial_tu_\theta$ and $\partial_{xx}u_\theta$ build the equation residual.
Second, parameter gradients $\nabla_\theta\mathcal L$ and
$\partial\mathcal L/\partial\rho$ determine how the optimizer changes the
weights, biases and raw physical parameter. The data and condition terms
constrain the field; the equation residual couples it to diffusivity and
supplies the gradient to $\rho$.

The chain rule carries that loss gradient through softplus:

$$\frac{\partial\mathcal L}{\partial\rho}
=\frac{\partial\mathcal L}{\partial\alpha}\frac{d\alpha}{d\rho}.$$

### Computing input derivatives with automatic differentiation

During the forward computation, PyTorch records operations relating coordinate
inputs, network parameters, transformed diffusivity and loss. This computational
graph allows the chain rule to be applied automatically. At collocation points,
the first input gradient gives $[u_x,u_t]$. Differentiating its spatial component
again gives $[u_{xx},u_{xt}]$, from which we select $u_{xx}$. Ordinary sensor,
boundary and initial predictions require only the forward evaluation.

In inverse mode, the raw scalar $\rho$ is registered as `model.raw_alpha`, an
`nn.Parameter` on the same module as the temperature network. The optimizer
receives `model.parameters()`, including both the neural parameters and $\rho$.
The `model.alpha` property reads its positive softplus transform.

Both input-derivative passes use `create_graph=True`, so their operations remain
differentiable with respect to network parameters. Detaching the predicted
derivatives before constructing the residual would break those paths.
This evaluates derivative rules for the neural computation, rather than finite
differences or derivatives of the analytical reference. The MLP's sample rows
are independent, so supplying an all-ones output vector returns each row's
input derivatives from the sum of its outputs.

### Backpropagating the combined scalar objective

For a component $s$ and any trainable scalar $p$, the squared-residual rule is

$$\mathcal L_s=\frac1{N_s}\sum_j r_{s,j}^2
\quad\Longrightarrow\quad
\partial_p\mathcal L_s=\frac2{N_s}\sum_j r_{s,j}\,\partial_p r_{s,j}.$$

The complete gradient adds the component contributions with their configured
weights. Backpropagation follows the graph to every weight, bias and raw physical
parameter. Physics terms have paths through the input-derivative operations
as well as through ordinary network predictions; `loss.backward()` includes both.

For a small measurement-only example, let
$h=\tanh(w_x\,x+w_t\,t+b)$, $\widehat u=vh+b_{out}$, and
$\ell_d=(\widehat u-y)^2$. The chain rule gives

$$\partial_{w_x}\ell_d=2(\widehat u-y)v(1-h^2)x,\qquad
\partial_b\ell_d=2(\widehat u-y)v(1-h^2).$$

This illustrates one gradient path rather than a replacement for the complete
multilayer, derivative-dependent PINN graph.

Since the temperature network has no direct $\rho$ input, the equation
residual's derivative with respect to $\rho$ is
$-\operatorname{sigmoid}(\rho)\partial_{xx}u_\theta$. Only the PDE term has
direct $\rho$ dependence, so the full raw-parameter gradient is

$$\boxed{\frac{\partial\mathcal L}{\partial\rho}
=-\frac{2\lambda_f}{N_f}\frac1{1+e^{-\rho}}
\sum_{j=1}^{N_f}r_f(x_j,t_j)\partial_{xx}u_\theta(x_j,t_j)}.$$

The data and condition terms still influence recovery by shaping the learned
field whose derivatives appear here. No true diffusivity enters this gradient.
For SGD the same expression uses the sampled collocation points and their actual
batch count instead of $N_f$. Every loss retains its separate sample mean.

### Clearing gradients and applying a simultaneous parameter update

Clear old parameter gradients with `optimizer.zero_grad(set_to_none=True)` at
the beginning of each update, then assemble the loss and call backward once.
PyTorch otherwise accumulates gradients across calls. Only after the complete
backward pass does `optimizer.step()` change parameters, so all gradients in a
step refer to the same current state. Coordinates, labels and configured loss
weights are not optimized.

Clearing gradients does not reset learned parameter values. Calling backward
computes and stores derivatives; the separate optimizer step changes the
parameters. PyTorch's `SGD` optimizer with momentum zero implements the plain
gradient update in both cases: full point sets give GD, sampled sets give SGD.

Fresh coordinate graphs prevent dependencies across iterations; no unnecessary
`retain_graph=True` is used. Backward frees each objective graph and only detached
values are logged. Ordinary inference uses `torch.inference_mode()`. Residual
evaluation retains autograd where it needs temperature derivatives.

## Optimization with GD and mini-batch SGD

An optimizer adjusts parameters to reduce the loss. The gradient contains the
partial derivative with respect to each parameter; its negative is a local
downhill direction. The learning rate $\eta$ controls how far to move. A large
step can overshoot and increase the loss; a very small step can slow learning.
The nonlinear PINN objective does not guarantee a global optimum.

Full-batch gradient descent (GD) evaluates all active training point sets:

$$\theta_{k+1}=\theta_k-\eta\nabla_\theta\mathcal L(\theta_k,\rho_k),\qquad
\rho_{k+1}=\rho_k-\eta\partial_\rho\mathcal L(\theta_k,\rho_k).$$

For every layer $\ell$, this vector update includes the explicit weight and
bias operations

$$W_\ell^{k+1}=W_\ell^k-\eta\left.\frac{\partial\mathcal L}{\partial W_\ell}\right|_{(\theta_k,\rho_k)},$$
$$\mathbf b_\ell^{k+1}=\mathbf b_\ell^k-\eta\left.\frac{\partial\mathcal L}{\partial\mathbf b_\ell}\right|_{(\theta_k,\rho_k)}.$$

Mini-batch stochastic gradient descent (SGD) replaces $\mathcal L$ by
$\mathcal L_{\mathcal B_k}$, the weighted sum of component means evaluated on
sampled subsets at update $k$. We draw up to $B$ points uniformly without
replacement per category, independently resampling at the next update. Small
categories are used in full. The stochastic gradient is unbiased for the
full weighted objective because each component remains a separate mean.

$$\theta_{k+1}=\theta_k-\eta\nabla_\theta\mathcal L_{\mathcal B_k}(\theta_k,\rho_k),$$
$$\rho_{k+1}=\rho_k-\eta\partial_\rho\mathcal L_{\mathcal B_k}(\theta_k,\rho_k).$$

All gradients are evaluated at the same current parameter state. The two
methods use fixed learning rates, without momentum or adaptive scaling.
Full-batch gradients are deterministic for fixed weights and points; sampled
gradients introduce variability. Neither fact by itself proves that one
method will converge faster or give a better reconstruction. Compare updates,
processed points, elapsed time and final errors together.

After either method updates the raw physical scalar, read the new coefficient:

$$\rho_{k+1}=\rho_k-\eta g_{\rho,k},\qquad
\alpha_{k+1}=\operatorname{softplus}(\rho_{k+1})>0.$$

Here $g_{\rho,k}$ is the complete-loss gradient for GD or its mini-batch
estimate for SGD. There is no additional independent update or clipping of
$\alpha$. A positive gradient lowers $\rho$ and hence $\alpha$; a negative
gradient raises them. The same learning rate applies to network and physical
parameters. The next iteration recomputes predictions and their derivatives
using the new state. An iteration is one gradient update, not necessarily
a complete pass over the data.

## Reproducing the training procedure

1. Record the configuration and seed, then generate the four point categories.
   Keep the dense analytical evaluation labels out of training.
2. Initialize Xavier-normal network weights, zero biases and the raw physical
   scalar corresponding to the selected initial diffusivity.
3. Select all points for GD, or new mini-batches for SGD.
4. Predict temperatures and compute their input derivatives $u_t$ and $u_{xx}$.
   Keep derivative graphs differentiable with respect to network parameters.
5. Calculate all active component means and their weighted sum. Clear old
   parameter gradients, call backward, and update weights, biases and $\rho$.
6. Evaluate the complete training objective at common configured intervals.
   Confirm convergence only after the required consecutive checks. Record
   full losses, parameter trajectory, snapshots, timing and work counts.
7. After training, evaluate unseen coordinates and reveal true diffusivity to
   calculate field and recovery errors. Save the exact configuration and model.

The corresponding modules are `src/data.py`, `src/model.py`, `src/losses.py`,
`src/train.py` and `src/evaluate.py`. The interactive paper displays static
excerpts of these operations. Detailed batching and stopping semantics are
documented in [experimental methodology](experimental_methodology.md).

## From training to convergence and evaluation

### Define an operational convergence criterion

At initialization, each scheduled check and the final update, evaluate the
complete training objective without changing parameters. Let $k_m$ denote the
update at check $m$ and let

$$\ell_m=\mathcal L(\theta_{k_m},\rho_{k_m};\mathcal D_{train}).$$

Using the full fixed point sets for both GD and SGD prevents a favorable random
mini-batch from deciding convergence. For a threshold $\varepsilon_L>0$ and
patience $P$, maintain the consecutive-check counter

$$c_m=\begin{cases}c_{m-1}+1,&\ell_m\le\varepsilon_L,\\0,&\ell_m>\varepsilon_L,\end{cases}
\qquad c_{-1}=0.$$

The first check with $c_m\ge P$ confirms the criterion; report its update and
elapsed time, without interpolating between checks. Interactive experiments
use three consecutive passing checks, normally 100 updates apart. The final
budget check is also included even if it falls between regular intervals.
Other saved configurations record their own interval and patience.

Early stopping ends training upon confirmation. With early stopping disabled,
the run continues to its update limit and keeps the first confirmation record.
The final loss can subsequently rise above the threshold. A missing convergence
update means the criterion was not reached within the budget. Neither reference
diffusivity nor evaluation-grid labels enter this decision. Gradient norms and
parameter stability are diagnostics rather than separate stopping criteria.

This is an operational optimization criterion, not proof of global optimality
or accurate physical recovery. Evaluate the actual final checkpoint rather
than choosing an earlier one using reference accuracy after training.

### Evaluate the temperature field independently

Hold the completed parameters fixed. On an independent $101\times101$ grid,
evaluate both the network and the clean analytical reference:

$$\widehat u_j=u_{\theta_{final}}(x_j,t_j),\qquad
u_j^*=e^{-\alpha_{true}\pi^2t_j}\sin(\pi x_j),\qquad e_j=\widehat u_j-u_j^*.$$

The 10,201 reference labels never enter training or stopping. This grid lies
within the studied rod and time interval; it measures reconstruction rather
than out-of-domain extrapolation. It is separate from agreement with noisy
training sensors.

$$\operatorname{MAE}=\frac1N\sum_j|e_j|,\qquad
\operatorname{RMSE}=\sqrt{\frac1N\sum_j e_j^2},\qquad
E_{max}=\max_j|e_j|.$$

MAE describes average absolute error, RMSE gives greater emphasis to large
errors, and the maximum records the worst discrepancy at the sampled grid
coordinates. These are dimensionless temperature errors on the scale of $u$.
The discrete relative L2 error is

$$E_{L^2}=\frac{\sqrt{\sum_j e_j^2}}{\sqrt{\sum_j(u_j^*)^2}}.$$

This is a global norm ratio, not an average of pointwise percentages; zero
reference values at the endpoints therefore do not introduce pointwise
division by zero. The reference norm is nonzero in this experiment. Display
percentages as $100E_{L^2}$. The total training loss is a different quantity
and cannot itself be read as a percentage field error.

### Evaluate diffusivity recovery

For an inverse experiment, reveal the known synthetic coefficient only after
training and compare it with the transformed final estimate:

$$\widehat\alpha=\operatorname{softplus}(\rho_{final}),\qquad
E_{\alpha,abs}=|\widehat\alpha-\alpha_{true}|,\qquad
E_{\alpha,rel}=\frac{|\widehat\alpha-\alpha_{true}|}{\alpha_{true}}.$$

The denominator is positive. Relative parameter errors are displayed as
percentages by multiplying by 100. Report field accuracy and parameter recovery
separately; one does not guarantee the other. Known-diffusivity forward solves
and the supervised control are not reported as inverse recovery procedures.

### Assess physical consistency and prediction cost

At 1,000 new random interior coordinates, calculate

$$\operatorname{MSE}_{f,eval}=\frac1M\sum_j
[\widehat u_t(x_j,t_j)-\widehat\alpha\widehat u_{xx}(x_j,t_j)]^2.$$

The coefficient here is the estimated or fixed model value. Boundary MSE uses
both endpoints at 201 times; initial-condition MSE uses 201 positions at time
zero. No parameter update is made during these diagnostics. A low residual
alone does not establish correct diffusivity or agreement with observations
and conditions, so all errors are read together.

Ordinary inference disables gradient recording; only residual assessment needs
input differentiation. Training time and warmed-up dense-grid inference time
are measured separately. See [experimental methodology](experimental_methodology.md)
for detailed timing and checkpoint semantics.

## Conventional numerical methods

The explicit forward-time, centered-space update is

$$u_j^{n+1}=u_j^n+r(u_{j+1}^n-2u_j^n+u_{j-1}^n),\quad
r=\alpha\Delta t/(\Delta x)^2\leq1/2.$$

Boundary values are fixed to zero. The solver selects a stable time mesh
when one is not supplied and rejects unstable user-specified meshes.
Spatial updates are vectorized; time stepping remains sequential. With
$\Delta t=O(\Delta x^2)$, the scheme has combined second-order refinement
behavior for this smooth solution. Grid comparisons interpolate its output
onto the independent evaluation mesh.

SciPy `least_squares` minimizes the observation residuals of the analytical
expression with a positive bound on diffusivity. It has only one unknown
and knows the exact functional form, so it is expected to perform very
well here. PINNs need no closed-form solution but optimize many more
unknowns. This example offers no claim that PINNs outperform conventional
methods or provide novel research findings.

## Identifiability and limitations

Sensors at the boundaries or solely at $t=0$ contain no diffusivity
information. Uniform random interior sensor coordinates usually avoid
that degeneracy, but sparse noisy data can still lead to biased estimates.
Known exact boundary/initial conditions and a correctly specified PDE are
strong assumptions. Noise is independent additive Gaussian with standard
deviation relative to the maximum initial temperature, which is one.
Equal default loss weights are a practical choice, not an optimal balance
for every experiment. No confidence interval or real-world validation is
claimed. A checkpoint trained at one diffusivity is not a parametric
surrogate for arbitrary diffusivities.

## Reference

Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019).
Physics-informed neural networks: A deep learning framework for solving
forward and inverse problems involving nonlinear partial differential
equations. *Journal of Computational Physics*, **378**, 686–707.
[doi:10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045).
Bibliographic details verified against the publisher and the
[authors' repository](https://github.com/maziarraissi/PINNs).
