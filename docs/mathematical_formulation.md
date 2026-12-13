# Mathematical formulation

On the dimensionless unit space-time square, the temperature satisfies

$$u_t=\alpha u_{xx},\quad \alpha>0,\quad u(x,0)=\sin(\pi x),\quad u(0,t)=u(1,t)=0.$$

Separation of variables with the first sine eigenfunction of the Dirichlet
Laplacian yields

$$u(x,t)=e^{-\alpha\pi^2t}\sin(\pi x).$$

Thus $u_t=-\alpha\pi^2u$ and $u_{xx}=-\pi^2u$, proving the PDE and the
initial and boundary conditions. The sine eigenfunction amplitude decays
exponentially. All quantities here are dimensionless; this demonstration
does not infer material properties from physical units or real sensors.

## Forward and inverse learning

The network maps $(x,t)$ to a scalar temperature through three 32-unit Tanh
hidden layers. The parameter count is

$$ (2\cdot32+32)+2(32\cdot32+32)+(32\cdot1+1)=2241.$$

Xavier-normal weights and zero biases initialize the MLP. Smooth Tanh
activations support the second derivatives required by the strong-form PDE.
For the inverse model, a further scalar $\rho$ defines
$\alpha=\operatorname{softplus}(\rho)+\epsilon_{tiny}$. The tiny positive
machine value protects against numerical underflow in extreme negative
parameters; at ordinary values it has no measurable effect. The inverse
softplus initialization is $\rho=\alpha_0+\log(-\operatorname{expm1}(-\alpha_0))$.

In the forward problem, diffusivity is fixed and only PDE, boundary and
initial losses are active. In the inverse problem, diffusivity and network
weights are jointly optimized. The trainer receives a model, labeled
observations, BC/IC targets and unlabeled collocation points. It does not
receive the true inverse diffusivity or the dense reference field. The
supervised control uses the same MLP and only the observation loss; its
physical buffer is inactive and is never reported as an estimate.

## Objective and derivatives

Each component is a sample mean of squared errors:

$$\mathcal L_f=\frac1{N_f}\sum(u_t-\alpha u_{xx})^2,\quad
\mathcal L_b=\frac1{N_b}\sum u_\theta(x_b,t_b)^2,$$
$$\mathcal L_i=\frac1{N_i}\sum[u_\theta(x_i,0)-\sin(\pi x_i)]^2,\quad
\mathcal L_d=\frac1{N_d}\sum[u_\theta(x_d,t_d)-y_d]^2,$$
$$\mathcal L=\lambda_f\mathcal L_f+\lambda_b\mathcal L_b+
\lambda_i\mathcal L_i+\lambda_d\mathcal L_d.$$

One reverse-mode pass computes both first derivatives; a second pass
computes the spatial second derivative. Both use `create_graph=True` to
allow parameter gradients through the derivatives. No explicit unnecessary
`retain_graph=True` is used. Coordinate tensors are detached before each
evaluation so training graphs do not span iterations. Backward frees each
objective graph; logged values are detached Python scalars. Ordinary
inference runs under `torch.inference_mode()`. Held-out residual evaluation
temporarily enables derivative graphs and then detaches the scalar result.

The derivative of the residual with respect to $\rho$ includes
$-\operatorname{sigmoid}(\rho)u_{xx}$, enabling diffusivity learning. Tests
verify nonzero physical-parameter gradients and known polynomial derivatives.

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
