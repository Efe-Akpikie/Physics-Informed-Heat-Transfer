"""Explanations that connect the research equations to their implementation.

These sections render text, mathematics and explanatory visual guides.
They never construct a model, train parameters or alter an experiment.
"""

import pandas as pd
import streamlit as st

from .visuals import (
    convergence_counter,
    diffusivity_branch,
    evaluation_split,
    loss_map,
    optimizer_sampling,
    segment_balance,
    training_cycle,
)


def heat_equation_derivation() -> None:
    st.subheader("Choosing a model for this rod")
    st.write(
        "A real rod can exchange heat in several directions. To focus on heat spreading "
        "along its length, we idealize it as thin enough that temperature is approximately "
        "uniform across each cross-section. We also assume its sides are insulated. These "
        "choices let us describe temperature using one spatial coordinate and account for "
        "heat exchange with the surroundings through the two ends."
    )
    st.write(
        "We take the rod to have constant cross-sectional area and uniform material "
        "properties. After the initial warming, there is no internal heater or other heat "
        "source. Thus a segment's temperature changes because heat enters or leaves it. "
        "These are modeling assumptions for our controlled experiment, rather than facts "
        "that a few sensor measurements could establish on their own."
    )
    st.subheader("Identifying the quantity we need to predict")
    st.write(
        "Let X measure distance from one end of a rod of length L, and let τ measure time "
        "since cooling began. We seek the temperature function ϑ(X,τ). Describing it as a "
        "function of both variables lets us ask for a temperature at any location and time, "
        "including places where we have no sensor."
    )
    st.latex(r"\vartheta(X,\tau)=\text{temperature at position }X\text{ and time }\tau,\qquad 0\le X\le L.")
    st.subheader("What changes the temperature of a small segment?")
    st.write(
        "Consider a short segment with length ΔX and cross-sectional area A. Its mass is "
        "ρₘAΔX, where ρₘ is material density. Specific heat capacity c tells us how much "
        "energy raises one unit of mass by one degree. These quantities connect a change "
        "in the segment's temperature to a change in its stored thermal energy."
    )
    st.write(
        "Now call the heat transfer rate per unit area q, positive toward increasing X. "
        "Heat enters the segment through its left face at rate Aq(X,τ) and leaves through "
        "its right face at rate Aq(X + ΔX,τ). Conservation of energy requires the difference "
        "to equal the rate of energy storage. Using the segment's mean temperature gives:"
    )
    segment_balance()
    st.latex(
        r"\underbrace{\rho_m c A\Delta X\,\frac{\partial\bar\vartheta}{\partial\tau}}"
        r"_{\text{energy stored per unit time}}"
        r"=\underbrace{Aq(X,\tau)-Aq(X+\Delta X,\tau)}_{\text{heat entering minus leaving}}."
    )
    st.write(
        "The bar denotes a segment average. Divide by AΔX and let the segment shrink to "
        "zero. The mean approaches the local temperature, and the difference in heat flux "
        "becomes a spatial derivative. We have obtained an energy balance, but still need "
        "to describe how heat flux depends on temperature."
    )
    st.latex(r"\rho_m c\,\frac{\partial\vartheta}{\partial\tau}=-\frac{\partial q}{\partial X}.")
    st.subheader("How does heat move between neighboring segments?")
    st.write(
        "The warm center is next to cooler material, so we need a relation describing heat "
        "flow from warmer regions toward cooler ones. We use Fourier's law: heat flux is "
        "proportional to the negative temperature gradient. Thermal conductivity k measures "
        "how readily the material conducts heat; the minus sign sets the direction of flow."
    )
    st.latex(r"q=-k\frac{\partial\vartheta}{\partial X}.")
    st.write(
        "Substitute this relation into the energy balance. Because we chose constant "
        "conductivity, k can be taken outside the spatial derivative:"
    )
    st.latex(
        r"\rho_m c\,\frac{\partial\vartheta}{\partial\tau}"
        r"=\frac{\partial}{\partial X}\left(k\frac{\partial\vartheta}{\partial X}\right)"
        r"=k\frac{\partial^2\vartheta}{\partial X^2}."
    )
    st.write(
        "Dividing by ρₘc produces our governing model: the one-dimensional heat equation. "
        "Its coefficient a is thermal diffusivity, the ratio of conductivity to volumetric "
        "heat capacity. It measures how quickly temperature differences spread through "
        "the material and has units of length squared per time."
    )
    st.latex(
        r"\boxed{\frac{\partial\vartheta}{\partial\tau}=a\frac{\partial^2\vartheta}{\partial X^2}},\qquad a=\frac{k}{\rho_m c}>0."
    )
    st.subheader("Completing the model: the ends and the starting temperature")
    st.write(
        "The heat equation describes how temperature evolves, but does not specify one "
        "particular cooling experiment. We must also state what happens at the endpoints "
        "and how the rod is heated initially. Holding both ends at the same reference "
        "temperature supplies the boundary conditions:"
    )
    st.latex(r"\vartheta(0,\tau)=\vartheta(L,\tau)=\vartheta_{\rm ref}.")
    st.write(
        "A 'warm center' does not uniquely determine an initial temperature curve. For "
        "our synthetic experiment, we choose a smooth sine-shaped profile with temperature "
        "rise Δϑ > 0 above the reference at the center:"
    )
    st.latex(r"\vartheta(X,0)=\vartheta_{\rm ref}+\Delta\vartheta\sin\left(\frac{\pi X}{L}\right).")
    st.write(
        "This profile matches the endpoint temperatures and has its maximum at the center. "
        "It is a deliberate experimental choice, rather than a consequence of energy "
        "conservation. Its simple form will also let us construct a known solution and "
        "measure how accurately we reconstruct it."
    )
    st.subheader("Returning to the research question")
    st.write(
        "We now have an equation and conditions that predict cooling for any chosen "
        "positive diffusivity a. The quantity we do not know is a itself. Our measurements "
        "must reveal that coefficient while also helping reconstruct the unobserved "
        "temperatures. We estimate this single diffusivity, rather than trying to identify "
        "conductivity, density and heat capacity separately."
    )
    st.subheader("Writing this experiment on a unit rod and time interval")
    st.write(
        "To simplify the numerical experiment, we now rescale the physical quantities. "
        "Divide position by L, time by a chosen observation interval τ꜀, and temperature "
        "above the reference by the initial center temperature rise Δϑ. The new variables "
        "x, t and u describe the same model in dimensionless form:"
    )
    st.latex(
        r"x=\frac{X}{L},\qquad t=\frac{\tau}{\tau_c},\qquad u=\frac{\vartheta-\vartheta_{\rm ref}}{\Delta\vartheta}."
    )
    st.write(
        "The chain rule changes the time derivative by a factor Δϑ/τ꜀ and the second "
        "spatial derivative by Δϑ/L². Substitute these into the physical equation and "
        "cancel the common temperature scale:"
    )
    st.latex(
        r"\frac{\Delta\vartheta}{\tau_c}u_t=a\frac{\Delta\vartheta}{L^2}u_{xx},\qquad \alpha=\frac{a\tau_c}{L^2}."
    )
    st.latex(
        r"\underbrace{\frac{\partial u}{\partial t}}_{\text{temperature change}}"
        r"=\alpha\underbrace{\frac{\partial^2u}{\partial x^2}}_{\text{spatial curvature}}."
    )
    st.write(
        "The chosen endpoint and initial temperatures become equally simple after scaling. "
        "Together they define the complete experiment used throughout this research note:"
    )
    st.latex(r"u(0,t)=u(1,t)=0,\qquad u(x,0)=\sin(\pi x),\qquad x,t\in[0,1].")
    st.caption(
        "The differential equation applies inside the rod after the initial time; the endpoint and initial values supply its conditions."
    )
    st.write(
        "Here u is temperature above the endpoint reference, expressed relative to the "
        "initial center temperature rise. Zero therefore means the reference temperature, "
        "not absolute zero. We will infer α, the dimensionless counterpart of a. The "
        "synthetic value 0.1 is dimensionless; it is not a material diffusivity in physical "
        "units. At a smooth temperature peak, spatial curvature is negative, so the model "
        "predicts cooling, as we expect for the warm center."
    )


def inverse_problem_explanation() -> None:
    st.subheader("What makes this an inverse problem?")
    st.write(
        "With the model now specified, a forward problem would give us α and ask for the "
        "temperatures it predicts. The initial sine profile and fixed endpoint temperatures "
        "complete that prediction problem."
    )
    st.write(
        "Our research question asks us to work in the other direction. We observe a few "
        "temperatures and use them, together with the equation and conditions we have "
        "just established, to estimate α and reconstruct u(x,t). Inferring the unknown "
        "coefficient from its observed effects is what makes this an inverse problem."
    )
    st.latex(r"\text{Forward: known }\alpha\;\longrightarrow\;\text{predicted temperatures}")
    st.latex(
        r"\text{Inverse: measured temperatures}\;\longrightarrow\;\text{estimated }\alpha\text{ and field}"
    )
    st.write(
        "Sparse noisy measurements can support several plausible reconstructions. Physical "
        "constraints help restrict them, but do not guarantee a unique or accurate estimate. "
        "For example, measurements taken only at time zero cannot identify diffusivity here: "
        "the initial profile is the same for every α. Measurements at later interior points "
        "reveal the rate of cooling."
    )


def analytical_solution_derivation() -> None:
    """Solve the specified forward problem before manufacturing sensor data."""
    st.write(
        "We have established a heat equation, endpoint temperatures and an initial profile. "
        "Before generating measurements, we can solve this particular forward problem "
        "exactly for any fixed positive α. The result will give our controlled experiment "
        "a known answer against which to evaluate the learned reconstruction."
    )
    st.latex(r"u_t=\alpha u_{xx},\qquad u(0,t)=u(1,t)=0,\qquad u(x,0)=\sin(\pi x).")
    st.subheader("1. Separate the dependence on position and time")
    st.write(
        "Seek a nonzero separated solution u(x,t) = φ(x)g(t): a spatial shape multiplied "
        "by a time-dependent amplitude. Substituting this product into the heat equation "
        "gives φg′ = αφ″g. Where the factors are nonzero, divide by αφg to separate the "
        "variables; the resulting differential equations extend across their zeros."
    )
    st.latex(r"\frac{g'(t)}{\alpha g(t)}=\frac{\phi''(x)}{\phi(x)}=-\lambda.")
    st.write(
        "The left side depends only on time and the right side only on position. For "
        "them to agree throughout the domain, both must equal a constant. We call it "
        "−λ, which gives two ordinary differential equations:"
    )
    st.latex(r"\phi''+\lambda\phi=0,\qquad g'+\alpha\lambda g=0.")
    st.subheader("2. Use the endpoint conditions to find the spatial shapes")
    st.write(
        "Because each endpoint stays at zero, a nontrivial separated solution needs "
        "φ(0) = φ(1) = 0. For positive λ, the spatial equation has the form below, "
        "where C and D are constants."
    )
    st.latex(r"\phi(x)=C\cos(\sqrt{\lambda}\,x)+D\sin(\sqrt{\lambda}\,x).")
    st.write(
        "The left endpoint makes C = 0. At the right endpoint, D sin(√λ) = 0. We want "
        "a nonzero shape, so D cannot vanish; instead √λ must be a positive integer "
        "multiple of π. The cases λ = 0 and λ < 0 give only the zero spatial solution "
        "when both endpoints are zero. Thus the allowed shapes are sine modes:"
    )
    st.latex(r"\lambda_n=n^2\pi^2,\qquad\phi_n(x)=\sin(n\pi x),\qquad n=1,2,\ldots.")
    st.caption(
        "A mode is one allowed spatial shape. Its multiplicative constant is absorbed "
        "into the coefficient used when the modes are combined."
    )
    st.subheader("3. Find how each spatial mode changes with time")
    st.write(
        "For mode n, substitute λₙ = n²π² into the time equation. Its solution is an "
        "exponentially decaying amplitude, with a constant Kₙ set by the starting state:"
    )
    st.latex(r"g_n'(t)=-\alpha n^2\pi^2g_n(t),\qquad g_n(t)=K_n e^{-\alpha n^2\pi^2t}.")
    st.write(
        "The heat equation and its zero endpoint conditions are linear, so we can add "
        "these separated solutions. Sine modes provide a basis for the initial profiles "
        "on this interval. We write their combined solution with coefficients bₙ:"
    )
    st.latex(r"u(x,t)=\sum_{n=1}^{\infty}b_n e^{-\alpha n^2\pi^2t}\sin(n\pi x).")
    st.subheader("4. Use our initial profile to determine the coefficients")
    st.write(
        "At time zero all exponential factors equal one, so the sine series must equal "
        "our chosen initial profile. Orthogonality means that different sine modes have "
        "zero integrated overlap. Multiplying by sin(nπx) and integrating therefore "
        "isolates the coefficient for mode n:"
    )
    st.latex(r"b_n=2\int_0^1u(x,0)\sin(n\pi x)\,dx.")
    st.write(
        "Our initial profile is already exactly the first sine mode. The integral of "
        "sin²(πx) over the unit interval is 1/2, while its overlap with every other sine "
        "mode is zero. Consequently only the first coefficient survives:"
    )
    st.latex(r"b_n=2\int_0^1\sin(\pi x)\sin(n\pi x)\,dx=\begin{cases}1,&n=1,\\0,&n\ge2.\end{cases}")
    st.subheader("5. Obtain and check the analytical temperature field")
    st.latex(r"\boxed{u(x,t)=e^{-\alpha\pi^2t}\sin(\pi x)}.")
    st.write(
        "The initial sine shape remains, while its amplitude decays exponentially. "
        "Larger diffusivity produces faster cooling. At t = 0 the exponential equals "
        "one, recovering the initial condition; at x = 0 or 1 the sine vanishes, "
        "satisfying both endpoint conditions. Its derivatives also satisfy the equation:"
    )
    st.latex(r"u_t=-\alpha\pi^2u,\qquad u_{xx}=-\pi^2u,\qquad u_t=\alpha u_{xx}.")
    st.write(
        "We can now use this derived solution to manufacture sparse measurements. The "
        "known field is a reference for our synthetic study, not an expression supplied "
        "to the inverse neural network during training."
    )


def network_structure(width: int = 32, depth: int = 3) -> None:
    st.subheader("What is a neural network?")
    st.write(
        "A neural network is a mathematical function built from simple adjustable operations. "
        "Its parameters determine how inputs are transformed into outputs. Training adjusts "
        "those parameters so the outputs agree with observations and other requirements. "
        "Here the inputs are position and time, and the output is one predicted temperature."
    )
    st.write(
        "A neuron first forms a weighted sum of its inputs and adds a bias. Weights determine "
        "how strongly each input contributes; the bias supplies an adjustable offset. An "
        "activation function then transforms that sum. A layer contains several neurons, "
        "and hidden layers pass their outputs to the next layer. 'Hidden' means intermediate: "
        "these values are neither measured temperatures nor separately labeled training targets."
    )
    st.latex(r"\text{One first-layer neuron:}\qquad h=\tanh(w_x\,x+w_t\,t+b).")
    st.caption(
        "The symbols wₓ, wₜ and b are learned coefficients. They are different from the physical diffusivity α."
    )

    # Render the actual configured layer counts, with a vertical flow on phones.
    width, depth = int(width), int(depth)
    layers = [("Inputs", "Position x<br>Time t")]
    layers.extend((f"Hidden layer {index}", f"{width} neurons<br>Tanh") for index in range(1, depth + 1))
    layers.append(("Output", "One temperature<br>u<sub>θ</sub>(x,t)"))
    cards = '<span class="network-arrow" aria-hidden="true">→</span>'.join(
        f'<div class="network-layer"><strong>{title}</strong><span>{description}</span></div>'
        for title, description in layers
    )
    st.markdown(
        """<style>
        .network-flow { display:flex; align-items:center; justify-content:center; gap:0.6rem;
                        margin:1.4rem 0; flex-wrap:wrap; }
        .network-layer { padding:1rem 0.7rem; border:1px solid #dcd6ca; border-radius:8px;
                         background:#f7f4ee; text-align:center; min-width:115px; }
        .network-layer strong, .network-layer span { display:block; }
        .network-layer strong { color:#253348; margin-bottom:0.4rem; }
        .network-layer span { font-size:0.85rem; line-height:1.5; }
        .network-arrow { color:#b84b36; font-size:1.4rem; }
        @media(max-width:700px) {
            .network-flow { flex-direction:column; }
            .network-layer { width:100%; box-sizing:border-box; }
            .network-arrow { transform:rotate(90deg); }
        }
        </style>"""
        f'<div class="network-flow" role="group" aria-label="Temperature network architecture">{cards}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Temperature-network structure: 2 inputs → {depth} hidden layer(s) of {width} neurons → 1 output. "
        "Diffusivity is a separate learned scalar, not a second network output."
    )
    st.subheader("From a single neuron to the temperature field")
    st.write(
        "For one coordinate pair, put position and time into the column vector z. A weight "
        "matrix W and bias vector b calculate all neurons in a layer together. Tanh acts on "
        "each entry. Let d be the number of hidden layers. The collection θ contains every "
        "network weight and bias."
    )
    st.latex(r"\mathbf z=\begin{bmatrix}x\\t\end{bmatrix},\qquad\mathbf h_1=\tanh(W_1\mathbf z+\mathbf b_1).")
    if depth > 1:
        st.latex(r"\mathbf h_\ell=\tanh(W_\ell\mathbf h_{\ell-1}+\mathbf b_\ell),\qquad\ell=2,\ldots,d.")
    st.latex(r"u_\theta(x,t)=W_{\rm out}\mathbf h_d+b_{\rm out}.")
    st.write(
        "Nonlinear activations let the network express more than a single linear relationship. "
        "We use Tanh because it is smooth: the heat equation needs a first derivative in time "
        "and a second derivative in space. The output layer is linear, so it can represent a "
        "temperature without a final activation restricting its range. Boundary and initial "
        "conditions are encouraged through losses rather than imposed exactly by this architecture."
    )
    st.latex(r"\tanh(s)=\frac{e^s-e^{-s}}{e^s+e^{-s}}.")

    rows = []
    for layer in range(1, depth + 1):
        inputs = 2 if layer == 1 else width
        rows.append(
            {
                "Layer": f"Hidden {layer}",
                "Weight shape": f"({width}, {inputs})",
                "Bias shape": f"({width},)",
                "Parameters": inputs * width + width,
            }
        )
    rows.append(
        {"Layer": "Output", "Weight shape": f"(1, {width})", "Bias shape": "(1,)", "Parameters": width + 1}
    )
    count = sum(row["Parameters"] for row in rows)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.write(
        f"Each matrix entry and bias is trainable, giving **{count:,} neural parameters** for "
        "this architecture. The inverse model adds one physical parameter. For the default "
        "three-layer, 32-neuron network, the count is:"
    )
    st.latex(r"(2\times32+32)+2(32\times32+32)+(32+1)=2{,}241.")
    with st.expander("Implementation details: arrays and initialization"):
        st.write(
            "Store N coordinate pairs in an (N, 2) array: position in the first column and "
            "time in the second. The network returns an (N, 1) array. The table uses PyTorch's "
            "weight convention, (number of outputs, number of inputs); batched layer "
            "evaluation is H = Z Wᵀ + b, followed by Tanh in hidden layers."
        )
        st.write(
            "Initialize every linear layer's weights with Xavier-normal initialization and "
            "its biases with zeros. This gives weights a scale appropriate to the number "
            "of input and output units, rather than starting every neuron identically. "
            "For a layer with nᵢₙ inputs and nₒᵤₜ outputs, the weight variance is:"
        )
        st.latex(r"\operatorname{Var}(W_{ij})=\frac{2}{n_{\rm in}+n_{\rm out}}.")
        st.write(
            "Set the random seed before constructing the network to reproduce its initial weights. These operations are implemented in `src/model.py`."
        )


def positive_diffusivity() -> None:
    st.subheader("Learning a diffusivity that stays positive")
    st.write(
        "Diffusivity must be positive for this heat-diffusion model. We therefore optimize "
        "an unrestricted scalar ρ and transform it using softplus. The symbol ρ here is "
        "a trainable numerical parameter; it is distinct from material density ρₘ in the "
        "energy-balance derivation."
    )
    st.latex(r"\boxed{\alpha=\operatorname{softplus}(\rho)=\ln(1+e^\rho)>0}.")
    st.write(
        "The logarithm is natural. Since 1 + exp(ρ) is greater than one for every finite "
        "real ρ, its logarithm is positive. This lets gradient updates move ρ freely while "
        "the physical estimate remains valid. The derivative is the sigmoid function:"
    )
    st.latex(r"\frac{d\alpha}{d\rho}=\frac{1}{1+e^{-\rho}}.")
    st.write(
        "Because this transformation is differentiable, the raw parameter can be learned "
        "during training. We update ρ, then read the corresponding α; we do not "
        "independently update both values."
    )
    diffusivity_branch()
    with st.expander("Starting from a chosen diffusivity estimate"):
        st.write(
            "If the desired initial estimate is α₀, initialize the raw parameter with the "
            "inverse of softplus. A numerically stable equivalent expression is:"
        )
        st.latex(r"\rho_0=\ln(e^{\alpha_0}-1)=\alpha_0+\ln(1-e^{-\alpha_0}).")
        st.write(
            "The implementation uses `expm1` for this initialization and PyTorch's stable "
            "`softplus` function when reading diffusivity. It also adds a tiny positive "
            "numerical floor to guard against underflow. These safeguards preserve the "
            "formula at ordinary parameter values to floating-point accuracy. The starting "
            "estimate is user-specified and does not come from the true reference value."
        )


def loss_formulas() -> None:
    st.subheader("Building the loss from what the prediction must satisfy")
    st.write(
        "The network now gives us a candidate temperature field uθ(x,t), and softplus(ρ) "
        "gives us a candidate diffusivity α. They will generally disagree with the physical "
        "model and measurements before training. To improve them, we turn each requirement "
        "into a residual—a signed measure of disagreement—and then into a nonnegative loss. "
        "We build those terms first and combine them afterward."
    )
    st.subheader("1. The predicted field should satisfy the heat equation")
    st.write(
        "Our governing equation requires the time derivative of temperature to equal α "
        "times its second spatial derivative. Substitute the network prediction into "
        "that equation and move everything to one side. The result is the equation residual:"
    )
    st.latex(
        r"r_f(x,t;\theta,\rho)=\frac{\partial u_\theta}{\partial t}-\alpha\frac{\partial^2u_\theta}{\partial x^2},\qquad\alpha=\operatorname{softplus}(\rho)."
    )
    st.write(
        "A field and diffusivity that satisfy the equation make this residual zero. We "
        "check it at Nf interior coordinates called collocation points. They need no "
        "temperature labels: the equation itself supplies the requirement. Squaring "
        "and averaging these residuals gives the equation loss:"
    )
    st.latex(r"\mathcal L_f=\frac{1}{N_f}\sum_{j=1}^{N_f}r_f(x_j,t_j;\theta,\rho)^2.")
    st.caption(
        "The derivatives are calculated from the neural prediction by automatic differentiation. "
        "Neither the analytical temperature expression nor the true diffusivity is used here."
    )
    st.subheader("2. The endpoints should remain at the prescribed temperature")
    st.write(
        "After rescaling, both rod ends stay at zero. At Nb boundary coordinates, the "
        "residual is simply the network's temperature minus that known target. The "
        "boundary loss penalizes any predicted endpoint warming or cooling away from zero:"
    )
    st.latex(r"r_b(x,t;\theta)=u_\theta(x,t)-0,\qquad x\in\{0,1\}.")
    st.latex(r"\mathcal L_b=\frac{1}{N_b}\sum_{j=1}^{N_b}r_b(x_j,t_j;\theta)^2.")
    st.subheader("3. The starting field should match our chosen initial profile")
    st.write(
        "We prescribed a sine-shaped starting temperature when defining the experiment. "
        "At Ni spatial positions with t = 0, compare the network prediction with sin(πx). "
        "This gives the initial-condition residual and its loss:"
    )
    st.latex(r"r_i(x;\theta)=u_\theta(x,0)-\sin(\pi x).")
    st.latex(r"\mathcal L_i=\frac{1}{N_i}\sum_{j=1}^{N_i}r_i(x_j;\theta)^2.")
    st.write(
        "In this study, the boundary and initial conditions are assumed known without "
        "noise. They are physical constraints, separate from the noisy sensor observations."
    )
    st.subheader("4. The reconstruction should agree with the noisy measurements")
    st.write(
        "For each of the Nd sensors, subtract the recorded temperature yⱼ from the "
        "prediction at the same position and time. The measurement loss is the mean "
        "squared sensor disagreement:"
    )
    st.latex(r"r_d(x_j,t_j;\theta)=u_\theta(x_j,t_j)-y_j.")
    st.latex(r"\mathcal L_d=\frac{1}{N_d}\sum_{j=1}^{N_d}r_d(x_j,t_j;\theta)^2.")
    st.write(
        "Only the recorded yⱼ values enter this term, even though we used the analytical "
        "solution to manufacture them. Because the readings contain noise, matching "
        "every sensor exactly is not necessarily desirable. The equation and condition "
        "losses help balance sensor agreement with a physically consistent field. "
        "We should not expect a perfect physical reconstruction to make every noisy "
        "sensor residual vanish."
    )
    with st.expander("Why squared sensor errors suit our noise model"):
        st.write(
            "For independent Gaussian noise with a fixed positive standard deviation σ, "
            "the negative log-likelihood of the observations is a constant plus a scaled "
            "sum of squared sensor residuals. Minimizing that sum therefore maximizes "
            "their likelihood under the assumed noise model:"
        )
        st.latex(
            r"-\log p(\mathbf y\mid\theta)=\text{constant}+\frac{1}{2\sigma^2}\sum_{j=1}^{N_d}[u_\theta(x_j,t_j)-y_j]^2."
        )
        st.write(
            "This motivates the squared-error form; it does not determine its weight "
            "relative to the physics terms. We choose those weights separately below. "
            "The mean squared measurement loss is also well-defined in our noise-free "
            "experiments, where σ = 0 and this positive-variance likelihood expression "
            "is not used."
        )
    st.subheader("Why square each residual and take a separate mean?")
    st.write(
        "Positive and negative residuals could cancel if we simply added them. Squaring "
        "makes every contribution nonnegative and penalizes larger disagreements more "
        "strongly. Averaging within each category prevents a term from receiving greater "
        "weight merely because it contains more points. The four sums use distinct point "
        "sets, even though each uses j as its local index."
    )
    st.subheader("Combining the requirements into one training objective")
    st.write(
        "We now combine the four mean squared losses using nonnegative weights λ. These "
        "weights control the relative importance of satisfying the equation, keeping the "
        "endpoints and initial profile correct, and fitting the measurements:"
    )
    st.latex(
        r"\boxed{\mathcal L(\theta,\rho)=\lambda_f\mathcal L_f+\lambda_b\mathcal L_b+\lambda_i\mathcal L_i+\lambda_d\mathcal L_d}."
    )
    st.write(
        "All four weights default to one in this study. Equal weights are a starting "
        "choice, not a guarantee that the terms have equal numerical scale or are "
        "balanced optimally. A finite combined loss encourages these requirements; "
        "it does not impose the equation and conditions exactly."
    )
    loss_map()
    st.subheader("From the combined loss to learning the parameters")
    st.write(
        "We have converted the reconstruction problem into a scalar objective depending "
        "on the network weights and biases θ and the raw diffusivity parameter ρ. "
        "The measurement and condition terms constrain the learned field; the equation "
        "residual couples that field to α, supplying the gradient that can adjust ρ. "
        "Training repeatedly changes these parameters to reduce their combined disagreement."
    )
    st.markdown(
        "**Input derivatives build the physics residual.** We differentiate predicted "
        "temperature with respect to position x and time t to obtain uₜ and uₓₓ.\n\n"
        "**Parameter gradients determine a training update.** We then differentiate the "
        "combined loss with respect to θ and ρ. Those gradients tell GD or SGD how to "
        "change the weights, biases and diffusivity estimate."
    )
    st.latex(
        r"\nabla_\theta\mathcal L(\theta,\rho),\qquad\frac{\partial\mathcal L(\theta,\rho)}{\partial\rho}."
    )
    st.write(
        "For the physical parameter, the chain rule carries the loss gradient through the softplus transformation we introduced earlier:"
    )
    st.latex(
        r"\frac{\partial\mathcal L}{\partial\rho}=\frac{\partial\mathcal L}{\partial\alpha}\frac{d\alpha}{d\rho}."
    )
    st.write(
        "GD evaluates the complete point sets to obtain this objective and its gradient. "
        "Mini-batch SGD estimates the same weighted objective from sampled points in "
        "each category. We next turn these gradients into the explicit update rules "
        "and training procedure."
    )


def gradient_computation() -> None:
    """Follow the actual differentiation paths before applying an update."""
    st.subheader("Computing the gradients of the loss")
    st.write(
        "The combined loss tells us how much the current reconstruction disagrees with "
        "the requirements. Training also needs the direction in which to change each "
        "parameter. A gradient collects the loss derivative for each trainable parameter. "
        "We obtain these derivatives by applying the chain rule to the computation that "
        "produced the loss."
    )
    st.markdown("**1. Record the forward computation.**")
    st.write(
        "At the current weights and biases θ, feed coordinates through the network to "
        "obtain uθ. Transform the current raw parameter ρ into α. PyTorch records how "
        "these values depend on the operations that produced them in a computational "
        "graph. The graph connects the loss back to every trainable weight, bias and ρ."
    )
    st.write(
        "In the inverse implementation, ρ is stored as `model.raw_alpha`, registered as "
        "a PyTorch `nn.Parameter` on the same model as the network. Passing "
        "`model.parameters()` to the optimizer therefore includes both the neural "
        "parameters and this raw scalar. `model.alpha` reads its softplus transform."
    )
    st.markdown("**2. Differentiate temperature with respect to the coordinates.**")
    st.write(
        "At collocation points, we first ask for the gradient of temperature with respect "
        "to the input pair [x, t]. The first column supplies uₓ and the second uₜ. "
        "Differentiate uₓ with respect to those inputs once more and select its x "
        "component to obtain uₓₓ:"
    )
    st.latex(r"\nabla_{(x,t)}u_\theta=[u_x,\,u_t],\qquad\nabla_{(x,t)}u_x=[u_{xx},\,u_{xt}].")
    st.write(
        "These are derivatives of the neural prediction at its current parameter values. "
        "Automatic differentiation applies exact derivative rules to the recorded "
        "operations, up to floating-point error. We do not approximate derivatives by "
        "perturbing coordinates or differentiate the analytical reference solution. "
        "Ordinary temperature predictions at sensors and condition points need only "
        "forward evaluation."
    )
    st.write(
        "Both input-derivative calls use `create_graph=True`. This records the derivative "
        "operations themselves so that the equation residual can subsequently be "
        "differentiated with respect to the network parameters. Detaching uₜ or uₓₓ "
        "before forming the loss would cut these required gradient paths."
    )
    st.markdown("**3. Backpropagate the combined scalar loss.**")
    st.write(
        "Once all residuals and losses have been evaluated, backpropagation applies the "
        "chain rule backward through the graph. For any trainable scalar p, a mean "
        "squared residual contributes a residual times its parameter derivative:"
    )
    st.latex(
        r"\mathcal L_s=\frac{1}{N_s}\sum_j r_{s,j}^2\quad\Longrightarrow\quad\frac{\partial\mathcal L_s}{\partial p}=\frac{2}{N_s}\sum_j r_{s,j}\frac{\partial r_{s,j}}{\partial p}."
    )
    st.write(
        "Here s denotes one of the four loss components, and p is a weight, bias or "
        "the raw physical scalar. The weighted contributions add. Thus a weight or bias "
        "receives information from every active requirement that depends on it:"
    )
    st.latex(
        r"\frac{\partial\mathcal L}{\partial p}=\lambda_f\frac{\partial\mathcal L_f}{\partial p}+\lambda_b\frac{\partial\mathcal L_b}{\partial p}+\lambda_i\frac{\partial\mathcal L_i}{\partial p}+\lambda_d\frac{\partial\mathcal L_d}{\partial p}."
    )
    st.write(
        "In `loss.backward()`, PyTorch performs these chain-rule calculations for the "
        "entire network and stores the resulting parameter gradients. Physics gradients "
        "also pass through the recorded input-derivative operations. We do not need to "
        "derive a separate hand-written gradient for each of the network's parameters."
    )
    with st.expander("A single-neuron example of backpropagation"):
        st.write(
            "To see the chain rule in a small example, consider one hidden neuron and "
            "a linear output evaluated at one sensor. This illustrates the measurement "
            "branch, rather than the complete multilayer physics-informed loss:"
        )
        st.latex(r"h=\tanh(w_x\,x+w_t\,t+b),\qquad\widehat u=vh+b_{\rm out},\qquad\ell_d=(\widehat u-y)^2.")
        st.write(
            "The derivative of Tanh is 1 − h². Multiplying derivatives along the path "
            "from the loss through the output and hidden neuron to a weight gives:"
        )
        st.latex(r"\frac{\partial\ell_d}{\partial w_x}=2(\widehat u-y)\,v\,(1-h^2)\,x.")
        st.latex(
            r"\frac{\partial\ell_d}{\partial b}=2(\widehat u-y)\,v\,(1-h^2),\qquad\frac{\partial\ell_d}{\partial v}=2(\widehat u-y)h."
        )
        st.write(
            "The actual network repeats this reasoning through all its layers and sums "
            "the contributions from the four losses. The equation term has additional "
            "paths through uₜ and uₓₓ; automatic differentiation includes those too. "
            "The symbols v and bₒᵤₜ in this example are an output weight and bias."
        )
    st.subheader("How the equation residual supplies a diffusivity gradient")
    st.write(
        "The temperature network takes only x and t, so it has no direct dependence on "
        "ρ. Diffusivity enters through the equation residual. Holding the network "
        "parameters fixed during this partial differentiation gives:"
    )
    st.latex(
        r"r_f=u_t-\alpha u_{xx},\qquad\frac{\partial r_f}{\partial\alpha}=-u_{xx},\qquad\frac{d\alpha}{d\rho}=\frac{1}{1+e^{-\rho}}."
    )
    st.write(
        "Apply the squared-residual rule and the softplus chain rule. In this model the "
        "other loss components have no direct ρ dependence, so the complete gradient "
        "for the raw diffusivity parameter is:"
    )
    st.latex(
        r"\boxed{\frac{\partial\mathcal L}{\partial\rho}=-\frac{2\lambda_f}{N_f}\frac{1}{1+e^{-\rho}}\sum_{j=1}^{N_f}r_f(x_j,t_j)\,u_{xx}(x_j,t_j)}."
    )
    st.write(
        "The sensors, initial condition and boundaries still matter to recovery: they "
        "shape the learned field, whose derivatives enter this expression. Joint "
        "training couples that field to the estimated diffusivity through the equation. "
        "No true diffusivity or analytical reference value is needed to calculate this "
        "gradient. A zero equation weight removes this direct learning signal to ρ."
    )
    st.write(
        "For SGD, use the same expression on the selected collocation mini-batch, "
        "replacing Nf with its actual point count. Each sampled loss component keeps "
        "its own mean and the same configured weight."
    )
    st.subheader("Compute all parameter gradients before updating")
    st.write(
        "At the beginning of an update we clear old parameter gradients with "
        "`optimizer.zero_grad(set_to_none=True)`, because PyTorch otherwise accumulates "
        "them. We then form the current loss and call `loss.backward()` once. Only after "
        "all gradients are available do we call `optimizer.step()`. Every gradient in "
        "that update therefore refers to the same current weights, biases and ρ. "
        "Clearing gradients resets stored derivatives, not learned parameter values; "
        "backward computes derivatives without taking the update itself. Coordinates, "
        "observed temperatures and fixed loss weights are not optimized."
    )

    training_cycle()


def optimizer_explanation() -> None:
    st.subheader("What does an optimizer do?")
    st.write(
        "An optimizer is the procedure that adjusts trainable parameters to reduce a loss. "
        "The gradient is a collection of derivatives: one for each parameter, describing "
        "how the loss changes when that parameter changes slightly. Moving opposite the "
        "gradient is a local downhill direction. The learning rate η sets the step size. "
        "Steps that are too large can overshoot or oscillate; very small steps can make "
        "progress slow. This nonlinear problem offers no guarantee of a global minimum."
    )
    st.markdown("**Gradient descent (GD): use every training point.**")
    st.write(
        "GD computes the complete weighted loss and its gradient before each update. For "
        "fixed parameters and a fixed dataset, this gradient is deterministic. Each update "
        "uses more points, but full-batch training is not automatically monotonic: an "
        "unsuitable learning rate can still increase the loss."
    )
    st.latex(r"\theta_{k+1}=\theta_k-\eta\nabla_\theta\mathcal L(\theta_k,\rho_k).")
    st.write(
        "Writing the network update layer by layer makes clear what changes. Each entry "
        "of a layer's weight matrix and bias vector moves against its own loss gradient:"
    )
    st.latex(
        r"W_\ell^{k+1}=W_\ell^k-\eta\left.\frac{\partial\mathcal L}{\partial W_\ell}\right|_{(\theta_k,\rho_k)}."
    )
    st.latex(
        r"\mathbf b_\ell^{k+1}=\mathbf b_\ell^k-\eta\left.\frac{\partial\mathcal L}{\partial\mathbf b_\ell}\right|_{(\theta_k,\rho_k)}."
    )
    st.write("The raw diffusivity parameter receives its own update using the gradient derived above:")
    st.latex(r"\rho_{k+1}=\rho_k-\eta\frac{\partial\mathcal L(\theta_k,\rho_k)}{\partial\rho}.")
    st.markdown("**Stochastic gradient descent (SGD): estimate the gradient from sampled points.**")
    st.write(
        "Strict single-sample SGD uses one sampled observation per update. Here we use its "
        "mini-batch form: at each update we randomly select up to B points separately from "
        "each category and compute the same weighted means on those subsets. A fresh subset "
        "is drawn for the next update. Within a subset we sample without replacement; a "
        "category with B or fewer points is used in full."
    )
    st.write(
        "The layer weights and biases use the same update formulas as above, with "
        "the gradient of the sampled loss in place of the complete-loss gradient:"
    )
    st.latex(r"\theta_{k+1}=\theta_k-\eta\nabla_\theta\mathcal L_{\mathcal B_k}(\theta_k,\rho_k).")
    st.latex(
        r"\rho_{k+1}=\rho_k-\eta\frac{\partial\mathcal L_{\mathcal B_k}(\theta_k,\rho_k)}{\partial\rho}."
    )
    st.write(
        "The subscript 𝓑ₖ denotes the selected mini-batches at update k. Uniform sampling "
        "makes their gradient an unbiased estimate of the full training gradient. Sampling "
        "introduces variability, so the update direction and loss can fluctuate. Fewer "
        "points per update do not guarantee a shorter time to an accurate reconstruction."
    )
    st.write(
        "In these equations k counts gradient updates; θ contains network weights and "
        "biases; ρ is the raw physical parameter; and η is the learning rate. Gradients "
        "for θ and ρ are evaluated at the same current state before either update is "
        "applied. Both methods here use a fixed learning rate without momentum or adaptive scaling."
    )
    st.subheader("Read the new physical estimate after updating the raw parameter")
    st.latex(r"\rho_{k+1}=\rho_k-\eta\,g_{\rho,k},\qquad\alpha_{k+1}=\operatorname{softplus}(\rho_{k+1})>0.")
    st.write(
        "Here gρ,ₖ is the full-loss ρ gradient for GD or its mini-batch estimate for SGD. "
        "We update ρ and then read the transformed diffusivity. We do not take an "
        "additional independent gradient step on α, clip it, or compare it with the true "
        "value during training. The transformation keeps the estimated coefficient "
        "positive. The same chosen learning rate is used for the network and raw scalar."
    )
    st.write(
        "A positive gradient decreases ρ and therefore decreases α; a negative gradient "
        "increases them. After the update, we run a fresh forward and derivative "
        "computation with the new parameters rather than reusing temperatures or "
        "derivatives from the preceding state. One iteration means one such update, "
        "not necessarily a pass over every training point."
    )
    st.caption(
        "With the default 50 observations, 250 collocation, 50 boundary and 50 initial points, "
        "GD uses 400 points per update. SGD with B = 32 uses 128: 32 from each category. "
        "If every category fits in its batch, SGD becomes equivalent to GD."
    )
    optimizer_sampling()
    with st.expander("A small example of a gradient update"):
        st.write(
            "Consider just one parameter w and the loss (w − 1)². At w = 2, the loss is "
            "1 and the gradient is 2. A learning rate of 0.1 moves the parameter to 1.8 "
            "and reduces this example loss to 0.64. This illustrates the update rule; "
            "it is not a measured PINN result."
        )
        st.latex(r"w_{\rm new}=2-0.1\times2=1.8,\qquad\mathcal L(w_{\rm new})=(1.8-1)^2=0.64.")


def convergence_explanation() -> None:
    """Explain the recorded stopping rule without implying physical accuracy."""
    st.subheader("How do we decide whether training has converged?")
    st.write(
        "Repeated updates need a stopping rule. In this study, 'converged' has a specific "
        "operational meaning: the complete training loss has stayed at or below a chosen "
        "threshold for a required number of consecutive checks. It is a recorded criterion, "
        "not a proof that we found the global minimum or recovered the true physical parameter."
    )
    st.markdown("**Check the same full objective for GD and SGD.**")
    st.write(
        "A small SGD mini-batch can happen to look easy, so its update loss alone should "
        "not decide convergence. Instead, at initialization, at the configured intervals "
        "and at the final update, we evaluate the combined loss on all fixed training "
        "points. These diagnostic evaluations do not change the parameters and do not "
        "use the dense reference field or true diffusivity."
    )
    st.latex(r"\ell_m=\mathcal L(\theta_{k_m},\rho_{k_m};\mathcal D_{\rm train}).")
    st.caption(
        "Here m indexes diagnostic checks, kₘ is the update being checked, and Dₜᵣₐᵢₙ "
        "contains the complete training point sets. The last check can occur between "
        "regular intervals when the update budget is reached."
    )
    st.markdown("**Require consecutive checks, rather than a single favorable value.**")
    st.write(
        "Let εL be the selected loss threshold and P the required number of passing "
        "checks. Increase a counter when the full loss passes; reset it to zero when "
        "the loss rises above the threshold. Confirm the criterion when the counter "
        "first reaches P:"
    )
    st.latex(
        r"c_m=\begin{cases}c_{m-1}+1,&\ell_m\le\varepsilon_L,\\0,&\ell_m>\varepsilon_L,\end{cases}\qquad c_{-1}=0."
    )
    st.latex(r"\text{First criterion confirmation: }c_m\ge P.")
    st.write(
        "Interactive experiments check every 100 updates and require three consecutive "
        "passing checks. Other saved configurations can use a different check interval. "
        "We report the update and elapsed time at confirmation, without guessing a "
        "crossing between checks. Hold the threshold, check interval and patience fixed "
        "when comparing GD and SGD convergence."
    )
    st.markdown("**Distinguish meeting the criterion from reaching the update limit.**")
    st.write(
        "With early stopping enabled, a confirmed criterion ends training at that check. "
        "With early stopping disabled, training continues to the chosen update budget "
        "and retains the first confirmation record. Loss can later rise again, so we "
        "also report the final checkpoint's loss. Evaluation uses that final checkpoint, "
        "not a checkpoint chosen afterward for having the best reference accuracy."
    )
    st.write(
        "If the criterion is never met, the run still ends at its update budget and its "
        "measured reconstruction is reported. The convergence update and time are "
        "missing, meaning 'not reached within this budget' rather than zero. A nearly "
        "flat loss or a stable diffusivity trajectory alone is not our stopping rule. "
        "We record component losses and gradient norms for interpretation, but the "
        "automatic criterion uses the full loss threshold and consecutive checks."
    )
    st.write(
        "Stopping and accuracy answer different questions. The first asks whether the "
        "chosen training criterion was met; the second asks whether the resulting "
        "temperatures and diffusivity are correct. We answer that second question "
        "with independent evaluation after the updates stop."
    )

    convergence_counter()


def evaluation_explanation() -> None:
    """Connect a completed parameter state to the metrics saved by evaluate.py."""
    st.write(
        "Once training ends—either after meeting the stopping criterion or exhausting "
        "the update budget—we keep the final parameters fixed. We now reveal the clean "
        "analytical reference and true diffusivity for assessment. Neither was used to "
        "decide when to stop. This separates optimization progress from physical recovery."
    )
    evaluation_split()
    st.subheader("1. Predict temperatures at coordinates outside the training labels")
    st.write(
        "We evaluate the final network on a separate 101 × 101 space–time grid, giving "
        "10,201 predictions. At the same coordinates we evaluate the analytical solution "
        "using the true diffusivity. These reference labels never entered training. "
        "The grid covers the same rod and time interval, so this measures reconstruction "
        "within the studied domain rather than extrapolation beyond it."
    )
    st.latex(
        r"\widehat u_j=u_{\theta_{\rm final}}(x_j,t_j),\qquad u_j^*=e^{-\alpha_{\rm true}\pi^2t_j}\sin(\pi x_j),\qquad e_j=\widehat u_j-u_j^*."
    )
    st.write(
        "The errors eⱼ compare predictions with clean reference temperatures, not with "
        "the noisy sensor values. Agreement at sensors can show how well the network "
        "fits observations; this separate field comparison shows how well it reconstructs "
        "the underlying temperature distribution. Ordinary prediction uses no gradient "
        "recording and makes no parameter updates."
    )
    st.subheader("2. Summarize the temperature reconstruction errors")
    st.write(
        "These metrics assess the clean temperature field only. The combined training "
        "loss also included equation, condition and noisy-sensor terms, so its numerical "
        "value is not a percentage temperature error."
    )
    st.write(
        "For N evaluation points, mean absolute error describes the average magnitude "
        "of a temperature error. Root mean squared error gives more emphasis to larger "
        "errors. Both use the same dimensionless temperature scale as u:"
    )
    st.latex(
        r"\operatorname{MAE}=\frac1N\sum_{j=1}^{N}|e_j|,\qquad\operatorname{RMSE}=\sqrt{\frac1N\sum_{j=1}^{N}e_j^2}."
    )
    st.write(
        "Relative L2 error compares the total size of the error with the size of the "
        "reference field. This is a ratio of global norms, rather than an average of "
        "pointwise percentage errors; individual reference temperatures can be zero "
        "at the endpoints without causing a pointwise division by zero. We display "
        "this ratio as a percentage:"
    )
    st.latex(
        r"E_{L^2}=\frac{\sqrt{\sum_j e_j^2}}{\sqrt{\sum_j (u_j^*)^2}},\qquad\text{reported percentage}=100E_{L^2}."
    )
    st.write(
        "The reference field here is nonzero, so the denominator is well-defined. "
        "Finally, maximum absolute error identifies the worst discrepancy on the "
        "sampled evaluation grid. A finer grid could reveal a larger error between "
        "these sampled points. Lower values of all four metrics mean a closer reconstruction."
    )
    st.latex(r"E_{\max}=\max_j |e_j|.")
    st.subheader("3. Compare the recovered diffusivity with the reference")
    st.write(
        "For an inverse run, read the positive diffusivity from the final raw parameter. "
        "Absolute error measures its distance from the true value; relative error "
        "expresses that distance as a fraction of the positive true diffusivity:"
    )
    st.latex(
        r"\widehat\alpha=\operatorname{softplus}(\rho_{\rm final}),\qquad E_{\alpha,\rm abs}=|\widehat\alpha-\alpha_{\rm true}|."
    )
    st.latex(r"E_{\alpha,\rm rel}=\frac{|\widehat\alpha-\alpha_{\rm true}|}{\alpha_{\rm true}}.")
    st.write(
        "We multiply the relative error by 100 when displaying a percentage. A good "
        "temperature reconstruction and a good parameter estimate are separate outcomes, "
        "so we report both. Forward solves already know diffusivity, and the observation-only "
        "control has no parameter-estimation procedure; neither is presented as inverse recovery."
    )
    st.subheader("4. Check the equation and conditions beyond their training samples")
    st.write(
        "We also calculate mean squared equation residual on 1,000 new random interior "
        "points, using the model's estimated or fixed diffusivity. Boundary error is "
        "checked at both endpoints at 201 times, and initial-condition error at 201 "
        "positions. These are post-training diagnostics, not additional losses used "
        "to choose the model or stop its updates."
    )
    st.latex(
        r"\operatorname{MSE}_{f,\rm eval}=\frac1M\sum_{j=1}^{M}[\widehat u_t-\widehat\alpha\widehat u_{xx}]_{(x_j,t_j)}^2."
    )
    st.write(
        "We enable input differentiation for this residual check, while leaving the "
        "parameters unchanged. The observation-only model does not receive a diffusivity "
        "residual score because it did not estimate that coefficient. Small equation "
        "residual alone cannot establish correct recovery: a field may satisfy the "
        "equation for an incorrect diffusivity or fail the measurements or initial condition."
    )
    st.subheader("Reading the measured results together")
    st.write(
        "We report the stopping outcome, temperature errors, parameter errors and physical "
        "diagnostics together. Training time measures the update-and-monitoring process; "
        "inference time measures a separate, warmed-up prediction of the dense grid. "
        "The following values and figures come from the selected completed run. Viewing "
        "them, changing a comparison, or playing a saved animation does not train the model."
    )


def training_walkthrough() -> None:
    st.subheader("Putting the method into a reproducible training loop")
    st.markdown(
        "1. **Choose the experiment and seed.** Record noise, point counts, architecture, "
        "starting diffusivity, method, learning rate, batch size and update budget.\n\n"
        "2. **Generate the four point sets.** Create noisy observations, unlabeled interior "
        "collocation points, zero-temperature endpoints and the initial sine profile. "
        "Set aside the independent reference grid for final evaluation.\n\n"
        "3. **Initialize what will be learned.** Seed the network's Xavier-normal weights, "
        "zero its biases, and convert the chosen α₀ to the raw scalar ρ₀. The trainable "
        "parameters are all network weights and biases together with ρ.\n\n"
        "4. **Select points for the next update.** GD uses all training sets; SGD samples "
        "a new mini-batch from each category. Neither method uses the dense reference field.\n\n"
        "5. **Predict and differentiate.** Feed coordinate rows [x, t] into the network. "
        "At collocation points, differentiate its output with respect to t once and x twice, retaining the "
        "derivative graph so the equation residual can also affect parameter gradients.\n\n"
        "6. **Assemble the loss and update parameters.** Calculate the four separate means "
        "and their weighted sum. Clear old parameter gradients, differentiate the sum "
        "with respect to θ and ρ, and apply the chosen gradient step. Reading softplus(ρ) "
        "then gives the updated diffusivity.\n\n"
        "7. **Check progress on a common objective.** At the configured intervals, evaluate "
        "the full training loss for both methods and save losses, diffusivity, time, work "
        "counts and field snapshots. Interactive runs check every 100 updates; three "
        "consecutive checks below the selected threshold confirm the stopping criterion. "
        "The criterion never uses the true diffusivity.\n\n"
        "8. **Evaluate the completed reconstruction.** Predict on the held-out grid, compare "
        "with the analytical field, and reveal the true diffusivity to calculate recovery "
        "error. Save the exact configuration and model alongside these measured results."
    )
    with st.expander("Where the mathematical steps appear in the project"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Implementation": [
                        "src/data.py",
                        "src/model.py",
                        "src/losses.py",
                        "src/train.py",
                        "src/evaluate.py",
                    ],
                    "Responsibility": [
                        "Generate coordinates and labeled conditions",
                        "Build the network and positive physical parameter",
                        "Differentiate temperature and form the four losses",
                        "Sample batches, apply GD/SGD and record convergence",
                        "Calculate unseen-field errors and save the run",
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )
