"""A connected research narrative, from measurements to interpretation."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from experiments.common import result_row
from src.config import Config
from src.data import generate
from src.evaluate import predict
from .artifacts import ROOT, available_runs, label, load
from .controls import experiment_controls
from .visuals import analytical_mode, measurement_generation, rod_preview
from .explanations import (
    analytical_solution_derivation,
    convergence_explanation,
    evaluation_explanation,
    gradient_computation,
    heat_equation_derivation,
    inverse_problem_explanation,
    loss_formulas,
    network_structure,
    optimizer_explanation,
    positive_diffusivity,
    training_walkthrough,
)
from .figures import (
    COLORS,
    field_comparison,
    heat_evolution,
    loss_and_parameter,
    sensors,
    style,
    training_replay,
)


def show(figure, key: str) -> None:
    # Text captions wrap naturally on a phone, unlike Plotly's SVG titles.
    if figure.layout.title.text:
        st.markdown(f"**{figure.layout.title.text}**")
        figure.update_layout(title_text="")
    st.plotly_chart(figure, use_container_width=True, key=key, config={"displaylogo": False})


def section(number: str, title: str) -> None:
    st.markdown(f'<p class="section-number">{number}</p>', unsafe_allow_html=True)
    st.header(title, anchor=f"section-{number}")


def introduction(run: dict | None) -> None:
    section("01", "The problem: a warm rod, a few measurements")
    st.write(
        "Imagine a thin rod warmed most strongly near its center, with both ends held at the "
        "same fixed reference temperature. We record temperatures at only a few positions "
        "and times while the rod cools. We want to use those measurements to predict "
        "temperatures throughout the rod and discover how quickly heat spreads through it."
    )
    st.write(
        "To answer that question, we first need a mathematical description of how this rod "
        "exchanges and stores heat. We will build that model from the physical situation, "
        "explain the assumptions we choose, and identify which quantity the measurements "
        "must help us recover."
    )
    config = run["config"] if run else Config().to_dict()
    rod_preview(config["true_alpha"])
    heat_equation_derivation()
    inverse_problem_explanation()

    if run is not None:
        config = run["config"]
        st.info(
            f"Displayed experiment: {config['strategy'].upper()}, {config['problem']}, "
            f"{config['observations']} measurements, noise σ={config['noise']:g}, "
            f"true α={config['true_alpha']:g}, starting α={config['initial_alpha']:g}, "
            f"learning rate {config['learning_rate']:g}, seed {config['seed']}."
        )


def measurements(run: dict | None) -> None:
    section("02", "We derive a reference solution, then generate measurements")
    analytical_solution_derivation()
    config = run["config"] if run else Config().to_dict()
    analytical_mode(config["true_alpha"])
    st.subheader("Turning the derived solution into sensor measurements")
    st.markdown("**Choose a reference diffusivity and sample sensor coordinates.**")
    st.write(
        "For data generation, choose a positive reference value αₜᵣᵤₑ and sample sensor "
        "positions xᵢ and times tᵢ independently and uniformly over the unit interval. "
        "Evaluate the solution we have just derived at those coordinates to obtain "
        "clean temperatures:"
    )
    st.latex(r"y_i^{\rm clean}=e^{-\alpha_{\rm true}\pi^2t_i}\sin(\pi x_i).")
    st.markdown("**Add controlled measurement noise.**")
    st.write(
        "Add an independent Gaussian perturbation to each clean temperature, giving the "
        "noisy values seen by the inverse model. Because our maximum initial temperature "
        "is one, σ = 0.01 means a noise standard deviation equal to 1% of that initial "
        "peak. A recorded random seed makes the coordinates and noise reproducible."
    )
    st.latex(r"y_i=y_i^{\rm clean}+\varepsilon_i,\qquad\varepsilon_i\sim\mathcal N(0,\sigma^2).")
    data = load(run["folder"] / "data.npz", "npz") if run else generate(Config())
    measurement_generation(data, config["true_alpha"])
    show(sensors(data), "measurements")
    st.caption(
        "Each dot is one observed temperature. The empty space between dots is where we ask the network to reconstruct the field."
    )
    if run is None:
        st.caption("This is an illustrative generated dataset. No trained result is being displayed yet.")
    st.markdown("**Keep an independent field for evaluation.**")
    st.write(
        "We also evaluate the analytical expression on a separate dense grid to check "
        "the reconstruction after training. Those dense temperature labels and αₜᵣᵤₑ "
        "are withheld from the inverse training objective. It receives only the sparse "
        "noisy measurements and the governing equation, boundary and initial conditions."
    )
    with st.expander("Read the measurement-generation step"):
        st.code(
            "# Evaluate the reference solution at the sampled sensor coordinates.\n"
            "clean_temperatures = exact(positions, times, true_alpha)\n\n"
            "# Add independent measurement noise.\n"
            "measurement_noise = rng.normal(0.0, noise_std, clean_temperatures.shape)\n"
            "observed_temperatures = clean_temperatures + measurement_noise",
            language="python",
        )
        st.caption(
            "An explanatory excerpt from the data-generation procedure; this block displays code and does not execute it."
        )


def method(run: dict | None = None) -> None:
    section("03", "We reconstruct the field by learning from physics")
    config = run["config"] if run else Config().to_dict()
    network_structure(width=config["width"], depth=config["depth"])
    positive_diffusivity()
    loss_formulas()
    with st.expander("Read how automatic differentiation builds the equation loss"):
        st.code(
            "# Start a fresh coordinate graph at this update's collocation points.\n"
            "points = points.detach().requires_grad_(True)\n"
            "temperature = model(points)\n\n"
            "# Columns correspond to [x, t]. Keep derivative operations differentiable.\n"
            "first = torch.autograd.grad(\n"
            "    temperature, points,\n"
            "    grad_outputs=torch.ones_like(temperature), create_graph=True,\n"
            ")[0]\n"
            "u_x, u_t = first[:, :1], first[:, 1:]\n\n"
            "second = torch.autograd.grad(\n"
            "    u_x, points,\n"
            "    grad_outputs=torch.ones_like(u_x), create_graph=True,\n"
            ")[0]\n"
            "u_xx = second[:, :1]\n\n"
            "equation_residual = u_t - model.alpha * u_xx\n"
            "equation_loss = equation_residual.square().mean()",
            language="python",
        )
        st.write(
            "This mirrors `src/losses.py`. Rows of this MLP are independent, so the "
            "all-ones vector differentiates the sum of outputs while retaining each "
            "row's coordinate derivatives. Detaching the input coordinates starts a "
            "fresh graph; the temperature and its derivatives remain connected to "
            "the trainable network. Parameter backpropagation follows after the full "
            "loss has been assembled."
        )


def experiments() -> None:
    section("04", "We design and run the experiment")
    st.write(
        "We now have a combined loss that measures how our candidate field and diffusivity "
        "disagree with the model and measurements. Training consists of repeatedly "
        "predicting temperatures, forming that loss, and updating the trainable parameters. "
        "We use GD or mini-batch SGD to choose each update."
    )
    gradient_computation()
    optimizer_explanation()
    convergence_explanation()
    training_walkthrough()
    with st.expander("Read the update rule used for both methods"):
        st.code(
            "# Create once, before the training loop. In inverse mode the model\n"
            "# registers the network weights, biases and raw diffusivity parameter.\n"
            "optimizer = torch.optim.SGD(\n"
            "    model.parameters(), lr=learning_rate, momentum=0.0,\n"
            ")\n\n"
            "# One training update; repeat with the newly updated parameters.\n"
            "# GD uses all points; SGD samples a new mini-batch for each update.\n"
            'batch = data if strategy == "gd" else sample_batch(data, batch_size, generator)\n\n'
            "# Gradients from separate updates must not accumulate.\n"
            "optimizer.zero_grad(set_to_none=True)\n"
            "loss, loss_parts = components(model, batch, weights)\n"
            "# Backpropagate to every trainable weight, bias and raw diffusivity scalar.\n"
            "loss.backward()\n"
            "optimizer.step()\n"
            "# model.alpha now reads softplus of the updated raw parameter.",
            language="python",
        )
        st.caption(
            "PyTorch's SGD class implements the plain update for both methods here: "
            "using every point gives GD, while sampling mini-batches gives SGD. The "
            "same optimizer updates the network and raw diffusivity parameter. This "
            "annotated excerpt is displayed, not executed by the code block."
        )
    st.subheader("Choose a question and run the experiment")
    st.write(
        "Begin with one reconstruction, then change one assumption at a time. We can "
        "investigate noisier measurements, fewer sensors, a different starting estimate, "
        "or the contribution of the physical constraints. Comparing GD and SGD is one "
        "supporting investigation into how training affects the reconstructed solution."
    )
    experiment_controls()


def results(run: dict | None) -> None:
    section("05", "We examine the reconstruction")
    evaluation_explanation()
    if run is None:
        st.info("Run an experiment above to reveal its reconstruction, measured errors and training replay.")
        return

    config, metrics = run["config"], run["metrics"]
    grid = load(run["folder"] / "evaluation.npz", "npz")
    history = load(run["folder"] / "history.csv", "csv")
    replay = load(run["folder"] / "replay.npz", "npz")
    inverse = config["problem"] == "inverse"

    st.subheader("What happened in this completed run?")
    st.caption(
        f"Recorded stopping settings: full training loss ≤ {config['convergence_loss']:g} "
        f"for {config['convergence_patience']} consecutive checks; regular check interval "
        f"{config['eval_every']:,} updates; early stopping "
        f"{'enabled' if config['early_stopping'] else 'disabled'}. "
        f"Training ended after {metrics['optimizer_steps']:,} updates "
        f"({metrics['stopping_reason']})."
    )
    if metrics["converged"]:
        st.success(
            f"The operational criterion was first confirmed at update {metrics['convergence_step']:,} "
            f"after {metrics['convergence_seconds']:.1f} seconds. Final full loss: {history.total.iloc[-1]:.4g}."
        )
        if history.total.iloc[-1] > config["convergence_loss"]:
            st.caption(
                "The criterion was met earlier, but the final checkpoint is above the threshold. "
                "Training continued to the requested budget, and the loss subsequently rose. "
                "The accuracy metrics below describe this final checkpoint."
            )
    else:
        st.info(
            f"The convergence criterion was not reached within {metrics['optimizer_steps']:,} updates. "
            f"Final full training loss: {history.total.iloc[-1]:.4g}. We still evaluate and report this run."
        )
    columns = st.columns(4)
    columns[0].metric("Temperature error · relative L2", f"{metrics['relative_l2']:.2%}")
    columns[1].metric("Temperature error · RMSE", f"{metrics['rmse']:.4f}")
    columns[2].metric("Estimated diffusivity", f"{metrics['alpha']:.5f}" if inverse else "Not estimated")
    columns[3].metric("Training time", f"{metrics['training_seconds']:.1f} s")

    if inverse:
        st.write(
            f"For this run, we recover **α = {metrics['alpha']:.5f}** from a reference value of "
            f"**{config['true_alpha']:g}**. The absolute estimation error is "
            f"**{metrics['alpha_absolute_error']:.5f}**, or **{metrics['alpha_relative_error']:.2%}**. "
            "The reference value is revealed here for evaluation; the training objective did not use it."
        )
    elif config["problem"] == "supervised":
        st.write(
            "This observation-only model learns temperatures without a physical parameter-estimation procedure, so we report no diffusivity estimate."
        )
    else:
        st.write(
            f"This is a forward solve: diffusivity was fixed at {config['true_alpha']:g} during training."
        )

    show(heat_evolution(grid), "heat_evolution")
    st.caption(
        "Press Play to follow physical time. Each curve comes from the same completed model; playing the animation does not retrain it."
    )
    show(field_comparison(grid), "field_comparison")
    st.caption(
        f"Temperature panels share the 0–1 color scale; the error panel uses its own scale (maximum {metrics['max_absolute_error']:.4g}). Hover to inspect values."
    )

    st.write(
        "Next we replay the model's own predictions during training. The horizontal and vertical "
        "coordinates remain position and physical time; advancing the animation changes the "
        "optimization update. This separates how heat evolves from how the network learns."
    )
    show(training_replay(replay), "training_replay")
    st.caption(
        "Every frame is an actual saved training prediction. Its color scale stays fixed across frames."
    )
    show(loss_and_parameter(history, config["true_alpha"], inverse), "learning_history")

    with st.expander("Sensor agreement, physical checks and experiment details"):
        st.markdown("**Errors against the independent clean temperature field**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Metric": [
                        "Mean absolute error",
                        "Root mean squared error",
                        "Maximum absolute error on the grid",
                        "Relative L2 error (%)",
                    ],
                    "Measured value": [
                        metrics["mae"],
                        metrics["rmse"],
                        metrics["max_absolute_error"],
                        100 * metrics["relative_l2"],
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"Warmed-up inference on {len(grid['points']):,} evaluation coordinates: "
            f"{metrics['inference_seconds'] * 1000:.2f} ms (saved measurement)."
        )
        st.markdown("**Agreement with the noisy training sensors**")
        data = load(run["folder"] / "data.npz", "npz")
        model = load(run["folder"] / "model.pt", "model")
        reconstruction = predict(model, data["observations"]).ravel()
        observed = data["temperatures"].ravel()
        figure = go.Figure(
            go.Scatter(
                x=observed, y=reconstruction, mode="markers", name="Sensors", marker_color=COLORS["PINN"]
            )
        )
        limits = [
            float(min(observed.min(), reconstruction.min())),
            float(max(observed.max(), reconstruction.max())),
        ]
        figure.add_trace(
            go.Scatter(
                x=limits, y=limits, name="Exact agreement", line=dict(color=COLORS["Reference"], dash="dash")
            )
        )
        figure.update_xaxes(title="Observed temperature")
        figure.update_yaxes(title="Reconstructed temperature")
        show(style(figure, "Reconstruction at the sensor locations"), "sensor_agreement")
        st.caption(
            "These sensor coordinates were used in training; this plot illustrates data fit rather than independent field accuracy."
        )
        st.markdown("**Equation and condition checks after training**")
        checks = {
            "Initial-condition MSE": metrics["initial_mse"],
            "Boundary-condition MSE": metrics["boundary_mse"],
        }
        if "pde_residual_mse" in metrics:
            checks["Equation residual MSE at unseen points"] = metrics["pde_residual_mse"]
        st.dataframe(
            pd.DataFrame(checks.items(), columns=["Check", "Value"]), hide_index=True, width="stretch"
        )
        st.json(config)


def comparisons(runs: list[dict]) -> None:
    section("06", "We compare experiments and ask what changed")
    st.write(
        "A single reconstruction shows what is possible for one configuration. Controlled "
        "comparisons help explain why the outcome changes. Select completed trials below; "
        "new experiments are added to this collection automatically."
    )
    if not runs:
        st.info("Completed experiments will appear here.")
        return

    lookup = {str(run["folder"]): run for run in runs}
    paths = list(lookup)
    # Prefer the matched longer pair when it is available.
    paired = [
        path for path in paths if lookup[path]["folder"].name in {"reconstruction-gd", "reconstruction-sgd"}
    ]
    default = paired if len(paired) == 2 else paths[: min(2, len(paths))]
    selected = st.multiselect(
        "Completed trials to compare",
        paths,
        default=default,
        format_func=lambda path: label(lookup[path]),
        key="comparison_selection",
    )
    if not selected:
        st.caption("Select at least one completed trial to inspect measured outcomes.")
        return

    frame = pd.DataFrame(
        [result_row(lookup[path], lookup[path]["folder"], ROOT, "reader_comparison") for path in selected]
    )
    table = frame[
        [
            "strategy",
            "problem",
            "noise",
            "observations",
            "initial_alpha",
            "learning_rate",
            "batch_size",
            "seed",
            "optimizer_steps",
            "convergence_step",
            "convergence_seconds",
            "training_seconds",
            "points_processed",
            "relative_l2",
        ]
    ].copy()
    if "alpha_relative_error" in frame:
        table["alpha_relative_error"] = frame.alpha_relative_error
    table = table.rename(
        columns={
            "strategy": "Method",
            "problem": "Problem",
            "noise": "Noise σ",
            "observations": "Measurements",
            "initial_alpha": "Starting α",
            "learning_rate": "Learning rate",
            "batch_size": "SGD batch/category",
            "seed": "Seed",
            "optimizer_steps": "Updates",
            "convergence_step": "Criterion reached at update",
            "convergence_seconds": "Seconds to criterion",
            "training_seconds": "Training seconds",
            "points_processed": "Points processed",
            "relative_l2": "Relative field error",
            "alpha_relative_error": "Relative α error",
        }
    )
    table["Field error (%)"] = table.pop("Relative field error") * 100
    if "Relative α error" in table:
        table["α error (%)"] = table.pop("Relative α error") * 100
    primary_columns = [
        "Method",
        "Updates",
        "Criterion reached at update",
        "Training seconds",
        "Points processed",
        "Field error (%)",
    ]
    if "α error (%)" in table:
        primary_columns.append("α error (%)")
    st.dataframe(table[primary_columns], hide_index=True, width="stretch")
    with st.expander("Read the compared configurations"):
        st.dataframe(table, hide_index=True, width="stretch")
    st.caption(
        "A missing convergence update means the criterion was not reached, not that it took zero updates. GD always uses every point; the batch-size setting applies only to SGD."
    )

    axis_label = st.radio(
        "Compare progress against",
        ["Gradient updates", "Elapsed time", "Points processed"],
        horizontal=True,
        key="comparison_axis",
    )
    axis = {
        "Gradient updates": "iteration",
        "Elapsed time": "elapsed_seconds",
        "Points processed": "points_processed",
    }[axis_label]
    figure = go.Figure()
    for number, path in enumerate(selected):
        run = lookup[path]
        history = load(run["folder"] / "history.csv", "csv")
        name = f"{run['config']['strategy'].upper()} · σ={run['config']['noise']:g} · N={run['config']['observations']} · seed {run['config']['seed']} · trial {number + 1}"
        figure.add_trace(go.Scatter(x=history[axis], y=history.total, name=name))
    figure.update_xaxes(title=axis_label)
    figure.update_yaxes(title="Full training loss", type="log")
    show(
        style(figure, "Figure 6 · Convergence across completed experiments", height=430),
        "comparison_progress",
    )
    st.caption(
        "Both methods are checked on their full training sets. One GD update and one SGD update "
        "need different amounts of data; the points-processed axis includes optimization and "
        "diagnostic evaluations. Equal point counts still do not imply equal arithmetic cost."
    )

    factors = [
        "problem",
        "strategy",
        "true_alpha",
        "initial_alpha",
        "noise",
        "observations",
        "learning_rate",
        "batch_size",
        "iterations",
        "collocation",
        "boundary",
        "initial",
        "width",
        "depth",
        "precision",
        "eval_every",
        "convergence_loss",
        "convergence_patience",
        "early_stopping",
        "loss_weights",
    ]
    independent = frame.drop_duplicates(subset=factors + ["seed"])
    summary = independent.groupby(factors, dropna=False)[["relative_l2", "training_seconds"]].agg(
        ["mean", "std", "count"]
    )
    summary.columns = ["_".join(column) for column in summary.columns]
    repeated = summary[summary.relative_l2_count > 1]
    if len(repeated):
        st.write(
            "For configurations with independent seeds, we summarize their mean and sample standard deviation."
        )
        st.dataframe(repeated.reset_index(), hide_index=True, width="stretch")
        repeated = repeated.reset_index()
        repeated["label"] = [
            f"{row.strategy.upper()} · σ={row.noise:g} · N={row.observations} · η={row.learning_rate:g} · group {i + 1}"
            for i, row in repeated.iterrows()
        ]
        figure = go.Figure(
            go.Bar(
                x=repeated.label,
                y=repeated.relative_l2_mean,
                error_y=dict(type="data", array=repeated.relative_l2_std),
            )
        )
        figure.update_yaxes(title="Relative field error")
        show(style(figure, "Mean reconstruction error ± seed standard deviation"), "seed_summary")
    else:
        st.caption(
            "Select multiple seeds of the same configuration to estimate variability. One seed does not provide a standard deviation."
        )
    if len(independent) < len(frame):
        st.caption(
            "Repeated submissions with the same settings and seed count once in across-seed summaries."
        )

    # Describe precisely which settings differ; mixed configurations are not a
    # controlled optimizer comparison just because their method names differ.
    changed = [
        factor for factor in factors if factor != "strategy" and frame[factor].nunique(dropna=False) > 1
    ]
    if {"gd", "sgd"}.issubset(set(frame.strategy)):
        if changed:
            st.info(
                "Several settings also vary across these trials: "
                + ", ".join(changed)
                + ". Interpret differences jointly; this selection does not isolate optimizer choice."
            )
        else:
            st.write(
                "These GD and SGD trials share the displayed problem settings and update budget. Matching seeds also matches the generated data and initial network weights."
            )
    st.download_button(
        "Download these experimental results",
        frame.to_csv(index=False),
        "heat_transfer_experiments.csv",
        "text/csv",
    )


def discussion(run: dict | None) -> None:
    section("07", "What can we conclude?")
    if run is not None:
        metrics = run["metrics"]
        st.write(
            f"The selected run reconstructs the temperature field with a relative error of "
            f"{metrics['relative_l2']:.2%}. This is evidence for this particular dataset, model "
            "and training budget. Changing the noise, starting estimate or optimization settings "
            "can change both the reconstruction and the recovered parameter."
        )
        st.write("We also compare with conventional methods to put the neural reconstruction in context.")
        st.dataframe(
            pd.DataFrame(
                {
                    "Method": [
                        "Physics-informed network"
                        if run["config"]["problem"] != "supervised"
                        else "Observation-only network",
                        "Analytical least squares",
                        "Finite differences",
                    ],
                    "Relative field error (%)": [
                        100 * metrics["relative_l2"],
                        100 * run["least_squares"]["relative_l2"],
                        100 * run["finite_difference"]["relative_l2"],
                    ],
                    "Information available": [
                        "Measurements and differential constraints"
                        if run["config"]["problem"] != "supervised"
                        else "Measurements only",
                        "Measurements and the exact analytical expression",
                        "Known true diffusivity and initial/boundary conditions",
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )

    st.write(
        "This deliberately simple problem gives conventional solvers a strong advantage. "
        "Fitting one parameter in a known analytical expression is much easier than learning "
        "an entire field. The reason to investigate physics-informed learning is that more "
        "complicated inverse problems may offer governing equations without a closed-form solution."
    )
    st.write(
        "Our assumptions remain important: the equation and boundary conditions are correct, "
        "noise is independent and Gaussian, and the data are synthetic. A loss threshold is an "
        "operational stopping criterion, not a proof of an accurate physical estimate. Multiple "
        "seeds reveal some variability but do not establish real-world reliability. Each trained "
        "model represents its own experiment rather than arbitrary diffusivities."
    )
    st.markdown(
        "**Reference.** Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). "
        "Physics-informed neural networks: A deep learning framework for solving forward and "
        "inverse problems involving nonlinear partial differential equations. "
        "*Journal of Computational Physics*, 378, 686–707. "
        "[Read the paper](https://doi.org/10.1016/j.jcp.2018.10.045)."
    )


def render() -> None:
    runs = available_runs()
    lookup = {str(run["folder"]): run for run in runs}

    # Apply choices from a just-completed submission before creating widgets.
    pending = st.session_state.pop("pending_selected_run", None)
    if pending in lookup:
        st.session_state["selected_run"] = pending
    comparison_pending = st.session_state.pop("pending_comparison_runs", None)
    if comparison_pending:
        st.session_state["comparison_selection"] = [path for path in comparison_pending if path in lookup]

    st.markdown(
        '<p class="eyebrow">AN INTERACTIVE RESEARCH NOTE · INVERSE HEAT TRANSFER</p>', unsafe_allow_html=True
    )
    st.title("Learning how heat moves")
    st.caption(
        "By **Efe Akpikie** · "
        "[View source on GitHub](https://github.com/efe-akpikie/physics-informed-heat-transfer)"
    )
    st.markdown(
        '<p class="research-question">Can a physics-informed neural network use a few noisy '
        "temperature measurements to predict temperatures throughout a rod and estimate how "
        "quickly heat spreads through it?</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "**Abstract.** We investigate this question with a controlled heat-transfer experiment. "
        "We generate sparse measurements, combine them with the heat equation, and jointly learn "
        "a temperature field and thermal diffusivity. Follow the method below, inspect a completed "
        "reconstruction, or run your own experiment and compare its measured outcome."
    )
    if "completed_message" in st.session_state:
        st.success(st.session_state.pop("completed_message"))
    for failure in st.session_state.get("experiment_failures", []):
        st.error(f"A trial did not complete: {failure}")

    run = None
    if runs:
        selected = st.selectbox(
            "Read a completed experiment",
            list(lookup),
            format_func=lambda path: label(lookup[path]),
            key="selected_run",
        )
        run = lookup[selected]
    else:
        st.caption("Begin with the explanation, then run your first experiment in Section 04.")

    introduction(run)
    measurements(run)
    method(run)
    experiments()
    results(run)
    comparisons(runs)
    discussion(run)
