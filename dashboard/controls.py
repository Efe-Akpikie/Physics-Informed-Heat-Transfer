"""Explicit experiment controls embedded in the paper's methods section."""

from dataclasses import replace
import uuid

import pandas as pd
import streamlit as st

from experiments.common import plan, result_row, run_signature
from src.config import Config
from src.evaluate import run_and_save
from .artifacts import ROOT


STUDY_NAMES = {
    "One reconstruction": "single",
    "Measurement noise": "noise_sensitivity",
    "Number of measurements": "data_efficiency",
    "Starting diffusivity estimate": "initialization_sensitivity",
    "GD versus SGD": "optimizer_comparison",
    "Learning rate": "learning_rate",
    "SGD mini-batch size": "batch_size",
    "Physics versus measurements alone": "supervised_comparison",
    "Different true diffusivities": "diffusivity_recovery",
}


def experiment_controls() -> None:
    """Run only after form submission; ordinary rerenders never train."""
    study_title = st.selectbox("What would you like to investigate?", list(STUDY_NAMES), key="study")
    study = STUDY_NAMES[study_title]

    with st.form("experiment", border=True):
        st.markdown("**Measurements and starting assumptions**")
        left, right, third = st.columns(3)
        with left:
            true_alpha = st.number_input("True diffusivity (data generation)", 0.02, 0.30, 0.10, 0.01)
            observations = st.select_slider("Number of measurements", [10, 25, 50, 100], value=50)
        with right:
            noise = st.select_slider("Measurement noise, σ", [0.0, 0.01, 0.05, 0.10], value=0.01)
            initial_alpha = st.number_input("Starting diffusivity estimate", 0.01, 1.0, 0.50, 0.01)
        with third:
            strategy = st.selectbox(
                "Optimizer",
                ["GD", "SGD"],
                index=1 if study == "batch_size" else 0,
                disabled=study in {"optimizer_comparison", "batch_size"},
            )
            iterations = st.number_input("Maximum gradient updates", 100, 12000, 6000, 100)

        st.markdown("**Training choices**")
        left, right, third = st.columns(3)
        with left:
            learning_rate = st.number_input("Learning rate, η", 0.0001, 0.10, 0.01, 0.001, format="%.4f")
            batch_size = st.select_slider("SGD points per category", [8, 16, 32, 64, 128], value=32)
        with right:
            threshold = st.selectbox(
                "Convergence loss threshold",
                [0.01, 0.001, 0.0001],
                index=1,
                format_func=lambda value: f"{value:g}",
            )
            repetitions = st.select_slider("Independent seeds", [1, 2, 3], value=1)
        with third:
            seed = st.number_input("First random seed", 0, 100000, 42)
            early_stopping = st.checkbox("Stop after the convergence criterion is met", value=False)

        values = None
        if study == "noise_sensitivity":
            values = st.multiselect(
                "Noise levels to compare", [0.0, 0.01, 0.05, 0.10], default=[0.0, 0.01, 0.05]
            )
        elif study == "data_efficiency":
            values = st.multiselect("Measurement counts to compare", [10, 25, 50, 100], default=[10, 50, 100])
        elif study == "initialization_sensitivity":
            values = st.multiselect(
                "Starting estimates to compare", [0.05, 0.10, 0.20, 0.50, 0.80], default=[0.05, 0.20, 0.50]
            )
        elif study == "learning_rate":
            values = st.multiselect(
                "Learning rates to compare", [0.001, 0.005, 0.01, 0.02, 0.05], default=[0.005, 0.02]
            )
        elif study == "batch_size":
            values = st.multiselect("Mini-batch sizes to compare", [8, 16, 32, 64, 128], default=[16, 64])
        elif study == "diffusivity_recovery":
            values = st.multiselect(
                "True diffusivities to compare", [0.05, 0.10, 0.20], default=[0.05, 0.10, 0.20]
            )

        if study == "optimizer_comparison":
            st.caption(
                "This study runs both GD and SGD with matched data, initial weights and training settings."
            )
        elif study == "batch_size":
            st.caption("This study uses SGD for every selected mini-batch size.")

        st.caption(
            "Each selected setting is run once for each independent seed, using the chosen update budget."
        )
        st.caption(
            "Convergence means the full training loss stays below the threshold at three consecutive "
            "checks, 100 updates apart. True diffusivity is withheld from inverse training. "
            "Multiple trials run sequentially and may take several minutes; completed runs remain available."
        )
        submitted = st.form_submit_button("Run experiment", type="primary")

    if not submitted:
        return

    try:
        base = Config(
            true_alpha=true_alpha,
            initial_alpha=initial_alpha,
            observations=int(observations),
            noise=noise,
            strategy=strategy.lower(),
            iterations=int(iterations),
            learning_rate=learning_rate,
            batch_size=int(batch_size),
            seed=int(seed),
            convergence_loss=threshold,
            early_stopping=early_stopping,
        )
        if study == "batch_size":
            base = replace(base, strategy="sgd")
        trials = plan(study, base, list(range(int(seed), int(seed) + repetitions)), values)
    except ValueError as error:
        st.error(str(error))
        return

    # Every explicit submission gets its own directory, retaining earlier work.
    study_folder = ROOT / "interactive" / uuid.uuid4().hex[:12]
    progress_bar = st.progress(0.0)
    status = st.empty()
    rows, completed, failures = [], [], []

    for number, config in enumerate(trials):

        def report_progress(row, number=number, config=config):
            progress_bar.progress((number + row["iteration"] / config.iterations) / len(trials))
            parameter_status = f" · estimated α {row['alpha']:.4f}" if config.problem == "inverse" else ""
            status.caption(
                f"Trial {number + 1}/{len(trials)} · {config.strategy.upper()} · "
                f"update {row['iteration']:,}/{config.iterations:,} · "
                f"full loss {row['total']:.4g}{parameter_status}"
            )

        folder = study_folder / run_signature(config)
        try:
            report = run_and_save(config, folder, verbose=False, progress=report_progress)
            rows.append(result_row(report, folder, ROOT, study))
            completed.append(str(folder))
            pd.DataFrame(rows).to_csv(study_folder / "comparison.csv", index=False)
        except (FloatingPointError, ValueError, RuntimeError, OSError) as error:
            failures.append(f"{config.strategy.upper()}, seed {config.seed}: {error}")

    progress_bar.progress(1.0)
    status.empty()
    if completed:
        st.session_state["pending_selected_run"] = completed[-1]
        st.session_state["pending_comparison_runs"] = completed
        st.session_state["completed_message"] = (
            f"Completed {len(completed)} of {len(trials)} trials. Results are saved below."
        )
    st.session_state["experiment_failures"] = failures
    st.rerun()
