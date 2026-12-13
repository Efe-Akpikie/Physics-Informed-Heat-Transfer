"""Visual explanations for the research narrative, without training side effects.

Analytical previews and teaching schematics are explicitly distinguished from
saved model results. Playback happens inside Plotly; it never invokes training.
"""

from html import escape

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from .figures import style


INK = "#253348"
RED = "#b84b36"
BLUE = "#2d6d99"
TEAL = "#26776b"
PALE = "#e5dfd4"


def display(figure: go.Figure, key: str, caption: str) -> None:
    """Keep titles and explanatory captions in wrapping document text."""
    st.markdown(f"**{figure.layout.title.text}**")
    figure.update_layout(title_text="")
    st.plotly_chart(figure, use_container_width=True, key=key, config={"displaylogo": False})
    st.caption(caption)


def playback(figure: go.Figure, labels: list[str], duration: int = 450) -> None:
    """Place buttons and a frame slider on separate lines, including on phones."""
    figure.update_layout(
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0,
                y=0,
                xanchor="left",
                yanchor="top",
                pad=dict(t=65),
                buttons=[
                    dict(
                        label="▶ Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=duration, redraw=True),
                                transition=dict(duration=0),
                                fromcurrent=True,
                            ),
                        ],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[
                            [None],
                            dict(
                                frame=dict(duration=0, redraw=False),
                                mode="immediate",
                            ),
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                x=0,
                len=1,
                y=0,
                yanchor="top",
                pad=dict(t=120),
                currentvalue=dict(prefix=""),
                steps=[
                    dict(
                        label=label,
                        method="animate",
                        args=[
                            [str(i)],
                            dict(
                                mode="immediate",
                                frame=dict(duration=0, redraw=True),
                                transition=dict(duration=0),
                            ),
                        ],
                    )
                    for i, label in enumerate(labels)
                ],
            )
        ],
        margin=dict(l=45, r=20, t=55, b=200),
    )


def card(title: str, body: str) -> str:
    return f'<div class="visual-card"><strong>{escape(title)}</strong><span>{body}</span></div>'


def diagram(title: str, content: str, description: str) -> None:
    """Render a responsive, text-based diagram with no external assets or scripts."""
    st.markdown(f"**{title}**")
    st.markdown(
        """<style>
        .visual-diagram { margin:1rem 0; padding:1.1rem; border:1px solid #e5dfd4;
                          border-radius:8px; background:#faf9f6; color:#253348; }
        .visual-row { display:flex; align-items:stretch; justify-content:center; gap:.7rem; }
        .visual-card { flex:1; padding:.85rem; border:1px solid #ddd7cb; border-radius:6px;
                       background:#fffefa; text-align:center; min-width:0; }
        .visual-card strong, .visual-card span { display:block; }
        .visual-card strong { font-size:1rem; margin-bottom:.4rem; }
        .visual-card span { font-size:.9rem; line-height:1.6; }
        .visual-connector { text-align:center; color:#96634b; padding:.6rem 0; font-size:.9rem; }
        .visual-emphasis { border-color:#b84b36; background:#fbf0e9; }
        @media(max-width:650px) { .visual-row { flex-direction:column; } }
        </style>"""
        f'<div class="visual-diagram" role="group" aria-label="{escape(title)}">{content}</div>',
        unsafe_allow_html=True,
    )
    st.caption(description)


def rod_preview(alpha: float) -> None:
    """Preview the question with an analytical rod and illustrative sensor locations."""
    x = np.linspace(0, 1, 121)
    sensors = np.array([0.12, 0.31, 0.5, 0.69, 0.88])
    times = np.linspace(0, 1, 21)

    def traces(t):
        temperatures = np.exp(-alpha * np.pi**2 * t) * np.sin(np.pi * x)
        readings = np.exp(-alpha * np.pi**2 * t) * np.sin(np.pi * sensors)
        return [
            go.Heatmap(
                x=x,
                y=[0],
                z=[temperatures],
                zmin=0,
                zmax=1,
                colorscale="Inferno",
                colorbar=dict(title="u", thickness=12),
                showscale=True,
                hovertemplate="x=%{x:.2f}<br>Temperature=%{z:.3f}<extra></extra>",
            ),
            go.Scatter(
                x=sensors,
                y=np.zeros(5),
                mode="markers",
                marker=dict(size=11, color="white", line=dict(color=INK, width=2)),
                name="Illustrative sensors",
                hovertemplate="x=%{x:.2f}<extra></extra>",
            ),
            go.Scatter(
                x=sensors,
                y=np.full(5, 0.72),
                mode="text",
                text=[f"{u:.2f}" for u in readings],
                textfont=dict(color=INK, size=14),
                hoverinfo="skip",
                showlegend=False,
            ),
        ]

    figure = go.Figure(traces(0))
    figure.frames = [go.Frame(name=str(i), data=traces(t)) for i, t in enumerate(times)]
    style(figure, "Visual guide · A cooling rod, seen through a few sensors", height=420)
    figure.update_xaxes(title="Position along the rod, x", range=[0, 1])
    figure.update_yaxes(visible=False, range=[-0.5, 1], fixedrange=True)
    figure.update_layout(showlegend=False)
    playback(figure, [f"t = {t:.2f}" for t in times])
    display(
        figure,
        "guide_rod",
        f"Analytical preview with α = {alpha:g}; five illustrative sensors, not the saved dataset. "
        "Both ends remain at zero. Color and sensor readings change with physical time. The field between measurements is what we seek to reconstruct.",
    )


def segment_balance() -> None:
    # A physical segment sketch complements the verbal energy-balance cards.
    # The compact viewBox keeps its labels readable at a phone-sized width.
    segment = (
        '<svg viewBox="0 0 420 160" role="img" aria-label="A short rod segment with heat flux through its faces" '
        'style="display:block;width:100%;max-width:700px;margin:auto">'
        '<defs><linearGradient id="segment-warmth"><stop stop-color="#e89462"/>'
        '<stop offset="1" stop-color="#f3e7cb"/></linearGradient>'
        '<marker id="segment-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        '<path d="M 0 0 L 10 5 L 0 10 z" fill="#b84b36"/></marker></defs>'
        '<rect x="20" y="65" width="380" height="40" rx="5" fill="url(#segment-warmth)"/>'
        '<rect x="155" y="55" width="110" height="60" fill="#fffefa" fill-opacity=".5" stroke="#253348" stroke-width="2"/>'
        '<path d="M 75 85 H 151" stroke="#b84b36" stroke-width="3" marker-end="url(#segment-arrow)"/>'
        '<path d="M 269 85 H 345" stroke="#b84b36" stroke-width="3" marker-end="url(#segment-arrow)"/>'
        '<g text-anchor="middle" fill="#253348" font-family="Arial,sans-serif" font-size="17">'
        '<text x="110" y="37">Heat in</text><text x="310" y="37">Heat out</text>'
        '<text x="210" y="90">A</text><text x="155" y="140">X</text>'
        '<text x="265" y="140">X + ΔX</text></g></svg>'
    )
    diagram(
        "Visual guide · Heat entering, heat leaving, energy stored",
        segment
        + '<div class="visual-row">'
        + card("Heat enters →", "Left face at X<br>Aq(X, τ)")
        + card("Short rod segment", "Length ΔX · area A<br>Stored energy changes")
        + card("Heat leaves →", "Right face at X + ΔX<br>Aq(X + ΔX, τ)")
        + '</div><div class="visual-connector">Incoming rate − outgoing rate = rate of energy storage</div>'
        + '<div class="visual-row">'
        + card("Warmer", "Higher temperature")
        + card("Heat flows →", "Along a decreasing temperature profile")
        + card("Cooler", "Lower temperature")
        + "</div>",
        "Schematic of a segment on the right-hand side of the warm center. Positive heat flux points to the right. "
        "If more heat leaves than enters, its stored energy decreases and the segment cools. On the left half of the rod, heat flows in the opposite direction.",
    )


def analytical_mode(alpha: float) -> None:
    x, times = np.linspace(0, 1, 101), np.linspace(0, 1, 21)
    amplitude = np.exp(-alpha * np.pi**2 * times)

    def traces(i):
        return [
            go.Scatter(x=x, y=np.sin(np.pi * x), name="Initial shape", line=dict(color=PALE, dash="dash")),
            go.Scatter(
                x=x, y=amplitude[i] * np.sin(np.pi * x), name="Temperature now", line=dict(color=RED, width=3)
            ),
            go.Scatter(x=times, y=amplitude, name="Amplitude", line=dict(color=BLUE, width=2)),
            go.Scatter(
                x=[times[i]],
                y=[amplitude[i]],
                mode="markers",
                marker=dict(color=RED, size=11),
                showlegend=False,
            ),
        ]

    figure = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.24,
        subplot_titles=["The sine shape shrinks", "Exponential amplitude decay"],
    )
    for trace, row in zip(traces(0), [1, 1, 2, 2]):
        figure.add_trace(trace, row=row, col=1)
    figure.frames = [go.Frame(name=str(i), data=traces(i), traces=[0, 1, 2, 3]) for i in range(len(times))]
    style(figure, "Visual guide · One spatial shape, a changing amplitude", height=650)
    figure.update_xaxes(title="Position, x", range=[0, 1], row=1, col=1)
    figure.update_xaxes(title="Time, t", range=[0, 1], row=2, col=1)
    figure.update_yaxes(title="u(x,t)", range=[0, 1.05], row=1, col=1)
    figure.update_yaxes(title="exp(−απ²t)", range=[0, 1.05], row=2, col=1)
    figure.update_layout(showlegend=False)
    playback(figure, [f"t = {t:.2f}" for t in times])
    display(
        figure,
        "guide_mode",
        f"Exact first-mode solution with α = {alpha:g}. The pale curve is the initial sine profile. "
        "Playing moves the time marker and scales the profile by the same exponential amplitude; the fixed axes make cooling visible.",
    )


def measurement_generation(data: dict, alpha: float) -> None:
    # Use the saved coordinates and saved noise, rather than manufacturing a new
    # dataset when a reader changes a playback frame.
    points = data["observations"]
    clean = np.exp(-alpha * np.pi**2 * points[:, 1]) * np.sin(np.pi * points[:, 0])
    noisy = data["temperatures"].ravel()
    sample = np.arange(min(24, len(points)))
    axis = np.linspace(0, 1, 41)
    field = np.exp(-alpha * np.pi**2 * axis[:, None]) * np.sin(np.pi * axis[None, :])
    labels = ["Clean field", "Sample points", "Add noise"]

    def traces(stage):
        values = clean if stage < 2 else noisy
        return [
            go.Heatmap(x=axis, y=axis, z=field, colorscale="Viridis", zmin=0, zmax=1, showscale=False),
            go.Scatter(
                x=points[:, 0],
                y=points[:, 1],
                mode="markers",
                opacity=int(stage > 0),
                marker=dict(size=7, color="white", line=dict(color=INK, width=1)),
                showlegend=False,
            ),
            go.Scatter(
                x=sample + 1,
                y=clean[sample],
                mode="markers",
                name="Clean",
                opacity=int(stage > 0),
                marker=dict(size=9, symbol="circle-open", color=BLUE),
            ),
            go.Scatter(
                x=sample + 1,
                y=values[sample],
                mode="markers",
                name="Observed",
                opacity=int(stage > 0),
                marker=dict(size=6, color=RED),
            ),
        ]

    figure = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.25,
        subplot_titles=[
            "Sample positions and times",
            "Clean and noisy readings",
        ],
    )
    for trace, row in zip(traces(0), [1, 1, 2, 2]):
        figure.add_trace(trace, row=row, col=1)
    figure.frames = [go.Frame(name=str(i), data=traces(i), traces=[0, 1, 2, 3]) for i in range(3)]
    style(figure, "Visual guide · From a known field to sparse noisy observations", height=690)
    figure.update_xaxes(title="Position, x", range=[0, 1], row=1, col=1)
    figure.update_yaxes(title="Time, t", range=[0, 1], row=1, col=1)
    figure.update_xaxes(title="Observation index (generation order)", row=2, col=1)
    figure.update_yaxes(
        title="Temperature",
        range=[float(min(-0.05, noisy.min() - 0.03)), float(max(1.05, noisy.max() + 0.03))],
        row=2,
        col=1,
    )
    figure.update_layout(legend=dict(y=1.16))
    playback(figure, labels, duration=1200)
    display(
        figure,
        "guide_measurements",
        f"The top panel uses all {len(points)} sensor coordinates from the displayed dataset; "
        f"the bottom follows its first {len(sample)} values. Open blue circles are clean values; red points move to the actual saved noisy values in step 3. "
        "The clean background is shown to explain generation and is withheld from inverse training. With zero noise the markers coincide.",
    )


def diffusivity_branch() -> None:
    diagram(
        "Visual guide · Two learned quantities meet in the heat equation",
        '<div class="visual-row">'
        + card(
            "Temperature branch", "(x, t) → hidden layers → u<sub>θ</sub>(x,t)<br>Learn weights and biases θ"
        )
        + card("Material branch", "Raw scalar ρ → softplus → α &gt; 0<br>Learn ρ, then read α")
        + '</div><div class="visual-connector">↓ Input derivatives of u and the positive coefficient α ↓</div>'
        + '<div class="visual-card visual-emphasis"><strong>Equation residual</strong>'
        "<span>r<sub>f</sub> = u<sub>t</sub> − αu<sub>xx</sub></span></div>",
        "Inverse-model schematic. Diffusivity is separate from the network output. The equation loss links the branches and supplies gradients to both; the other requirements also train the temperature network.",
    )


def loss_map() -> None:
    diagram(
        "Visual guide · Four requirements, one objective",
        '<div class="visual-card visual-emphasis"><strong>Candidate field uθ(x,t), candidate diffusivity α</strong>'
        "<span>Predict temperatures and differentiate the field where needed</span></div>"
        '<div class="visual-connector">↓ Check each requirement on its own point set ↓</div>'
        '<div class="visual-row">'
        + card("Equation", "u<sub>t</sub> − αu<sub>xx</sub><br>Interior points → L<sub>f</sub>")
        + card("Endpoints", "u<sub>θ</sub> − 0<br>Boundary points → L<sub>b</sub>")
        + card("Initial profile", "u<sub>θ</sub>(x,0) − sin(πx)<br>Initial points → L<sub>i</sub>")
        + card("Measurements", "u<sub>θ</sub>(x,t) − y<br>Noisy sensors → L<sub>d</sub>")
        + '</div><div class="visual-connector">Square each residual → take a mean within each category → apply its weight</div>'
        + '<div class="visual-card visual-emphasis"><strong>Total training loss</strong>'
        "<span>L = λ<sub>f</sub>L<sub>f</sub> + λ<sub>b</sub>L<sub>b</sub> + λ<sub>i</sub>L<sub>i</sub> + λ<sub>d</sub>L<sub>d</sub></span></div>",
        "Method schematic for the inverse PINN. Each category has its own mean, so its point count does not silently set its weight. Ablation experiments can disable individual terms using zero weights.",
    )


def training_cycle() -> None:
    labels = ["Predict", "Residuals", "Loss", "Gradients", "Update"]
    nodes = [
        "Current θ and ρ<br>Coordinates and labels stay fixed",
        "Predict uθ; read α = softplus(ρ)",
        "Compute derivatives and four residuals",
        "Square, average, weight → scalar loss L",
        "Backpropagate ∂L/∂θ and ∂L/∂ρ",
        "Update θ and ρ; repeat with a fresh graph",
    ]
    active_nodes = [[0, 1], [2], [3], [0, 1, 2, 3, 4], [5]]

    def annotations(stage):
        result = []
        for i, text in enumerate(nodes):
            result.append(
                dict(
                    x=0.5,
                    y=5 - i,
                    text=text,
                    showarrow=False,
                    font=dict(size=13, color=RED if i in active_nodes[stage] else INK),
                )
            )
            if i < len(nodes) - 1:
                result.append(
                    dict(
                        x=0.5,
                        y=(4.83 if stage == 3 and i < 3 else 4.67) - i,
                        ax=0.5,
                        ay=(4.67 if stage == 3 and i < 3 else 4.83) - i,
                        xref="x",
                        yref="y",
                        axref="x",
                        ayref="y",
                        text="",
                        showarrow=True,
                        arrowhead=2,
                        arrowcolor=TEAL if stage == 3 else "#aaa398",
                    )
                )
        return result

    def shapes(stage):
        return [
            dict(
                type="rect",
                x0=0,
                x1=1,
                y0=4.73 - i,
                y1=5.27 - i,
                line=dict(color=RED if i in active_nodes[stage] else PALE),
                fillcolor="#fbf0e9" if i in active_nodes[stage] else "#faf9f6",
            )
            for i in range(6)
        ]

    figure = go.Figure(go.Scatter(x=[0.5], y=[0], mode="markers", marker_opacity=0, hoverinfo="skip"))
    figure.frames = [
        go.Frame(name=str(i), layout=dict(annotations=annotations(i), shapes=shapes(i))) for i in range(5)
    ]
    style(figure, "Visual guide · One update through the computation graph", height=720)
    figure.update_layout(annotations=annotations(0), shapes=shapes(0), showlegend=False)
    figure.update_xaxes(visible=False, range=[-0.02, 1.02], fixedrange=True)
    figure.update_yaxes(visible=False, range=[-0.4, 5.4], fixedrange=True)
    playback(figure, labels, duration=1000)
    display(
        figure,
        "guide_training",
        "Computation schematic, not a recorded optimization trajectory. Highlighted boxes show the current stage. "
        "Backpropagation carries derivatives from the total loss back to the existing θ and ρ; only the final stage changes their values. "
        "The equation branch includes differentiation through uₜ and uₓₓ. Playback never trains a model.",
    )


def optimizer_sampling() -> None:
    # A small explicit teaching dataset keeps individual selections legible.
    # These point counts are not relabeled as the actual experiment configuration.
    sizes, batch = [10, 18, 8, 8], 4
    names = ["Sensors", "Interior", "Boundary", "Initial"]
    xs = np.concatenate([np.linspace(0.04, 0.96, n) for n in sizes])
    ys = np.concatenate([np.full(n, 3 - i) for i, n in enumerate(sizes)])
    rng = np.random.default_rng(17)
    selections = []
    for _ in range(6):
        selected = np.zeros(sum(sizes), dtype=bool)
        offset = 0
        for n in sizes:
            selected[offset + rng.choice(n, min(batch, n), replace=False)] = True
            offset += n
        selections.append(selected)

    def traces(i):
        return [
            go.Scatter(
                x=xs, y=ys + 5, mode="markers", marker=dict(size=10, color=RED), name="GD: all points"
            ),
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers",
                marker=dict(size=10, color=np.where(selections[i], BLUE, PALE)),
                name="SGD: blue subset",
            ),
        ]

    figure = go.Figure(traces(0))
    figure.frames = [go.Frame(name=str(i), data=traces(i)) for i in range(6)]
    style(figure, "Visual guide · Which points contribute to one update?", height=580)
    figure.update_xaxes(visible=False, range=[0, 1], fixedrange=True)
    figure.update_yaxes(
        tickvals=list(range(3, -1, -1)) + list(range(8, 4, -1)),
        ticktext=[f"SGD · {n}" for n in names] + [f"GD · {n}" for n in names],
        range=[-0.7, 8.7],
        fixedrange=True,
    )
    figure.update_layout(showlegend=False, margin=dict(l=115))
    playback(figure, [f"Sample {i + 1}" for i in range(6)], duration=700)
    figure.update_layout(margin=dict(l=115))
    display(
        figure,
        "guide_sampling",
        "Illustrative dataset: 10 sensor, 18 interior, 8 boundary and 8 initial points. "
        "GD uses all 44 points each time. SGD selects 4 per category (16 total); blue points participate and pale points wait. "
        "Samples are drawn without replacement within each category and refreshed between updates. This explains selection, not measured convergence.",
    )


def convergence_counter() -> None:
    # Include a failed check after an initial pass to make the reset visible.
    losses = np.array([0.20, 0.13, 0.09, 0.12, 0.08, 0.07, 0.06])
    threshold, patience = 0.1, 3
    counts = []
    count = 0
    for loss in losses:
        count = count + 1 if loss <= threshold else 0
        counts.append(count)

    def traces(i):
        return [
            go.Scatter(
                x=np.arange(i + 1),
                y=losses[: i + 1],
                mode="lines+markers",
                line=dict(color=INK),
                marker=dict(size=10, color=[TEAL if v <= threshold else RED for v in losses[: i + 1]]),
            ),
        ]

    def status(i):
        return [
            dict(
                x=0,
                y=1.2,
                xref="paper",
                yref="paper",
                xanchor="left",
                showarrow=False,
                text=f"Passing checks: {counts[i]} / {patience}"
                + (" · Confirmed" if counts[i] >= patience else ""),
                font=dict(size=15, color=TEAL if counts[i] >= patience else INK),
            )
        ]

    figure = go.Figure(traces(0))
    figure.frames = [
        go.Frame(name=str(i), data=traces(i), layout=dict(annotations=status(i))) for i in range(len(losses))
    ]
    style(figure, "Visual guide · Why one low loss is not enough", height=500)
    figure.add_hline(y=threshold, line_dash="dash", line_color=BLUE)
    figure.update_layout(annotations=status(0), showlegend=False)
    figure.update_xaxes(title="Full-objective check index", range=[-0.15, 6.15], dtick=1)
    figure.update_yaxes(title="Illustrative full loss", range=[0, 0.23])
    playback(figure, [f"Check {i}" for i in range(len(losses))], duration=900)
    display(
        figure,
        "guide_convergence",
        "Teaching example with threshold 0.10 (dashed line) and patience 3; these are not the selected run's losses or settings. "
        "Check 2 passes, check 3 resets the counter, and checks 4–6 confirm the criterion. Green points pass; rust points fail. "
        "The first frame already shows the threshold; play or scrub to inspect the counter.",
    )


def evaluation_split() -> None:
    diagram(
        "Visual guide · Learning first, independent assessment afterward",
        '<div class="visual-row">'
        + card(
            "Available during inverse training",
            "Sparse noisy sensor labels<br>Heat equation and initial/end conditions<br>Full training loss for stopping",
        )
        + card(
            "Withheld for assessment",
            "Clean 101 × 101 reference labels<br>Known synthetic diffusivity α<sub>true</sub><br>Not used to update or stop",
        )
        + '</div><div class="visual-connector">Training ends → freeze the final θ and ρ → evaluate</div>'
        + '<div class="visual-row">'
        + card(
            "Temperature recovery",
            "Predict on the evaluation grid<br>Compare with clean reference<br>MAE · RMSE · relative L2 · maximum error",
        )
        + card(
            "Material recovery",
            "Read α̂ = softplus(ρ)<br>Compare with α<sub>true</sub><br>Absolute and relative errors",
        )
        + "</div>",
        "Assessment schematic for the inverse experiment. The evaluation coordinates cover the same space–time domain, but their clean labels are not training targets. "
        "Fresh residual and condition checks assess physical agreement separately. No evaluation result updates the completed model.",
    )
