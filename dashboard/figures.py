"""Figures that explain the experiment using measured fields and histories."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


COLORS = {
    "Reference": "#64748b",
    "PINN": "#b84b36",
    "Finite differences": "#26776b",
    "GD": "#b84b36",
    "SGD": "#2d6d99",
}


def style(figure: go.Figure, title: str, height: int = 380) -> go.Figure:
    figure.update_layout(
        title=dict(text=title, font=dict(size=17)),
        font=dict(family="Arial, sans-serif", size=13, color="#253348"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#faf9f6",
        margin=dict(l=35, r=20, t=55, b=45),
        legend=dict(orientation="h", y=1.12, x=0),
        height=height,
    )
    figure.update_xaxes(showgrid=True, gridcolor="#e8e6e1", zeroline=False)
    figure.update_yaxes(showgrid=True, gridcolor="#e8e6e1", zeroline=False)
    return figure


def animation_controls(figure: go.Figure, labels: list[str], duration: int = 180) -> None:
    """Let the reader play, pause or inspect a particular recorded frame."""
    figure.update_layout(
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0,
                y=-0.18,
                buttons=[
                    dict(
                        label="▶ Play",
                        method="animate",
                        args=[
                            None,
                            {
                                "frame": {"duration": duration, "redraw": True},
                                "transition": {"duration": 0},
                                "fromcurrent": True,
                            },
                        ],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                            },
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                x=0.24,
                len=0.76,
                y=-0.13,
                currentvalue=dict(prefix=""),
                steps=[
                    dict(
                        label=label,
                        method="animate",
                        args=[
                            [str(index)],
                            {
                                "mode": "immediate",
                                "frame": {"duration": 0, "redraw": True},
                                "transition": {"duration": 0},
                            },
                        ],
                    )
                    for index, label in enumerate(labels)
                ],
            )
        ],
        margin=dict(b=110),
    )


def heat_evolution(grid: dict) -> go.Figure:
    """Animate physical time while holding the learned model fixed."""
    x, times = grid["x"], grid["t"]
    fields = {
        "Reference": grid["exact"].reshape(len(times), len(x)),
        "PINN": grid["prediction"].reshape(len(times), len(x)),
        "Finite differences": grid["finite_difference"].reshape(len(times), len(x)),
    }
    indices = np.unique(np.linspace(0, len(times) - 1, 31, dtype=int))

    def traces(index):
        return [
            go.Scatter(
                x=x,
                y=field[index],
                name=name,
                mode="lines",
                line=dict(color=COLORS[name], width=2.5, dash="dash" if name == "Reference" else "solid"),
            )
            for name, field in fields.items()
        ]

    figure = go.Figure(data=traces(indices[0]))
    figure.frames = [go.Frame(name=str(number), data=traces(index)) for number, index in enumerate(indices)]
    style(figure, "Figure 2 · How the rod cools over time", height=450)
    figure.update_xaxes(title="Position along the rod, x", range=[0, 1])
    lower = min(-0.03, float(np.min(fields["PINN"])))
    upper = max(1.04, float(np.max(fields["PINN"])))
    figure.update_yaxes(title="Temperature, u", range=[lower, upper])
    animation_controls(figure, [f"t = {times[index]:.2f}" for index in indices])
    return figure


def training_replay(replay: dict) -> go.Figure:
    """Replay actual saved predictions across optimization updates."""
    minimum, maximum = float(replay["fields"].min()), float(replay["fields"].max())

    def trace(index):
        return go.Heatmap(
            x=replay["x"],
            y=replay["t"],
            z=replay["fields"][index],
            zmin=min(0, minimum),
            zmax=max(1, maximum),
            colorscale="Viridis",
            colorbar=dict(title="u"),
        )

    figure = go.Figure(trace(0))
    figure.frames = [
        go.Frame(name=str(index), data=[trace(index)]) for index in range(len(replay["iterations"]))
    ]
    style(figure, "Figure 4 · A temperature field taking shape", height=470)
    figure.update_xaxes(title="Position, x")
    figure.update_yaxes(title="Physical time, t")
    animation_controls(figure, [f"Update {step}" for step in replay["iterations"]], duration=260)
    return figure


def field_comparison(grid: dict) -> go.Figure:
    figure = make_subplots(
        rows=3,
        cols=1,
        subplot_titles=["Reference", "Reconstruction", "Absolute error"],
        vertical_spacing=0.12,
    )
    shape = (len(grid["t"]), len(grid["x"]))
    for column, key in enumerate(["exact", "prediction", "error"], start=1):
        field = abs(grid["prediction"] - grid["exact"]) if key == "error" else grid[key]
        options = (
            {"colorscale": "Magma"} if key == "error" else {"colorscale": "Viridis", "zmin": 0, "zmax": 1}
        )
        figure.add_trace(
            go.Heatmap(
                x=grid["x"],
                y=grid["t"],
                z=field.reshape(shape),
                showscale=False,
                **options,
                hovertemplate="x=%{x:.2f}<br>t=%{y:.2f}<br>value=%{z:.4f}<extra></extra>",
            ),
            row=column,
            col=1,
        )
        figure.update_xaxes(title="Position, x", row=column, col=1)
        figure.update_yaxes(title="Time, t", row=column, col=1)
    return style(figure, "Figure 3 · Reconstructing the unseen temperature field", height=850)


def sensors(data: dict) -> go.Figure:
    figure = go.Figure(
        go.Scatter(
            x=data["observations"][:, 0],
            y=data["observations"][:, 1],
            mode="markers",
            marker=dict(
                size=8,
                color=data["temperatures"].ravel(),
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Observed u"),
                line=dict(width=0.5, color="white"),
            ),
            customdata=data["temperatures"],
            hovertemplate="x=%{x:.3f}<br>t=%{y:.3f}<br>observed u=%{customdata[0]:.3f}<extra></extra>",
        )
    )
    figure.update_xaxes(title="Position, x", range=[0, 1])
    figure.update_yaxes(title="Time, t", range=[0, 1])
    return style(figure, "Figure 1 · A few measurements in space and time", height=350)


def loss_and_parameter(history, true_alpha: float, inverse: bool) -> go.Figure:
    figure = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=["Full training objective", "Diffusivity estimate"],
        vertical_spacing=0.20,
    )
    for key, name in [
        ("total", "Total"),
        ("pde", "Equation"),
        ("data", "Measurements"),
        ("bc", "Boundary"),
        ("ic", "Initial"),
    ]:
        figure.add_trace(go.Scatter(x=history.iteration, y=history[key], name=name), row=1, col=1)
    if inverse:
        figure.add_trace(
            go.Scatter(x=history.iteration, y=history.alpha, name="Estimated α", line_color=COLORS["PINN"]),
            row=2,
            col=1,
        )
        figure.add_hline(y=true_alpha, line_dash="dash", line_color=COLORS["Reference"], row=2, col=1)
    else:
        figure.add_annotation(
            text="No diffusivity is being estimated<br>in this experiment",
            x=0.5,
            y=0.15,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
    figure.update_yaxes(type="log", title="Mean squared loss", row=1, col=1)
    figure.update_yaxes(title="α", row=2, col=1)
    figure.update_xaxes(title="Gradient updates")
    style(figure, "Figure 5 · Learning from the equation and the measurements", height=710)
    figure.update_layout(legend=dict(y=-0.20, x=0), margin=dict(b=145))
    return figure
