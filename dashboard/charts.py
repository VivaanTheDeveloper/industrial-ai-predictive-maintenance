"""Plotly figures. Every colour comes with a label, so nothing depends on colour alone."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
DEFECT_COLOURS = {"BPFI": BLUE, "BPFO": ORANGE, "2xBSF": AQUA}
STATE_COLOURS = {"normal": "#0aac23", "watch": "#fbb315", "alarm": "#dc3c3d"}
BLUES = [[0, "#ffffff"], [0.25, "#84b9f3"], [0.5, BLUE], [1, "#0e3d7e"]]
DASH = "6px,4px"


def _figure(x_title: str, y_title: str, height: int = 320) -> go.Figure:
    figure = go.Figure()
    axis = {
        "gridcolor": GRID,
        "linecolor": AXIS,
        "zeroline": False,
        "tickfont": {"color": MUTED},
        "title_font": {"color": MUTED},
    }
    figure.update_layout(
        height=height,
        margin={"l": 64, "r": 16, "t": 30, "b": 48},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"family": "system-ui, 'Segoe UI', sans-serif", "color": INK, "size": 13},
        hoverlabel={"bgcolor": "#ffffff", "font": {"color": INK}},
        showlegend=False,
    )
    figure.update_xaxes(**axis, title_text=x_title, showgrid=False)
    figure.update_yaxes(**axis, title_text=y_title)
    return figure


def line(x: np.ndarray, y: np.ndarray, x_title: str, y_title: str, hover: str) -> go.Figure:
    """One line with a crosshair. ``hover`` is a Plotly template for one point."""
    figure = _figure(x_title, y_title)
    figure.add_scatter(
        x=x,
        y=y,
        mode="lines",
        line={"color": BLUE, "width": 1.5},
        hovertemplate=f"{hover}<extra></extra>",
    )
    figure.update_layout(hovermode="x")
    figure.update_xaxes(showspikes=True, spikecolor=AXIS, spikethickness=1, spikedash="solid")
    return figure


def envelope(
    freqs: np.ndarray, relative: np.ndarray, markers: dict[str, float], harmonics: int
) -> go.Figure:
    """Envelope spectrum with the chosen defect frequencies marked."""
    figure = line(
        freqs, relative, "Frequency (Hz)", "Times the background", "%{x:.1f} Hz: %{y:.1f}x"
    )
    figure.update_traces(line={"color": INK, "width": 1.5})
    top = float(relative.max())
    # One label row per defect, so neighbours such as 3 x BPFO and 2 x BPFI do not collide.
    for row, (name, base) in enumerate(markers.items()):
        colour, height = DEFECT_COLOURS[name], top * (1.08 + 0.1 * row)
        for harmonic in range(1, harmonics + 1):
            x = base * harmonic
            label = name if harmonic == 1 else f"{harmonic} x {name}"
            figure.add_scatter(
                x=[x, x],
                y=[0, height],
                mode="lines",
                line={"color": colour, "width": 1.5, "dash": DASH},
                hoverinfo="skip",
            )
            figure.add_scatter(
                x=[x],
                y=[height],
                mode="markers+text",
                marker={"color": colour, "size": 8},
                text=[label],
                textposition="middle right",
                textfont={"color": INK, "size": 12},
                hovertemplate=f"{label}: {x:.1f} Hz<extra></extra>",
            )
    figure.update_layout(height=420)
    figure.update_xaxes(range=[0, float(freqs.max()) * 1.04])
    figure.update_yaxes(range=[0, top * 1.35])
    return figure


def _state_stretches(windows: list[dict], window_s: float) -> list[tuple[str, float, float]]:
    """Merge neighbouring windows with the same state into (state, start, end)."""
    stretches: list[tuple[str, float, float]] = []
    for window in windows:
        state, start, end = window["state"], window["start_s"], window["start_s"] + window_s
        if stretches and stretches[-1][0] == state:
            start = stretches.pop()[1]
        stretches.append((state, start, end))
    return stretches


def timeline(windows: list[dict], total_s: float, window_s: float, alerts: dict) -> go.Figure:
    """Fault probability over time, with the alert state as a strip above it."""
    figure = _figure("Time (s)", "Fault probability", 360)
    for level, name in ((alerts["watch_at"], "Watch"), (alerts["alarm_at"], "Alarm")):
        figure.add_hline(
            y=level,
            line={"color": MUTED, "width": 1.5, "dash": DASH},
            annotation={"text": f"{name} level {level:g}", "font": {"color": MUTED, "size": 12}},
            annotation_position="top left",
        )
    for state, start, end in _state_stretches(windows, window_s):
        figure.add_shape(
            type="rect",
            x0=start,
            x1=end,
            y0=1.1,
            y1=1.17,
            fillcolor=STATE_COLOURS[state],
            line={"color": "#ffffff", "width": 2},
        )
        if end - start >= total_s / 12:  # shorter stretches are named in the table and on hover
            figure.add_annotation(
                x=start,
                y=1.18,
                text=state.capitalize(),
                showarrow=False,
                xanchor="left",
                yanchor="bottom",
                font={"size": 12, "color": INK},
            )
    figure.add_scatter(
        # A window is judged once it is complete.
        x=[w["start_s"] + window_s for w in windows],
        y=[w["p_fault"] for w in windows],
        mode="lines+markers",
        line={"color": BLUE, "width": 2},
        marker={"size": 8, "color": BLUE, "line": {"color": "#ffffff", "width": 1.5}},
        customdata=[[w["state"], w["predicted"].replace("_", " ")] for w in windows],
        hovertemplate=(
            "%{x:.1f} s<br>Fault probability %{y:.3f}<br>State: %{customdata[0]}"
            "<br>Window looks like: %{customdata[1]}<extra></extra>"
        ),
    )
    figure.update_xaxes(range=[0, total_s * 1.01])
    figure.update_yaxes(range=[-0.05, 1.32], tickvals=[0, 0.25, 0.5, 0.75, 1])
    return figure


def confusion(counts: pd.DataFrame) -> go.Figure:
    """Window counts, shaded by share of the true class."""
    share = counts.div(counts.sum(axis=1), axis=0).to_numpy()
    names = [name.replace("_", " ").capitalize() for name in counts.columns]
    text = [
        [f"{count}<br>{part:.1%}" for count, part in zip(*row, strict=True)]
        for row in zip(counts.to_numpy(), share, strict=True)
    ]
    figure = _figure("Predicted", "Actual", 400)
    figure.add_heatmap(
        z=share,
        x=names,
        y=names,
        zmin=0,
        zmax=1,
        colorscale=BLUES,
        showscale=False,
        text=text,
        texttemplate="%{text}",
        xgap=2,
        ygap=2,
        hovertemplate="Actual %{y}, predicted %{x}<br>%{text}<extra></extra>",
    )
    figure.update_layout(margin={"l": 110})
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return figure


def model_scores(table: pd.DataFrame) -> go.Figure:
    """Two scores for each model: one bar per column of ``table``."""
    figure = _figure("", "Macro-F1", 340)
    for column, colour in zip(table.columns, (BLUE, ORANGE), strict=True):
        figure.add_bar(
            name=column,
            x=table.index,
            y=table[column],
            marker={"color": colour, "cornerradius": 4},
            text=[f"{value:.3f}" for value in table[column]],
            textposition="outside",
            textfont={"color": INK},
            hovertemplate=f"%{{x}}<br>{column}: %{{y:.3f}}<extra></extra>",
        )
    figure.update_layout(
        showlegend=True,
        barmode="group",
        bargap=0.7,
        bargroupgap=0.08,
        legend={"orientation": "h", "y": 1.15, "x": 0, "font": {"color": MUTED}},
    )
    figure.update_yaxes(range=[0, 1.12], tickvals=[0, 0.25, 0.5, 0.75, 1])
    return figure
