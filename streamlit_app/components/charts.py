"""Plotly charts used across the dashboard."""

import csv

import plotly.graph_objects as go

from components.storage import ROOT
from components.theme import CLASS_COLORS, P
from components.ui import class_color
from src.utils.config import CLASS_NAMES


# Common look shared by all charts
def base_layout(height=300):
    return dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            color=P["muted"],
            family="IBM Plex Sans, sans-serif",
            size=12,
        ),
        margin=dict(l=10, r=20, t=25, b=15),
        hoverlabel=dict(
            bgcolor=P["surface2"],
            bordercolor=P["border"],
            font=dict(color=P["text"]),
        ),
    )


CHART_CFG = {"displayModeBar": False}

AXIS = dict(
    gridcolor=P["border"],
    zeroline=False,
    linecolor=P["border"],
    tickfont=dict(color=P["muted"]),
)


# Horizontal bars for the four class scores
def chart_scores(scores):
    colors = [class_color(i) for i in range(len(scores))]

    fig = go.Figure(
        go.Bar(
            x=scores * 100,
            y=CLASS_NAMES,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{score * 100:.2f}%" for score in scores],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=("%{y}: %{x:.2f}%<extra></extra>"),
        )
    )

    fig.update_layout(
        **base_layout(290),
        showlegend=False,
        xaxis=dict(
            range=[0, 108],
            ticksuffix="%",
            **AXIS,
        ),
        yaxis=dict(
            autorange="reversed",
            showgrid=False,
            tickfont=dict(color=P["text"]),
        ),
    )

    return fig


# Donut chart with a label in the middle
def chart_donut(labels, values, colors, center, height=300):
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.56,
            sort=False,
            textinfo="percent",
            textposition="inside",
            insidetextorientation="horizontal",
            textfont=dict(color="#0B0C0E", size=12),
            marker=dict(colors=colors, line=dict(color=P["bg"], width=3)),
            hovertemplate="%{label}: %{percent}<extra></extra>",
        )
    )
    fig.update_layout(
        **base_layout(height),
        uniformtext=dict(minsize=9, mode="hide"),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.05),
        annotations=[
            dict(
                text=f"<b>{center}</b>",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=21, color=P["text"]),
            )
        ],
    )
    return fig


# Precision, recall and F1 from the test set
def chart_class_metrics():
    data = {
        "Precision": [89.5, 85.1, 80.2, 96.4],
        "Recall": [90.5, 65.3, 98.9, 93.1],
        "F1 score": [90.0, 73.9, 88.6, 94.7],
    }
    fig = go.Figure(
        [
            go.Bar(name=n, x=CLASS_NAMES, y=v, marker_color=c)
            for (n, v), c in zip(data.items(), [P["accent"], P["warn"], "#C18CF0"])
        ]
    )
    fig.update_layout(
        **base_layout(300),
        barmode="group",
        yaxis=dict(range=[0, 105], ticksuffix="%", **AXIS),
        legend=dict(orientation="h", y=1.15),
    )
    return fig


# Training curves read from the CSV logs
def chart_training(files, column, title):
    """Plot a metric across epochs from the saved training logs."""
    fig = go.Figure()
    for (name, paths), color in zip(files.items(), [P["faint"], P["accent"]]):
        values = []
        for path in paths:
            with (ROOT / "docs/results" / path).open() as handle:
                values += [float(row[column]) for row in csv.DictReader(handle)]
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(values) + 1)),
                y=values,
                name=name,
                line=dict(color=color, width=2.5),
            )
        )
    fig.update_layout(
        **base_layout(300),
        xaxis=dict(title="Epoch", showgrid=False),
        yaxis=dict(title=title, **AXIS),
        legend=dict(orientation="h", y=1.15),
    )
    return fig


TRAINING_LOGS = {
    "Baseline CNN": ["baseline_history.csv"],
    "EfficientNetB0": ["efficientnet_history.csv", "efficientnet_finetune_history.csv"],
}


# How many times each class was predicted
def chart_session_counts(history):
    counts = [sum(1 for item in history if item["Prediction"] == name) for name in CLASS_NAMES]

    fig = go.Figure(
        go.Bar(
            x=CLASS_NAMES,
            y=counts,
            marker_color=CLASS_COLORS,
            text=counts,
            textposition="outside",
            cliponaxis=False,
        )
    )

    fig.update_layout(
        **base_layout(270),
        showlegend=False,
        xaxis=dict(showgrid=False),
        yaxis=dict(
            rangemode="tozero",
            dtick=1,
            **AXIS,
        ),
    )

    return fig


# Top score of each analysis, oldest first
def chart_session_trend(history):
    ordered = list(reversed(history))

    xs = list(range(1, len(ordered) + 1))

    ys = [float(item["Top score"].rstrip("%")) for item in ordered]

    fig = go.Figure(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines+markers",
            line=dict(
                color=P["accent"],
                width=3,
            ),
            marker=dict(
                size=9,
                color=P["accent2"],
            ),
            customdata=[item["Prediction"] for item in ordered],
            hovertemplate=("Analysis %{x}<br>" "%{customdata}: %{y:.2f}%" "<extra></extra>"),
        )
    )

    fig.update_layout(
        **base_layout(270),
        xaxis=dict(
            title="Analysis number",
            dtick=1,
            showgrid=False,
        ),
        yaxis=dict(
            range=[0, 105],
            ticksuffix="%",
            **AXIS,
        ),
    )

    return fig
