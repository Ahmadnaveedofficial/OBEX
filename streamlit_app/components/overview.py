"""Overview page."""

import plotly.graph_objects as go
import streamlit as st

from components import content
from components.charts import AXIS, CHART_CFG, base_layout, chart_class_metrics, chart_donut
from components.theme import CLASS_COLORS, RECALL, P
from components.ui import metric_card, page_header, panel_title
from src.utils.config import CLASS_NAMES


# Home page of the dashboard
def render():
    """Metrics, charts and short explanations."""
    page_header(
        "",
        "Brain MRI classification you can inspect",
        "OBEX sorts a brain MRI image into one of four dataset categories "
        "and shows which regions influenced the result.",
    )

    # Four headline numbers
    for col, card in zip(
        st.columns(4, gap="medium"),
        [
            ("Test accuracy", "87.60%", "982 of 1,121 held-out images"),
            ("Validation accuracy", "88.22%", "Best epoch"),
            ("Unique images", "7,470", "After exact duplicate removal"),
            ("Model", "EfficientNetB0", "Transfer learning"),
        ],
    ):
        with col:
            metric_card(*card)

    # Recall chart and test set split
    left, right = st.columns([1.5, 1], gap="medium")
    with left, st.container(border=True):
        panel_title("Recall by class", "Share of each class found on the test set.")
        fig = go.Figure(
            go.Bar(
                x=RECALL,
                y=CLASS_NAMES,
                orientation="h",
                marker_color=CLASS_COLORS,
                text=[f"{v}%" for v in RECALL],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.update_layout(
            **base_layout(300),
            xaxis=dict(range=[0, 112], ticksuffix="%", **AXIS),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig, width="stretch", config=CHART_CFG)
    with right, st.container(border=True):
        panel_title("Test images by class", "1,121 images held back from training.")
        st.plotly_chart(
            chart_donut(CLASS_NAMES, [349, 245, 267, 260], CLASS_COLORS, "1,121"),
            width="stretch",
            config=CHART_CFG,
        )

    left, right = st.columns([1.5, 1], gap="medium")
    with left, st.container(border=True):
        panel_title("Precision, recall and F1", "Test-set performance for each class.")
        st.plotly_chart(chart_class_metrics(), width="stretch", config=CHART_CFG)
    with right, st.container(border=True):
        panel_title("Model comparison", "Best validation accuracy of each model.")
        fig = go.Figure(
            go.Bar(
                x=["Baseline CNN", "EfficientNetB0"],
                y=[71.19, 88.22],
                width=0.5,
                marker_color=[P["faint"], P["accent"]],
                text=["71.19%", "88.22%"],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.update_layout(**base_layout(300), yaxis=dict(range=[0, 100], ticksuffix="%", **AXIS))
        st.plotly_chart(fig, width="stretch", config=CHART_CFG)

    # Plain explanation of the classes
    st.markdown("#### The four categories")
    st.markdown(content.CATEGORIES_MD)

    st.markdown("#### How it works")
    st.markdown(content.HOW_IT_WORKS_MD)
