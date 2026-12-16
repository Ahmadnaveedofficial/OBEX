"""About & Limitations page."""

import streamlit as st

from components import content
from components.charts import CHART_CFG, TRAINING_LOGS, chart_donut, chart_training
from components.storage import ROOT
from components.theme import P
from components.ui import page_header, panel_title


# Project story, data, training, results and limits
def render():
    """About page with its tabs and footer."""
    page_header(
        "",
        "About OBEX",
        "An obex is a small landmark at the base of the brainstem. This project takes its name "
        "and asks a simple question: when a model reads an MRI, what is it actually looking at?",
    )
    story, data, training, results, limits = st.tabs(
        ["The project", "The data", "Training", "What we learned", "Limits"]
    )

    # Why and how we built it
    with story:
        left, right = st.columns([1.6, 1], gap="large")
        with left:
            st.markdown(content.STORY_MD)
        with right, st.container(border=True):
            panel_title("Project facts")
            st.markdown(content.FACTS_MD)

        st.markdown(content.JOURNEY_MD)

    # Dataset cleaning and split
    with data:
        left, right = st.columns([1.4, 1], gap="large")
        with left:
            st.markdown(content.DATA_MD)
        with right:
            st.plotly_chart(
                chart_donut(
                    ["Training", "Validation", "Test"],
                    [5228, 1121, 1121],
                    [P["accent"], P["warn"], "#C18CF0"],
                    "7,470",
                ),
                width="stretch",
                config=CHART_CFG,
            )

        st.markdown(content.SPLIT_TABLE_MD)

    # Both models and their settings
    with training:
        st.markdown(content.TRAINING_INTRO_MD)
        for col, (key, title) in zip(
            st.columns(2),
            [("val_accuracy", "Validation accuracy"), ("val_loss", "Validation loss")],
        ):
            with col, st.container(border=True):
                panel_title(title)
                try:
                    st.plotly_chart(
                        chart_training(TRAINING_LOGS, key, title), width="stretch", config=CHART_CFG
                    )
                except (OSError, KeyError, ValueError):
                    st.caption("Training logs were not found in docs/results.")

        st.markdown(content.TRAINING_DETAILS_MD)

    # Test results and confusion matrix
    with results:
        left, right = st.columns([1.2, 1], gap="large")
        with left:
            st.markdown(content.RESULTS_MD)
        with right:
            matrix = ROOT / "docs/reports/confusion_matrix.png"
            if matrix.exists():
                st.image(
                    str(matrix),
                    caption="Rows are actual classes, columns are predictions",
                    width="stretch",
                )

        st.markdown(content.REPORT_MD)

    # What the model cannot do
    with limits:
        st.markdown(content.LIMITS_MD)

    render_footer()


# Footer text
def render_footer():
    st.markdown(
        """
        <div class="footer">
            OBEX · Educational AI Research Prototype
            · Built with Streamlit, TensorFlow and Grad-CAM
        </div>
        """,
        unsafe_allow_html=True,
    )
