"""OBEX — Seeing Beyond the Scan | Educational MRI AI Dashboard."""

import sys
from pathlib import Path

import streamlit as st

# Project root, added to the path so that src can be imported
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from components import about, analysis, overview
from components.sidebar import render_sidebar
from components.storage import init_session_state
from components.theme import apply_styles

# Page setup has to be the first Streamlit call
st.set_page_config(
    page_title="OBEX | Seeing Beyond the Scan",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load the CSS and bring back saved history
apply_styles()
init_session_state()

# Each sidebar option points to its page function
PAGES = {
    "Overview": overview.render,
    "MRI Analysis": analysis.render,
    "About & Limitations": about.render,
}

# Show whichever page the user picked
page = render_sidebar()
PAGES[page]()
