"""Small reusable UI blocks."""

import html

import streamlit as st
from PIL import ImageOps

from components.theme import CLASS_COLORS


# Escape text before putting it inside HTML
def safe(value):
    return html.escape(str(value))


# Heading used at the top of each box
def panel_title(title, subtitle=""):
    st.markdown(
        f"""
        <div class="panel-title">{safe(title)}</div>
        <div class="panel-subtitle">{safe(subtitle)}</div>
        """,
        unsafe_allow_html=True,
    )


# Big title at the top of a page
def page_header(eyebrow, title, subtitle):
    st.markdown(
        f"""
        <div class="page-head">
            <div class="page-title">{safe(title)}</div>
            <div class="page-subtitle">{safe(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Small card that shows one number
def metric_card(label, value, note):
    st.markdown(
        f"""
        <div class="metric">
            <div class="metric-label">{safe(label)}</div>
            <div class="metric-value">{safe(value)}</div>
            <div class="metric-note">{safe(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Pick the color for a class
def class_color(index):
    return CLASS_COLORS[index % len(CLASS_COLORS)]


# Show every scan at the same size
def show_preview(image, caption):
    _, middle, _ = st.columns([1, 4.6, 1])
    with middle:
        # Same preview size for every scan
        preview = ImageOps.pad(image, (520, 668), color="black")
        st.image(preview, caption=caption, width="stretch")
