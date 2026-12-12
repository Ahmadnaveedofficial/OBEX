"""OBEX — Seeing Beyond the Scan | Educational MRI AI Dashboard."""

import csv
import html
import io
import json
import re
import sys
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.explainability.gradcam import make_gradcam, overlay_heatmap
from src.utils.config import CLASS_NAMES, IMAGE_SIZE, SUPPORTED_EXTENSIONS


# Configuration

MODEL_PATH = ROOT / "model_artifacts/models/selected_model.keras"
CONFIG_PATH = ROOT / "model_artifacts/configs/model_config.json"

st.set_page_config(
    page_title="OBEX | Seeing Beyond the Scan",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

P = {
    "bg": "#0E1822", "surface": "#162431", "surface2": "#1E3042", "border": "#2A3E52",
    "text": "#E8EFF5", "muted": "#9DB0C2", "faint": "#7F93A6", "accent": "#52B7C4",
    "accent2": "#7FD0DA", "sidebar": "#0A121A", "warn": "#E0B15E", "ok": "#62C195", "bad": "#E48383",
}

CLASS_COLORS = ["#52B7C4", "#E0B15E", "#8EA7F0", "#62C195"]

CLASS_DESCRIPTIONS = {
    "Glioma": "A dataset category representing glial-origin tumors.",
    "Meningioma": "A dataset category representing meningeal tumors.",
    "Pituitary Tumor": "A dataset category representing pituitary-region tumors.",
    "No Tumor": "Images labeled as having no tumor in this dataset.",
}


# App styling

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
    .stApp, .stApp p, .stApp label, .stApp button, h1, h2, h3, h4 {{ font-family: 'IBM Plex Sans', sans-serif !important; }}
    .stApp {{ background: {P["bg"]}; color: {P["text"]}; }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stSidebar"] {{ background: {P["sidebar"]}; border-right: 1px solid {P["border"]}; }}
    .block-container {{ max-width: 1160px; padding-top: 3.5rem; }}
    [data-testid="stVerticalBlockBorderWrapper"] {{ border-color: {P["border"]}; }}
    .brand-name {{ font-size: 26px; font-weight: 700; letter-spacing: 4px; color: {P["accent2"]}; }}
    .brand-tag, .muted, .panel-subtitle, .metric-note, .class-description {{ color: {P["muted"]}; font-size: 13px; line-height: 1.6; }}
    [data-testid="stSidebar"] {{ border-right: none; }}
    .brand {{ padding: 0 12px 26px; }}
    .brand-tag {{ margin-top: 6px; }}
    [data-testid="stSidebar"] .brand-name, [data-testid="stSidebar"] .brand-tag {{ color: #FFFFFF; }}
    [data-testid="stSidebar"] [role="radiogroup"] {{ gap: 8px; width: 100%; }}
    [data-testid="stSidebar"] [role="radiogroup"] label {{ width: 100%; margin: 0; padding: 11px 14px; border-radius: 10px; cursor: pointer; }}
    [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display: none; }}
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: {P["surface"]}; }}
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: {P["surface2"]}; }}
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{ color: {P["accent2"]}; font-weight: 600; }}
    .page-head {{ margin-bottom: 22px; }}
    .page-title {{ font-size: 34px; font-weight: 700; line-height: 1.2; }}
    .page-subtitle {{ color: {P["muted"]}; font-size: 15px; line-height: 1.7; max-width: 680px; margin-top: 8px; }}
    .panel-title {{ font-size: 16px; font-weight: 600; }}
    .panel-subtitle {{ margin-bottom: 10px; }}
    .metric {{ background: {P["surface"]}; border: 1px solid {P["border"]}; border-radius: 10px; padding: 16px; min-height: 118px; margin-bottom: 18px; }}
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {{ gap: 1.5rem; }}
    .tile {{ background: {P["surface"]}; border: 1px solid {P["border"]}; border-radius: 10px; padding: 16px; min-height: 132px; }}
    .section-title {{ font-size: 20px; font-weight: 600; margin: 18px 0 2px; }}
    .metric-label {{ color: {P["muted"]}; font-size: 13px; }}
    .metric-value {{ font-size: 25px; font-weight: 600; margin: 5px 0 2px; }}
    .notice {{ background: {P["surface"]}; border: 1px solid {P["border"]}; border-radius: 10px; padding: 12px 15px; color: {P["muted"]}; font-size: 13px; margin: 14px 0; }}
    .class-dot {{ height: 9px; width: 9px; border-radius: 50%; display: inline-block; margin-right: 8px; }}
    [data-testid="stFileUploader"] section {{ background: {P["surface2"]}; border: 1px dashed {P["accent"]}; }}
    .empty {{ text-align: center; padding: 56px 15px; }}
    .empty-title {{ font-weight: 600; font-size: 16px; }}
    .empty-text {{ color: {P["muted"]}; font-size: 13px; }}
    .footer {{ border-top: 1px solid {P["border"]}; padding-top: 16px; margin-top: 36px; color: {P["faint"]}; font-size: 12px; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# Saved history

STATE_PATH = ROOT / "data" / "app_state.json"
HISTORY_IMAGES_DIR = ROOT / "data" / "app_history_images"
MAX_HISTORY_RECORDS = 100


def load_app_state():
    """Load saved analysis history and the latest result from local JSON."""
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    if not STATE_PATH.exists():
        return {"history": [], "last_result": None}

    try:
        with STATE_PATH.open("r", encoding="utf-8") as file:
            state = json.load(file)
        if not isinstance(state, dict):
            raise ValueError("Saved app state must be a JSON object.")
        history = state.get("history", [])
        if not isinstance(history, list):
            history = []
        last_result = state.get("last_result")
        if not isinstance(last_result, dict):
            last_result = None
        return {"history": history, "last_result": last_result}
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        # Damaged file: start with empty history
        st.warning(f"Saved history could not be read and was reset: {exc}")
        return {"history": [], "last_result": None}


def save_app_state():
    """Atomically save history and latest result so refreshes retain them."""
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "history": st.session_state.history[:MAX_HISTORY_RECORDS],
        "last_result": st.session_state.last_result,
    }
    temporary_path = STATE_PATH.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
    temporary_path.replace(STATE_PATH)


def save_history_image(image, filename):
    """Save an image under data/app_history_images and return its relative path."""
    HISTORY_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", filename)
    image_path = HISTORY_IMAGES_DIR / safe_name
    image.save(image_path, format="PNG")
    return str(image_path.relative_to(ROOT))


def load_history_image(relative_path):
    """Load a previously saved image without keeping an open file handle."""
    if not relative_path:
        return None
    image_path = ROOT / relative_path
    try:
        if image_path.is_file() and image_path.resolve().is_relative_to(ROOT.resolve()):
            with Image.open(image_path) as image:
                return image.convert("RGB").copy()
    except (OSError, ValueError):
        return None
    return None


if "history" not in st.session_state or "last_result" not in st.session_state:
    _saved_state = load_app_state()
    if "history" not in st.session_state:
        st.session_state.history = _saved_state["history"]
    if "last_result" not in st.session_state:
        st.session_state.last_result = _saved_state["last_result"]


# UI helpers

def safe(value):
    return html.escape(str(value))


def panel_title(title, subtitle=""):
    st.markdown(
        f"""
        <div class="panel-title">{safe(title)}</div>
        <div class="panel-subtitle">{safe(subtitle)}</div>
        """,
        unsafe_allow_html=True,
    )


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


def class_color(index):
    return CLASS_COLORS[index % len(CLASS_COLORS)]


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


# Model loading

@st.cache_resource(show_spinner="Loading OBEX AI model...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )


# Image preprocessing

def prepare_image(original):
    original = original.convert("RGB")

    resized = original.resize(
        tuple(IMAGE_SIZE),
        Image.Resampling.LANCZOS,
    )

    array = np.asarray(
        resized,
        dtype=np.float32,
    )

    tensor = tf.convert_to_tensor(
        np.expand_dims(array, axis=0),
        dtype=tf.float32,
    )

    return original, tensor


# Prediction

def predict_image(model, tensor):
    output = model.predict(
        tensor,
        verbose=0,
    )

    scores = np.asarray(
        output[0],
        dtype=np.float64,
    ).flatten()

    if scores.shape != (len(CLASS_NAMES),):
        raise ValueError(
            f"Invalid model output shape: {scores.shape}"
        )

    if not np.isfinite(scores).all():
        raise ValueError("Model returned invalid scores.")

    order = np.argsort(scores)[::-1]

    index = int(order[0])
    runner = int(order[1])

    return {
        "scores": scores,
        "index": index,
        "prediction": CLASS_NAMES[index],
        "top_score": float(scores[index]),
        "runner_up": CLASS_NAMES[runner],
        "margin": float(scores[index] - scores[runner]),
    }


# Grad-CAM

def show_preview(image, caption):
    _, middle, _ = st.columns([1, 4.6, 1])
    with middle:
        # Same preview size for every scan
        preview = ImageOps.pad(image, (520, 668), color="black")
        st.image(preview, caption=caption, width="stretch")


def generate_gradcam(model, original, tensor):
    heatmap = make_gradcam(
        model,
        tensor,
    )

    # Same overlay style as the notebook
    overlay = overlay_heatmap(original.convert("RGB"), heatmap)

    return heatmap, overlay


# Chosen warning threshold, not validated
UNCERTAIN_BELOW = 0.70


def build_report(filename, original, overlay, result):
    """Return a one-page PDF with the images, result and scores."""
    page = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(page)

    def text(x, y, value, size=28, color="#1B2733"):
        draw.text((x, y), value, fill=color, font=ImageFont.load_default(size=size))

    text(80, 70, "OBEX analysis report", 52)
    text(80, 150, f"File: {str(filename)[:60]}")
    text(80, 192, f"Report created: {datetime.now():%Y-%m-%d %H:%M}")
    for x, image, label in ((80, original, "Original MRI"), (640, overlay, "Grad-CAM overlay")):
        page.paste(ImageOps.pad(image.convert("RGB"), (520, 520), color="black"), (x, 260))
        text(x, 795, label, 26)
    text(80, 870, f"Result: {result['prediction']}", 40)
    text(80, 935, f"Top score: {result['top_score'] * 100:.2f}%")
    text(80, 977, f"Runner-up: {result['runner_up']} (margin {result['margin'] * 100:.2f} points)")
    if result["top_score"] < UNCERTAIN_BELOW:
        text(80, 1019, "Result uncertain: the top score is low.", color="#A15C00")
    text(80, 1090, "Scores by class", 34)
    for row, (name, value) in enumerate(zip(CLASS_NAMES, result["scores"])):
        y = 1155 + row * 62
        text(80, y, name)
        draw.rectangle((380, y, 380 + int(float(value) * 600), y + 30), fill="#2C8C99")
        text(1010, y, f"{value * 100:.2f}%")
    text(80, 1630, "Educational research prototype. Not a medical diagnosis.", 24, "#5A6B7B")
    buffer = io.BytesIO()
    page.save(buffer, format="PDF", resolution=150)
    return buffer.getvalue()


# Charts

def chart_scores(scores):
    colors = [
        class_color(i)
        for i in range(len(scores))
    ]

    fig = go.Figure(
        go.Bar(
            x=scores * 100,
            y=CLASS_NAMES,
            orientation="h",
            marker=dict(color=colors),
            text=[
                f"{score * 100:.2f}%"
                for score in scores
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "%{y}: %{x:.2f}%<extra></extra>"
            ),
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


def chart_donut(labels, values, colors, center, height=300):
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.56, sort=False, textinfo="percent", textposition="inside",
                           insidetextorientation="horizontal", textfont=dict(color="#0A121A", size=12),
                           marker=dict(colors=colors, line=dict(color=P["bg"], width=3)),
                           hovertemplate="%{label}: %{percent}<extra></extra>"))
    fig.update_layout(**base_layout(height), uniformtext=dict(minsize=9, mode="hide"), legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.05),
                      annotations=[dict(text=f"<b>{center}</b>", x=0.5, y=0.5, showarrow=False,
                                        font=dict(size=21, color=P["text"]))])
    return fig


def chart_class_metrics():
    data = {"Precision": [89.5, 85.1, 80.2, 96.4], "Recall": [90.5, 65.3, 98.9, 93.1],
            "F1 score": [90.0, 73.9, 88.6, 94.7]}
    fig = go.Figure([go.Bar(name=n, x=CLASS_NAMES, y=v, marker_color=c)
                     for (n, v), c in zip(data.items(), [P["accent"], P["warn"], "#8EA7F0"])])
    fig.update_layout(**base_layout(300), barmode="group", yaxis=dict(range=[0, 105], ticksuffix="%", **AXIS),
                      legend=dict(orientation="h", y=1.15))
    return fig


def chart_training(files, column, title):
    """Plot a metric across epochs from the saved training logs."""
    fig = go.Figure()
    for (name, paths), color in zip(files.items(), [P["faint"], P["accent"]]):
        values = []
        for path in paths:
            with (ROOT / "docs/results" / path).open() as handle:
                values += [float(row[column]) for row in csv.DictReader(handle)]
        fig.add_trace(go.Scatter(x=list(range(1, len(values) + 1)), y=values, name=name,
                                 line=dict(color=color, width=2.5)))
    fig.update_layout(**base_layout(300), xaxis=dict(title="Epoch", showgrid=False),
                      yaxis=dict(title=title, **AXIS), legend=dict(orientation="h", y=1.15))
    return fig


TRAINING_LOGS = {
    "Baseline CNN": ["baseline_history.csv"],
    "EfficientNetB0": ["efficientnet_history.csv", "efficientnet_finetune_history.csv"],
}


def chart_session_counts(history):
    counts = [
        sum(
            1
            for item in history
            if item["Prediction"] == name
        )
        for name in CLASS_NAMES
    ]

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


def chart_session_trend(history):
    ordered = list(reversed(history))

    xs = list(range(1, len(ordered) + 1))

    ys = [
        float(item["Top score"].rstrip("%"))
        for item in ordered
    ]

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
            customdata=[
                item["Prediction"]
                for item in ordered
            ],
            hovertemplate=(
                "Analysis %{x}<br>"
                "%{customdata}: %{y:.2f}%"
                "<extra></extra>"
            ),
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


# Sidebar

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            <div class="brand-name">OBEX</div>
            <div class="brand-tag">
                Seeing Beyond the Scan
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page_options = [
        "Overview",
        "MRI Analysis",
        "About & Limitations",
    ]

    # Page stays the same after refresh
    requested_page = st.query_params.get("page", "Overview")
    if requested_page not in page_options:
        requested_page = "Overview"

    def _sync_page_to_url():
        st.query_params["page"] = st.session_state["obex_navigation"]

    if "obex_navigation" not in st.session_state:
        st.session_state["obex_navigation"] = requested_page

    page = st.radio(
        "Navigation",
        page_options,
        key="obex_navigation",
        on_change=_sync_page_to_url,
        label_visibility="collapsed",
    )
    if st.query_params.get("page") != page:
        st.query_params["page"] = page


# Overview page

RECALL = [90.5, 65.3, 98.9, 93.1]

if page == "Overview":

    page_header("", "Brain MRI classification you can inspect",
                "OBEX sorts a brain MRI image into one of four dataset categories "
                "and shows which regions influenced the result.")

    for col, card in zip(st.columns(4, gap="medium"), [
        ("Test accuracy", "87.60%", "982 of 1,121 held-out images"),
        ("Validation accuracy", "88.22%", "Best epoch"),
        ("Unique images", "7,470", "After exact duplicate removal"),
        ("Model", "EfficientNetB0", "Transfer learning"),
    ]):
        with col:
            metric_card(*card)

    left, right = st.columns([1.5, 1], gap="medium")
    with left, st.container(border=True):
        panel_title("Recall by class", "Share of each class found on the test set.")
        fig = go.Figure(go.Bar(x=RECALL, y=CLASS_NAMES, orientation="h", marker_color=CLASS_COLORS,
                               text=[f"{v}%" for v in RECALL], textposition="outside", cliponaxis=False))
        fig.update_layout(**base_layout(300), xaxis=dict(range=[0, 112], ticksuffix="%", **AXIS),
                          yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch", config=CHART_CFG)
    with right, st.container(border=True):
        panel_title("Test images by class", "1,121 images held back from training.")
        st.plotly_chart(chart_donut(CLASS_NAMES, [349, 245, 267, 260], CLASS_COLORS, "1,121"),
                        width="stretch", config=CHART_CFG)

    left, right = st.columns([1.5, 1], gap="medium")
    with left, st.container(border=True):
        panel_title("Precision, recall and F1", "Test-set performance for each class.")
        st.plotly_chart(chart_class_metrics(), width="stretch", config=CHART_CFG)
    with right, st.container(border=True):
        panel_title("Model comparison", "Best validation accuracy of each model.")
        fig = go.Figure(go.Bar(x=["Baseline CNN", "EfficientNetB0"], y=[71.19, 88.22], width=0.5,
                               marker_color=[P["faint"], P["accent"]], text=["71.19%", "88.22%"],
                               textposition="outside", cliponaxis=False))
        fig.update_layout(**base_layout(300), yaxis=dict(range=[0, 100], ticksuffix="%", **AXIS))
        st.plotly_chart(fig, width="stretch", config=CHART_CFG)

    st.markdown("#### The four categories")
    st.markdown("""
- **Glioma:** a tumor that starts in glial cells, the cells that support and protect nerve cells. It grows within the brain or spinal cord tissue.
- **Meningioma:** a tumor that grows from the meninges, the protective layers around the brain and spinal cord. It is often slow growing, and was the hardest class for this model.
- **Pituitary Tumor:** a growth in the pituitary gland, a small gland at the base of the brain that helps control hormones.
- **No Tumor:** scans labeled in the dataset as showing no tumor. It does not rule out other conditions.
""")

    st.markdown("#### How it works")
    st.markdown("""
1. **Upload:** choose a brain MRI image in JPG, PNG, BMP or WEBP format.
2. **Preprocess:** the image is converted to RGB and resized to 224 × 224, the same way as during training.
3. **Classify:** EfficientNetB0 gives each of the four categories a score, and the highest score becomes the result.
4. **Inspect:** a Grad-CAM heatmap shows which areas influenced that score. It is not a tumor outline.
5. **Review:** every analysis is saved, so you can reopen it later or export it as CSV, JSON or ZIP.
""")


# Analysis page

elif page == "MRI Analysis":

    page_header(
        "OBEX / MRI ANALYSIS",
        "Analyze an MRI scan.",
        (
            "Upload a brain MRI image to generate a model prediction, "
            "view raw model scores, and explore a Grad-CAM explanation."
        ),
    )

    # Restore selected record without re-running the model
    history = st.session_state.history
    selected_record = None
    if history:
        table_state = st.session_state.get("obex_analysis_records_table")
        selected_rows = []
        try:
            selected_rows = list(table_state.selection.rows)
        except (AttributeError, KeyError, TypeError):
            try:
                selected_rows = list(table_state.get("selection", {}).get("rows", []))
            except (AttributeError, TypeError):
                selected_rows = []

        selected_index = selected_rows[0] if selected_rows else None
        if isinstance(selected_index, int) and 0 <= selected_index < len(history):
            selected_record = history[selected_index]
            st.session_state.selected_history_id = selected_record.get("record_id")
        else:
            selected_id = st.session_state.get("selected_history_id")
            selected_record = next(
                (item for item in history if item.get("record_id") == selected_id),
                history[0],
            )
            st.session_state.selected_history_id = selected_record.get("record_id")

        # Support older saved records
        if not selected_record.get("scores") and st.session_state.last_result:
            latest = st.session_state.last_result
            if latest.get("record_id") == selected_record.get("record_id"):
                selected_record = {**selected_record, **latest}

        if not selected_record.get("scores"):
            st.info(
                "This older history entry contains summary information only. "
                "Its original MRI and full score details were not saved."
            )


    if not MODEL_PATH.exists():

        st.error(
            "Model file is missing. Check "
            "model_artifacts/models/selected_model.keras."
        )

    else:

        try:
            model = load_model()

        except Exception as exc:
            st.error(f"Could not load model: {exc}")
            model = None

        if model is not None:

            left, right = st.columns(
                [1, 1],
                gap="medium",
            )

            uploaded = None
            original = None
            analyze = False

            with left:

                with st.container(border=True):

                    panel_title(
                        "Upload MRI image",
                        "Supported formats: JPG, JPEG, PNG, BMP, WEBP.",
                    )

                    uploaded = st.file_uploader(
                        "Choose MRI image",
                        type=[
                            extension.lstrip(".")
                            for extension in SUPPORTED_EXTENSIONS
                        ],
                        label_visibility="collapsed",
                    )

                    restored_result = False
                    image_name = None

                    # Selected record takes priority over the uploaded file
                    table_has_selection = bool(
                        st.session_state.get("obex_analysis_records_table")
                        and getattr(
                            st.session_state.get("obex_analysis_records_table"),
                            "selection",
                            None,
                        )
                        and getattr(
                            st.session_state.get("obex_analysis_records_table").selection,
                            "rows",
                            [],
                        )
                    )

                    if uploaded is not None and not table_has_selection:
                        try:
                            original = Image.open(uploaded).convert("RGB")
                            image_name = uploaded.name
                            show_preview(original, image_name)
                            analyze = st.button(
                                "Analyze MRI Scan",
                                type="primary",
                                width="stretch",
                            )
                            if not analyze and st.session_state.get("analyzed_file") == uploaded.file_id:
                                analyze = restored_result = True
                        except (UnidentifiedImageError, OSError, ValueError) as exc:
                            st.error(f"Unable to read image: {exc}")
                    elif selected_record and selected_record.get("scores"):
                        saved_result = selected_record
                        restored_image = load_history_image(saved_result.get("image_path"))
                        if restored_image is not None:
                            original = restored_image
                            image_name = saved_result.get("filename", "Previous MRI")
                            restored_result = True
                            analyze = True
                            show_preview(original, image_name)
                    elif not selected_record and st.session_state.last_result:
                        saved_result = st.session_state.last_result
                        restored_image = load_history_image(saved_result.get("image_path"))
                        if restored_image is not None:
                            original = restored_image
                            image_name = saved_result.get("filename", "Previous MRI")
                            restored_result = True
                            analyze = True
                            show_preview(original, image_name)


            scores = None
            tensor = None
            prediction_result = None

            with right:

                if original is None:

                    st.markdown(
                        """
                        <div class="tile">
                            <div class="empty">
                                                                <div class="empty-title">
                                    Ready for MRI analysis
                                </div>
                                <div class="empty-text">
                                    Upload an MRI image to view
                                    the classification result here.
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                elif not analyze:

                    st.markdown(
                        """
                        <div class="tile">
                            <div class="empty">
                                <div class="empty-title">
                                    Image uploaded successfully
                                </div>
                                <div class="empty-text">
                                    Select Analyze MRI Scan to
                                    run the model.
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                else:

                    try:

                        if restored_result:
                            saved_result = selected_record or st.session_state.last_result
                            scores = np.asarray(saved_result["scores"], dtype=np.float64)
                            original, tensor = prepare_image(original)
                            # Handle both old and new record keys
                            saved_index = saved_result.get("index")
                            if saved_index is None:
                                saved_index = int(np.argmax(scores))

                            saved_prediction = saved_result.get(
                                "prediction",
                                saved_result.get("Prediction"),
                            )
                            if not saved_prediction:
                                saved_prediction = CLASS_NAMES[int(saved_index)]

                            saved_top_score = saved_result.get("score")
                            if saved_top_score is None:
                                saved_top_score = float(np.max(scores))

                            saved_runner_up = saved_result.get("runner_up")
                            if not saved_runner_up:
                                ranked_indices = np.argsort(scores)[::-1]
                                second_index = int(ranked_indices[1])
                                saved_runner_up = CLASS_NAMES[second_index]

                            saved_margin = saved_result.get("margin")
                            if saved_margin is None:
                                ranked_scores = np.sort(scores)[::-1]
                                saved_margin = float(
                                    ranked_scores[0] - ranked_scores[1]
                                )

                            prediction_result = {
                                "scores": scores,
                                "index": int(saved_index),
                                "prediction": saved_prediction,
                                "top_score": float(saved_top_score),
                                "runner_up": saved_runner_up,
                                "margin": float(saved_margin),
                            }

                        else:
                            with st.spinner("Analyzing MRI image..."):
                                original, tensor = prepare_image(original)
                                prediction_result = predict_image(model, tensor)
                                scores = prediction_result["scores"]


                        prediction = prediction_result["prediction"]
                        index = prediction_result["index"]
                        score = prediction_result["top_score"]
                        runner = prediction_result["runner_up"]
                        margin = prediction_result["margin"]

                        if score < UNCERTAIN_BELOW:
                            st.warning("Result uncertain: the top score is low. Check that this is a clear brain MRI image.")

                        a, b, c = st.container(), st.container(), st.container()

                        with a:
                            metric_card(
                                "Model output",
                                prediction,
                                "Highest-scoring category",
                            )

                        with b:
                            metric_card(
                                "Top raw score",
                                f"{score * 100:.2f}%",
                                "Highest model score",
                            )

                        with c:
                            metric_card(
                                "Margin over next",
                                f"{margin * 100:.2f} pts",
                                f"Runner-up: {runner}",
                            )

                        with st.container(border=True):
                            panel_title(f"About {prediction}")
                            st.markdown(CLASS_DESCRIPTIONS[prediction])
                            recall = {"Glioma": 90.5, "Meningioma": 65.3, "Pituitary Tumor": 98.9, "No Tumor": 93.1}
                            st.caption(f"On the test set, the model correctly found {recall[prediction]}% of {prediction} images.")

                        if not restored_result:
                            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            image_path = save_history_image(
                                original,
                                f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_original.png",
                            )
                            record_id = uuid.uuid4().hex
                            history_record = {
                                "record_id": record_id,
                                "File": image_name or "uploaded_mri",
                                "Prediction": prediction,
                                "Top score": f"{score * 100:.2f}%",
                                "Time": timestamp,
                                "filename": image_name or "uploaded_mri",
                                "score": float(score),
                                "index": int(index),
                                "runner_up": runner,
                                "margin": float(margin),
                                "scores": [float(value) for value in scores],
                                "image_path": image_path,
                                "overlay_path": None,
                            }
                            st.session_state.history.insert(0, history_record)
                            st.session_state.history = st.session_state.history[:MAX_HISTORY_RECORDS]
                            st.session_state.last_result = {
                                "record_id": record_id,
                                "filename": image_name or "uploaded_mri",
                                "prediction": prediction,
                                "score": float(score),
                                "index": int(index),
                                "runner_up": runner,
                                "margin": float(margin),
                                "scores": [float(value) for value in scores],
                                "time": timestamp,
                                "image_path": image_path,
                                "overlay_path": None,
                            }
                            st.session_state.selected_history_id = record_id
                            st.session_state.analyzed_file = uploaded.file_id
                            save_app_state()

                    except Exception as exc:

                        scores = None
                        st.error(
                            f"MRI analysis failed: {exc}"
                        )

            if scores is not None:
                bars, share = st.columns(2, gap="medium")
                with bars, st.container(border=True):
                    panel_title("Classification scores", "Score for each of the four classes.")
                    st.plotly_chart(chart_scores(scores), width="stretch", config=CHART_CFG)
                with share, st.container(border=True):
                    panel_title("Score share", "The same scores as parts of a whole.")
                    st.plotly_chart(chart_donut(CLASS_NAMES, scores, CLASS_COLORS, f"{np.max(scores) * 100:.1f}%", 290),
                                    width="stretch", config=CHART_CFG)

            # Grad-CAM

            if scores is not None and tensor is not None:

                st.markdown("### Where the model looked")

                with st.container(border=True):

                    panel_title(
                        "Grad-CAM",
                        "Compare the original MRI with its Grad-CAM overlay.",
                    )

                    try:
                        saved_result = (
                            selected_record if restored_result and selected_record
                            else (st.session_state.last_result or {})
                        )
                        overlay = None
                        if restored_result and str(saved_result.get("overlay_path")).endswith("_cam3.png"):
                            overlay = load_history_image(saved_result.get("overlay_path"))

                        if overlay is None:
                            _, overlay = generate_gradcam(model, original, tensor)
                            selected_id_for_overlay = (
                                (selected_record or {}).get("record_id")
                                if restored_result
                                else (st.session_state.last_result or {}).get("record_id")
                            )
                            if selected_id_for_overlay:
                                overlay_path = save_history_image(
                                    overlay,
                                    f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_cam3.png",
                                )
                                for saved_item in st.session_state.history:
                                    if saved_item.get("record_id") == selected_id_for_overlay:
                                        saved_item["overlay_path"] = overlay_path
                                        break
                                if (
                                    st.session_state.last_result
                                    and st.session_state.last_result.get("record_id") == selected_id_for_overlay
                                ):
                                    st.session_state.last_result["overlay_path"] = overlay_path
                                save_app_state()

                        strength = st.slider("Heatmap strength", 0, 100, 100, step=5, format="%d%%")
                        shown = Image.blend(original.convert("RGB"), overlay.resize(original.size), strength / 100)

                        _, image_left, image_right, _ = st.columns([1, 3, 3, 1])

                        with image_left:

                            st.image(
                                original,
                                caption="Original MRI",
                                width="stretch",
                            )

                        with image_right:

                            st.image(
                                shown,
                                caption="Grad-CAM overlay",
                                width="stretch",
                            )

                        st.download_button(
                            "Download PDF report",
                            data=build_report(image_name, original, shown, prediction_result),
                            file_name="obex_report.pdf",
                            mime="application/pdf",
                        )

                    except Exception as exc:

                        st.warning(
                            f"Grad-CAM could not be generated: {exc}"
                        )


    # Session history

    st.markdown("### Saved history")

    history = st.session_state.history

    if history:

        total = len(history)

        distinct = len(
            set(
                item["Prediction"]
                for item in history
            )
        )

        latest = history[0]["Prediction"]

        h1, h2, h3 = st.columns(3)

        with h1:
            metric_card(
                "Total analyses",
                str(total),
                "Saved local records",
            )

        with h2:
            metric_card(
                "Classes detected",
                str(distinct),
                "Distinct predicted classes",
            )

        with h3:
            metric_card(
                "Latest prediction",
                latest,
                "Most recent analysis",
            )

        st.markdown("")

        left, right = st.columns(2)

        with left:

            with st.container(border=True):

                panel_title(
                    "Predictions by category",
                    "Number of predictions in each class.",
                )

                st.plotly_chart(
                    chart_session_counts(history),
                    width="stretch",
                    config=CHART_CFG,
                )


        with right:

            with st.container(border=True):

                panel_title(
                    "Top score trend",
                    "Highest raw score across analyses.",
                )

                if len(history) >= 2:

                    st.plotly_chart(
                        chart_session_trend(history),
                        width="stretch",
                        config=CHART_CFG,
                    )

                else:

                    st.markdown(
                        """
                        <div class="empty">
                            <div class="empty-text">
                                Analyze at least two images
                                to see the score trend.
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


        with st.container(border=True):

            panel_title(
                "Analysis records",
                "Predictions saved on this device across app restarts.",
            )

            # Show only readable columns
            visible_columns = ["File", "Prediction", "Top score", "Time"]
            visible_history = [
                {key: item.get(key, "") for key in visible_columns}
                for item in history
            ]
            st.caption("Click any row to open that saved analysis above. The saved prediction is restored; the model is not run again.")
            st.dataframe(
                visible_history,
                width="stretch",
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="obex_analysis_records_table",
            )

            # Build export files
            export_records = []
            for item in history:
                export_records.append({
                    "record_id": item.get("record_id", ""),
                    "filename": item.get("filename", item.get("File", "")),
                    "prediction": item.get("prediction", item.get("Prediction", "")),
                    "top_raw_score": item.get("score", item.get("Top score", "")),
                    "runner_up": item.get("runner_up", ""),
                    "margin": item.get("margin", ""),
                    "class_scores": item.get("scores", []),
                    "timestamp": item.get("time", item.get("Time", "")),
                    "original_image": item.get("image_path", ""),
                    "gradcam_overlay": item.get("overlay_path", ""),
                })

            csv_buffer = io.StringIO()
            csv_fields = [
                "record_id", "filename", "prediction", "top_raw_score",
                "runner_up", "margin", "class_scores", "timestamp",
                "original_image", "gradcam_overlay",
            ]
            writer = csv.DictWriter(csv_buffer, fieldnames=csv_fields)
            writer.writeheader()
            for item in export_records:
                row = dict(item)
                row["class_scores"] = json.dumps(row["class_scores"])
                writer.writerow(row)

            json_bytes = json.dumps(
                export_records,
                indent=2,
                ensure_ascii=False,
            ).encode("utf-8")

            zip_buffer = io.BytesIO()
            with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("analysis_history.json", json_bytes)
                archive.writestr("analysis_history.csv", csv_buffer.getvalue().encode("utf-8"))
                for item in history:
                    for field, archive_name in (
                        ("image_path", "original"),
                        ("overlay_path", "gradcam"),
                    ):
                        relative_path = item.get(field)
                        if not relative_path:
                            continue
                        try:
                            image_path = (ROOT / relative_path).resolve()
                            if image_path.is_relative_to(HISTORY_IMAGES_DIR.resolve()) and image_path.is_file():
                                record_id = item.get("record_id", "legacy")
                                archive.write(
                                    image_path,
                                    f"images/{record_id}_{archive_name}.png",
                                )
                        except OSError:
                            continue

            export_col1, export_col2, export_col3 = st.columns(3)
            with export_col1:
                st.download_button(
                    "Export CSV",
                    data=csv_buffer.getvalue().encode("utf-8-sig"),
                    file_name="obex_analysis_history.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with export_col2:
                st.download_button(
                    "Export JSON",
                    data=json_bytes,
                    file_name="obex_analysis_history.json",
                    mime="application/json",
                    width="stretch",
                )
            with export_col3:
                st.download_button(
                    "Export ZIP + images",
                    data=zip_buffer.getvalue(),
                    file_name="obex_analysis_export.zip",
                    mime="application/zip",
                    width="stretch",
                )

            if st.button(
                "Clear saved history",
                width="content",
            ):
                # Delete saved images
                for item in history:
                    for field in ("image_path", "overlay_path"):
                        relative_path = item.get(field)
                        if not relative_path:
                            continue
                        try:
                            image_path = (ROOT / relative_path).resolve()
                            if image_path.is_relative_to(HISTORY_IMAGES_DIR.resolve()) and image_path.is_file():
                                image_path.unlink()
                        except OSError:
                            pass

                st.session_state.history = []
                st.session_state.last_result = None
                st.session_state.selected_history_id = None
                save_app_state()
                st.rerun()


    else:

        st.markdown(
            """
            <div class="panel">
                <div class="empty">
                    <div class="empty-title">
                        No analyses yet
                    </div>
                    <div class="empty-text">
                        Your MRI analysis records will appear here.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# About page

elif page == "About & Limitations":

    page_header("", "About OBEX",
                "An obex is a small landmark at the base of the brainstem. This project takes its name "
                "and asks a simple question: when a model reads an MRI, what is it actually looking at?")
    story, data, training, results, limits = st.tabs(
        ["The project", "The data", "Training", "What we learned", "Limits"])

    with story:
        left, right = st.columns([1.6, 1], gap="large")
        with left:
            st.markdown("""
#### Why we built it
An accuracy number says how often a model is right, but not where it fails or what it relied on. We wanted
to build the whole path ourselves: check the data, train the models, test them once on unseen images, and
then put the result in front of a user together with its weak points.

#### What happens to an image
You upload a scan. It is converted to RGB and resized to 224 × 224, the same way as during training. The
network returns one score for each of four categories. Grad-CAM then traces the winning score back to the
last convolutional layer and paints the areas that pushed it up.

#### What it is not
It cannot say that a person has or does not have a tumor. It only knows four labels, so even an unrelated
picture will be forced into one of them.
""")
        with right, st.container(border=True):
            panel_title("Project facts")
            st.markdown("""
**Field:** Medical image classification

**Model:** EfficientNetB0

**Built with:** Python, TensorFlow, Keras, scikit-learn, Streamlit, Plotly

**Training:** Kaggle GPU

**Purpose:** University project
""")

        st.markdown("""
#### The journey, step by step
1. **Audit:** every file was opened to find unreadable images and exact copies.
2. **Split:** unique images were divided into training, validation and test sets.
3. **Baseline:** a small CNN set the score to beat.
4. **Transfer learning:** EfficientNetB0 was trained and then fine-tuned.
5. **Evaluation:** the chosen model was measured on the test set.
6. **Application:** the model, Grad-CAM and history were put into this dashboard.
""")

    with data:
        left, right = st.columns([1.4, 1], gap="large")
        with left:
            st.markdown("""
#### Cleaning came first
The folders held 10,417 readable images, but 2,947 of them were exact copies of other files. If a copy
lands in training and its twin in testing, the score looks better than it is. We compared file hashes and
kept one of each, which left **7,470 images**.

The split keeps the class mix similar in all three parts: training teaches the model, validation guides
our choices, and the test set is used for the final score.

[Dataset on Kaggle](https://www.kaggle.com/datasets/ahmadnaveedofficial/obex-seeing-beyond-the-scan)
""")
        with right:
            st.plotly_chart(chart_donut(["Training", "Validation", "Test"], [5228, 1121, 1121],
                                        [P["accent"], P["warn"], "#8EA7F0"], "7,470"),
                            width="stretch", config=CHART_CFG)

        st.markdown("""
#### How each class was split
| Class | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Glioma | 1,630 | 349 | 349 | 2,328 |
| Meningioma | 1,145 | 245 | 245 | 1,635 |
| Pituitary Tumor | 1,242 | 267 | 267 | 1,776 |
| No Tumor | 1,211 | 260 | 260 | 1,731 |

Glioma has the most images and Meningioma the fewest. This gap is moderate, and it may be one reason
Meningioma is harder, although we have not tested that.
""")

    with training:
        st.markdown("""
#### Two models, one comparison
We first built a small three-block CNN to have a reference point. Its validation results jumped around a lot
and peaked at 71.19%. EfficientNetB0 starts with visual features learned on ImageNet. We trained a new
classification layer first, then fine-tuned the last layers with a much smaller learning rate, reaching 88.22%.
""")
        for col, (key, title) in zip(st.columns(2), [("val_accuracy", "Validation accuracy"),
                                                     ("val_loss", "Validation loss")]):
            with col, st.container(border=True):
                panel_title(title)
                try:
                    st.plotly_chart(chart_training(TRAINING_LOGS, key, title), width="stretch", config=CHART_CFG)
                except (OSError, KeyError, ValueError):
                    st.caption("Training logs were not found in docs/results.")

        st.markdown("""
#### Inside the two models
**Baseline CNN:** three blocks of convolution, batch normalization, ReLU and max pooling with 32, 64 and
128 filters, followed by global average pooling, dropout of 0.35 and a four-way softmax layer.

**EfficientNetB0:** a pretrained backbone, followed by global average pooling, dropout of 0.3 and a
four-way softmax layer. It has 4,054,695 parameters in total.

#### Training settings
| Setting | Value |
|---|---|
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001, then 0.00001 for fine-tuning |
| Fine-tuned part | Last 30 backbone layers, batch normalization kept frozen |
| Loss | Sparse categorical cross-entropy |
| Early stopping | After 5 epochs without lower validation loss |
| Learning rate reduction | After 2 such epochs |
| Random seed | 42 |

#### Why these choices
Pretrained features help when there are only a few thousand images. A small learning rate during
fine-tuning changes those features gently instead of overwriting them. Early stopping ends training
once the model stops improving on images it is not learning from.
""")

    with results:
        left, right = st.columns([1.2, 1], gap="large")
        with left:
            st.markdown("""
#### 87.60% overall, but not equally
No Tumor and Glioma are handled well. Meningioma is the hard one: of 245 test images, only 160 were
correct. 47 were called Pituitary Tumor and 32 Glioma.

This also explains why Pituitary Tumor has very high recall (98.9%) but lower precision (80.2%): it
collects many of the Meningioma mistakes.

The next things worth trying are class weights, deeper fine-tuning and a close look at the misread
Meningioma scans.
""")
        with right:
            matrix = ROOT / "docs/reports/confusion_matrix.png"
            if matrix.exists():
                st.image(str(matrix), caption="Rows are actual classes, columns are predictions", width="stretch")

        st.markdown("""
#### Full test report
| Class | Precision | Recall | F1 | Images |
|---|---:|---:|---:|---:|
| Glioma | 0.895 | 0.905 | 0.900 | 349 |
| Meningioma | 0.851 | 0.653 | 0.739 | 245 |
| Pituitary Tumor | 0.802 | 0.989 | 0.886 | 267 |
| No Tumor | 0.964 | 0.931 | 0.947 | 260 |
| Macro average | 0.878 | 0.870 | 0.868 | 1,121 |

#### How to read these numbers
- **Precision:** when the model names a class, how often it is right.
- **Recall:** of all real images in a class, how many it finds.
- **F1:** one score that balances precision and recall.
- **Macro average:** every class counts equally, whatever its size.

Across all classes, 139 of 1,121 test images were misclassified. 9 tumor images were called No Tumor,
which would be the most serious kind of mistake in a medical setting.
""")

    with limits:
        st.markdown("""
#### Read these before trusting a result
- The model has not been clinically validated and must not guide diagnosis or treatment.
- We could not confirm that one patient's images stay within a single split.
- Near-identical images were not fully checked, so the test score may be optimistic.
- It has not been tested on other hospitals or scanners.
- A high score is not a probability of being correct.
- A Grad-CAM heatmap is a rough guide, not a tumor outline.

#### What would make it stronger
- Data grouped by patient, from a documented source.
- Testing on scans from a different hospital.
- Better handling of Meningioma, for example with class weights.
- Calibrated scores and a way to reject images that are not brain MRI.
- Review of the heatmaps by a radiologist.
""")


# Footer

if page == "About & Limitations":
    st.markdown(
        """
        <div class="footer">
            OBEX · Educational AI Research Prototype
            · Built with Streamlit, TensorFlow and Grad-CAM
        </div>
        """,
        unsafe_allow_html=True,
    )