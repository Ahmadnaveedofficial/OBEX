"""Saved analysis history (local JSON and images)."""

import json
import re
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

# Where history and images are kept on this computer
STATE_PATH = ROOT / "data" / "app_state.json"
HISTORY_IMAGES_DIR = ROOT / "data" / "app_history_images"
MAX_HISTORY_RECORDS = 100


# Read saved history, or start fresh if there is none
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
    # Write to a temp file first so a crash cannot corrupt the history
    temporary_path = STATE_PATH.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
    temporary_path.replace(STATE_PATH)


# Keep a copy of the scan so it can be reopened later
def save_history_image(image, filename):
    """Save an image under data/app_history_images and return its relative path."""
    HISTORY_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", filename)
    image_path = HISTORY_IMAGES_DIR / safe_name
    image.save(image_path, format="PNG")
    return str(image_path.relative_to(ROOT))


# Only load images that are inside the project folder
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


# Runs on every refresh but loads from disk only once
def init_session_state():
    """Restore saved history into the session once."""
    if "history" not in st.session_state or "last_result" not in st.session_state:
        _saved_state = load_app_state()
        if "history" not in st.session_state:
            st.session_state.history = _saved_state["history"]
        if "last_result" not in st.session_state:
            st.session_state.last_result = _saved_state["last_result"]
