"""Model loading, preprocessing, prediction and Grad-CAM."""

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from components.storage import ROOT
from src.explainability.gradcam import make_gradcam, overlay_heatmap
from src.utils.config import CLASS_NAMES, IMAGE_SIZE

# The trained model used by the app
MODEL_PATH = ROOT / "model_artifacts/models/selected_model.keras"

# Chosen warning threshold, not validated
UNCERTAIN_BELOW = 0.70


# Cached, so the model is loaded only once
@st.cache_resource(show_spinner="Loading OBEX AI model...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )


# Image preprocessing


# Resize the image the same way we did in training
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


# Run the model and pick the best two classes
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
        raise ValueError(f"Invalid model output shape: {scores.shape}")

    if not np.isfinite(scores).all():
        raise ValueError("Model returned invalid scores.")

    # Sort the scores from highest to lowest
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


# Build the heatmap and lay it over the scan
def generate_gradcam(model, original, tensor):
    heatmap = make_gradcam(
        model,
        tensor,
    )

    # Same overlay style as the notebook
    overlay = overlay_heatmap(original.convert("RGB"), heatmap)

    return heatmap, overlay
