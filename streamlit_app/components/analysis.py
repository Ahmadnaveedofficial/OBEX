"""MRI Analysis page."""

import uuid
from datetime import datetime

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from components import history
from components.charts import CHART_CFG, chart_donut, chart_scores
from components.gradcam_view import render_gradcam_section
from components.inference import (
    MODEL_PATH,
    UNCERTAIN_BELOW,
    load_model,
    predict_image,
    prepare_image,
)
from components.storage import (
    MAX_HISTORY_RECORDS,
    load_history_image,
    save_app_state,
    save_history_image,
)
from components.theme import CLASS_COLORS, CLASS_DESCRIPTIONS, RECALL
from components.ui import metric_card, page_header, panel_title, show_preview
from src.utils.config import CLASS_NAMES, SUPPORTED_EXTENSIONS


# Main MRI analysis page
def render():
    """Draw the full analysis page."""
    page_header(
        "OBEX / MRI ANALYSIS",
        "Analyze an MRI scan.",
        (
            "Upload a brain MRI image to generate a model prediction, "
            "view raw model scores, and explore a Grad-CAM explanation."
        ),
    )

    selected_record = restore_selected_record()
    render_analyzer(selected_record)
    history.render()


# Upload on the left, result on the right
def render_analyzer(selected_record):
    """Model loading, upload, result, charts and Grad-CAM."""
    if not MODEL_PATH.exists():
        st.error("Model file is missing. Check model_artifacts/models/selected_model.keras.")
        return

    try:
        model = load_model()
    except Exception as exc:
        st.error(f"Could not load model: {exc}")
        return

    left, right = st.columns([1, 1], gap="medium")

    with left:
        upload = render_upload_panel(selected_record)

    uploaded, original, image_name, analyze, restored_result = upload

    with right:
        original, tensor, scores, prediction_result = render_result_panel(
            model, selected_record, uploaded, original, image_name, analyze, restored_result
        )

    if scores is not None:
        render_score_charts(scores)

    if scores is not None and tensor is not None:
        render_gradcam_section(
            model, original, tensor, image_name, prediction_result, selected_record, restored_result
        )


# Find which history row the user clicked
def restore_selected_record():
    """Return the saved record picked in the history table, without re-running the model."""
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

    return selected_record


# Takes a new upload or brings back a saved scan
def render_upload_panel(selected_record):
    """Uploader and preview. Returns what should be analyzed."""
    uploaded = None
    original = None
    analyze = False
    restored_result = False
    image_name = None

    with st.container(border=True):
        panel_title(
            "Upload MRI image",
            "Supported formats: JPG, JPEG, PNG, BMP, WEBP.",
        )

        uploaded = st.file_uploader(
            "Choose MRI image",
            type=[extension.lstrip(".") for extension in SUPPORTED_EXTENSIONS],
            label_visibility="collapsed",
        )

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

    return uploaded, original, image_name, analyze, restored_result


# Predict for new scans, reuse scores for saved ones
def render_result_panel(
    model, selected_record, uploaded, original, image_name, analyze, restored_result
):
    """Run or restore the prediction and show the result cards."""
    scores = None
    tensor = None
    prediction_result = None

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
                    saved_margin = float(ranked_scores[0] - ranked_scores[1])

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

            # Warn the user when the model is not sure
            if score < UNCERTAIN_BELOW:
                st.warning(
                    "Result uncertain: the top score is low. Check that this is a clear brain MRI image."
                )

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
                recall = dict(zip(CLASS_NAMES, RECALL))
                st.caption(
                    f"On the test set, the model correctly found {recall[prediction]}% of {prediction} images."
                )

            # Save only new analyses, so history has no repeats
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
            st.error(f"MRI analysis failed: {exc}")

    return original, tensor, scores, prediction_result


# Charts under the result
def render_score_charts(scores):
    """Score bar chart and donut."""
    bars, share = st.columns(2, gap="medium")
    with bars, st.container(border=True):
        panel_title("Classification scores", "Score for each of the four classes.")
        st.plotly_chart(chart_scores(scores), width="stretch", config=CHART_CFG)
    with share, st.container(border=True):
        panel_title("Score share", "The same scores as parts of a whole.")
        st.plotly_chart(
            chart_donut(CLASS_NAMES, scores, CLASS_COLORS, f"{np.max(scores) * 100:.1f}%", 290),
            width="stretch",
            config=CHART_CFG,
        )
