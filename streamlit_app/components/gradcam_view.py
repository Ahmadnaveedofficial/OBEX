"""Grad-CAM section: overlay, strength slider and PDF download."""

from datetime import datetime

import streamlit as st
from PIL import Image

from components.inference import generate_gradcam
from components.report import build_report
from components.storage import load_history_image, save_app_state, save_history_image
from components.ui import panel_title


# Shows where the model looked
def render_gradcam_section(
    model, original, tensor, image_name, prediction_result, selected_record, restored_result
):
    """Show the Grad-CAM comparison and the PDF report button."""
    st.markdown("### Where the model looked")

    with st.container(border=True):
        panel_title(
            "Grad-CAM",
            "Compare the original MRI with its Grad-CAM overlay.",
        )

        try:
            saved_result = (
                selected_record
                if restored_result and selected_record
                else (st.session_state.last_result or {})
            )
            overlay = None
            if restored_result and str(saved_result.get("overlay_path")).endswith("_cam3.png"):
                overlay = load_history_image(saved_result.get("overlay_path"))

            # Make the heatmap only if we do not have a saved one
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

            # Let the user fade the heatmap in or out
            strength = st.slider("Heatmap strength", 0, 100, 100, step=5, format="%d%%")
            shown = Image.blend(
                original.convert("RGB"), overlay.resize(original.size), strength / 100
            )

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

            # PDF report for this result
            st.download_button(
                "Download PDF report",
                data=build_report(image_name, original, shown, prediction_result),
                file_name="obex_report.pdf",
                mime="application/pdf",
            )

        except Exception as exc:
            st.warning(f"Grad-CAM could not be generated: {exc}")
