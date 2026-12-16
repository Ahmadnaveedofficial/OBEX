"""Saved history: summary, charts, records table and export."""

import csv
import io
import json
import zipfile

import streamlit as st

from components.charts import CHART_CFG, chart_session_counts, chart_session_trend
from components.storage import HISTORY_IMAGES_DIR, ROOT, save_app_state
from components.ui import metric_card, panel_title


# Everything about past analyses
def render():
    """Saved history below the analyzer."""
    st.markdown("### Saved history")

    history = st.session_state.history

    if history:
        # Quick summary numbers
        total = len(history)

        distinct = len(set(item["Prediction"] for item in history))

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
            # The table shows only the easy to read columns
            visible_columns = ["File", "Prediction", "Top score", "Time"]
            visible_history = [
                {key: item.get(key, "") for key in visible_columns} for item in history
            ]
            st.caption(
                "Click any row to open that saved analysis above. The saved prediction is restored; the model is not run again."
            )
            st.dataframe(
                visible_history,
                width="stretch",
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="obex_analysis_records_table",
            )

            # Build export files
            # Collect full details for the export files
            export_records = []
            for item in history:
                export_records.append(
                    {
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
                    }
                )

            # CSV version
            csv_buffer = io.StringIO()
            csv_fields = [
                "record_id",
                "filename",
                "prediction",
                "top_raw_score",
                "runner_up",
                "margin",
                "class_scores",
                "timestamp",
                "original_image",
                "gradcam_overlay",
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

            # ZIP with both files and the images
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
                            if (
                                image_path.is_relative_to(HISTORY_IMAGES_DIR.resolve())
                                and image_path.is_file()
                            ):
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

            # Delete the saved images and records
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
                            if (
                                image_path.is_relative_to(HISTORY_IMAGES_DIR.resolve())
                                and image_path.is_file()
                            ):
                                image_path.unlink()
                        except OSError:
                            pass

                # Reset everything after deleting the images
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
