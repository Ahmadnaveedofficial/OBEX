# OBEX Dashboard User Guide

## Before you begin

Start the application using the commands in [Installation and Setup](installation.md). The model file must be present at `model_artifacts/models/selected_model.keras`.

OBEX is an educational research prototype. Do not upload identifiable medical data unless you have permission and understand that analyzed images are saved locally for history restoration. Do not use its outputs for diagnosis or treatment decisions.

## Navigation

The sidebar contains three pages:

- **Overview** — project summary, model/class information, and dashboard introduction.
- **MRI Analysis** — image upload, prediction, scores, Grad-CAM, analysis history, and exports.
- **About & Limitations** — technical information, intended scope, and limitations.

The selected page is reflected in the URL query parameter so a browser refresh can restore the current page.

## Analyze an MRI image

1. Open **MRI Analysis**.
2. Select an image file supported by the uploader.
3. The app converts the image to RGB and resizes it to the model input dimensions.
4. The model returns four class scores.
5. The dashboard displays the highest-scoring dataset category, the score distribution, and related details.
6. When Grad-CAM can be generated, inspect the overlay beside the original MRI image.

The available labels are Glioma, Meningioma, Pituitary Tumor, and No Tumor. A displayed score is a raw model score, not a calibrated clinical probability.

## Understand Grad-CAM

Grad-CAM highlights regions associated with the selected class score. It is useful for inspecting model behavior, but it does not provide tumor segmentation, identify an exact tumor boundary, or prove a medical finding. Image artifacts and model bias can affect the heatmap.

## Analysis records and saved history

After an analysis, the app stores a record locally. The current implementation retains up to 100 records.

- Metadata is stored in `data/app_state.json`.
- Saved original MRI images and Grad-CAM overlays are stored in `data/app_history_images/`.
- The **Analysis records** table displays filename, prediction, top score, and time.
- Click a row to restore that record's saved image, prediction details, scores, and overlay where available.
- Restoring a record does not run the model again.
- Older records that lack saved score/image details may only show the summary information that was originally stored.

Do not delete or move the state JSON or history image folder if you want saved records to remain available. Back up both when moving the project to another computer.

## Export analysis history

The dashboard provides three export actions:

- **Export CSV** — tabular metadata for saved records; class score arrays are serialized in a field.
- **Export JSON** — structured records including IDs, filenames, predictions, scores, timestamps, and saved-image relative paths.
- **Export ZIP + images** — a ZIP containing CSV and JSON metadata plus available original and Grad-CAM image files.

The exported metadata may contain filenames and local relative paths. Review exports before sharing them.

## Clear saved history

Use **Clear saved history** only when you intend to remove the locally stored analysis history. The app also attempts to remove the original and overlay image files associated with those records. Export or back up any records you need first.

## Troubleshooting

- If the model is missing, verify the path under `model_artifacts/models/`.
- If an image cannot be read, try a valid supported image file.
- If prediction works but Grad-CAM fails, note the visualization error separately; it does not necessarily mean model inference failed.
- If saved records disappear, check that the app is running from the expected project directory and that the `data/` directory is writable.

## Analysis page extras

- **Heatmap strength:** 0% shows the original scan and 100% the full Grad-CAM overlay.
- **Download PDF report:** saves the analysis on screen. For an older record, select its row first. The history ZIP does not include PDF reports.
- **Result uncertain:** shown when the top score is below 70%. The threshold is a practical choice and has not been validated. A non-MRI image can still receive a high score.