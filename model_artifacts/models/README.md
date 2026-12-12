# Model artifacts

The selected trained model is stored here:

- `selected_model.keras` — selected EfficientNetB0 four-class classifier used by the Streamlit dashboard.

The model expects 224 × 224 RGB image tensors in the 0–255 input range and returns four class scores in this order: Glioma, Meningioma, Pituitary Tumor, No Tumor. See `../configs/model_config.json` and `../configs/class_mapping.json` for the accompanying metadata.

Training scripts can also generate baseline/EfficientNet checkpoints, training-history CSV files, and model configuration JSON files. Generated experimental artifacts should be named clearly and should not overwrite the selected model until a deliberate validation-based selection has been made.

The included model is a research artifact, not a clinically validated diagnostic model. Do not redistribute it without first resolving the source dataset's provenance and license.
