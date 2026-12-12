# Installation and Setup Guide

## Requirements

- Linux, macOS, or Windows with a compatible Python environment.
- Python version supported by the selected TensorFlow release (Python 3.10–3.12 is a practical target; verify TensorFlow's compatibility for the exact platform).
- Project dependencies from `requirements.txt`.
- The selected model at `model_artifacts/models/selected_model.keras`.

## Linux installation

From the OBEX project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `.venv` already exists, activate it rather than creating a second environment.

## Verify the model artifact

```bash
ls -lh model_artifacts/models/selected_model.keras
cat model_artifacts/configs/model_config.json
cat model_artifacts/configs/class_mapping.json
```

The app expects four outputs in this order: Glioma, Meningioma, Pituitary Tumor, No Tumor. The configured image input is 224 × 224 RGB.

## Launch the dashboard

Using the project virtual environment directly:

```bash
./.venv/bin/python -m streamlit run streamlit_app/app.py
```

Or activate the environment first and run:

```bash
streamlit run streamlit_app/app.py
```

Streamlit prints a local address in the terminal. Open that address in a browser. Stop the server with `Ctrl+C` in the terminal.

## Common troubleshooting

### `ModuleNotFoundError`

Activate the intended `.venv` and install the requirements in that same environment:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Model file missing

Confirm that `model_artifacts/models/selected_model.keras` exists and that the command is being run from the project root. Do not rename or move the model without updating the app configuration.

### TensorFlow cannot initialize CUDA

If TensorFlow cannot initialize a CUDA device, it may fall back to CPU if the installed build and environment support CPU execution. This can be slower but is not automatically a model error. Check the complete log before deciding whether execution failed.

### Port already in use

Stop the other Streamlit process or start on another port:

```bash
./.venv/bin/python -m streamlit run streamlit_app/app.py --server.port 8502
```

### History does not appear

Check that the project process can read and write `data/app_state.json` and `data/app_history_images/`. Avoid deleting these files if you want to preserve saved analyses. Back them up before moving or replacing the project folder.

### Model loading or Grad-CAM error

Capture the full terminal traceback and note the TensorFlow/Keras versions. Do not interpret a failed Grad-CAM overlay as proof that the prediction itself is invalid; the dashboard reports visualization issues separately where possible.

## Version note

`model_artifacts/configs/model_config.json` records TensorFlow 2.21.0 for the model export. The previously checked local runtime used TensorFlow 2.22.0. TensorFlow/Keras compatibility can change between releases, so record the exact runtime versions used for any reproduction or retraining.
