# OBEX — Seeing Beyond the Scan

**Brain MRI image classification with deep learning and Grad-CAM**  
**Project type:** Educational / academic research prototype  
**Application:** Streamlit  
**Selected model:** EfficientNetB0  
**Status:** Model, dashboard, persistent analysis history, exports, and user-reported manual application tests are complete.

> **Important medical disclaimer:** OBEX is not a medical device and has not been clinically validated. Its outputs must not be used to diagnose, rule out, or treat a disease. A qualified medical professional must interpret MRI scans.

## 1. Project overview

OBEX is a four-class brain MRI image-classification project. It uses a trained EfficientNetB0 model to produce a score for each supported dataset category and displays the highest-scoring category. The Streamlit dashboard also provides a Grad-CAM visualization to help inspect image regions that influenced the model score.

The four output labels, in model-index order, are:

1. **Glioma**
2. **Meningioma**
3. **Pituitary Tumor**
4. **No Tumor**

The labels describe the dataset classes. They are not clinical conclusions.

## 2. Main features

- Brain MRI image upload and four-class inference.
- 224 × 224 RGB image preprocessing.
- Four raw model scores, predicted label, top score, runner-up, and score margin.
- Grad-CAM heatmap/overlay when the selected model and input support it.
- Original MRI and Grad-CAM comparison.
- Local persistent analysis history across application restarts.
- Clickable **Analysis records** table: selecting a row restores that saved record without running inference again.
- Saved original and overlay images stored locally to support history restoration.
- CSV, JSON, and ZIP export; the ZIP includes available original and Grad-CAM images.
- Overview, MRI Analysis, and About & Limitations pages.
- URL query parameter preserves the selected navigation page on refresh.
- PDF report for the analysis on screen (original image, heatmap at the chosen strength, result and class scores).
- Heatmap strength slider (0–100%).
- "Result uncertain" warning when the top score is below 70% (a chosen threshold, not validated; it does not detect every unsuitable image).
- Overview charts, score charts on the analysis page, and a tabbed About page.
- Medical-use and limitation notices on the About & Limitations page and in the PDF report.

The application stores up to 100 history records in `data/app_state.json`; related saved images are kept in `data/app_history_images/`. See [User Guide](docs/user_guide.md) and [Privacy and Safety](docs/reports/privacy_and_safety.md).

## 3. Model and evaluation summary

The selected artifact is `model_artifacts/models/selected_model.keras`.

| Item | Recorded value |
|---|---:|
| Architecture | EfficientNetB0 transfer learning |
| Input shape | 224 × 224 × 3 |
| Output classes | 4 |
| Trainable model parameters (reported model summary) | 4,054,695 total parameters |
| Best validation accuracy | 88.22% |
| Held-out test accuracy | 87.60% |
| Correct test predictions | 982 / 1,121 |

Per-class test metrics:

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Glioma | 0.895 | 0.905 | 0.900 |
| Meningioma | 0.851 | 0.653 | 0.739 |
| Pituitary Tumor | 0.802 | 0.989 | 0.886 |
| No Tumor | 0.964 | 0.931 | 0.947 |

Meningioma recall is the weakest of the four classes in this evaluation. This is important: overall accuracy alone does not describe class-specific performance. Full interpretation and caveats are in [Model Performance](docs/reports/model_performance.md).

These are results on the project dataset's held-out test split, not clinical performance or a guarantee on new hospitals, scanners, populations, or image formats.

## 4. Dataset audit and split

Dataset: [OBEX | Seeing Beyond the Scan (Kaggle)](https://www.kaggle.com/datasets/ahmadnaveedofficial/obex-seeing-beyond-the-scan)

The supplied archive audit reported:

- 10,417 readable image files across the four expected categories.
- 7,470 unique SHA-256 image contents.
- 2,947 extra exact duplicate copies.
- 2,374 duplicate groups.
- No image decode failures in the audit.

The duplicate-safe split used 7,470 unique images:

| Split | Images |
|---|---:|
| Training | 5,228 |
| Validation | 1,121 |
| Test | 1,121 |
| **Total** | **7,470** |

Exact byte-identical duplicates are grouped before splitting. The available archive does not establish patient identities, so **patient-level separation is not claimed**. Near-duplicate images were not fully assessed. The archive itself did not provide verifiable provenance or license information. It therefore does not meet a requirement of at least 10,000 unique images, even though its raw file count is above 10,000. See [Dataset Audit](docs/reports/archive_dataset_audit.md) and [Dataset Research](docs/reports/dataset_research.md).

## 5. Quick start

### Prerequisites

- Python 3.10–3.12 is recommended; use a TensorFlow-compatible Python/runtime.
- A supported TensorFlow installation.
- The project model artifact at `model_artifacts/models/selected_model.keras`.
- Enough RAM and CPU/GPU resources for TensorFlow model loading and inference.

### Linux setup

Run commands from the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the environment already has the project virtual environment, activate it instead of creating another one.

### Start the dashboard

```bash
./.venv/bin/python -m streamlit run streamlit_app/app.py
```

Alternatively, after activating `.venv`:

```bash
streamlit run streamlit_app/app.py
```

Open the local URL printed by Streamlit in the terminal. Detailed steps and troubleshooting are in [Installation and Setup](docs/installation.md).

## 6. Repository structure

```text
OBEX/
├── README.md
├── requirements.txt
├── .streamlit/config.toml         # App colour theme
├── data/
│   ├── raw/                       # Put authorized source data here; do not commit MRI scans
│   ├── processed/                 # Generated audit/split artifacts
│   ├── app_state.json             # Local saved prediction history
│   └── app_history_images/        # Local saved original/Grad-CAM images
├── model_artifacts/
│   ├── configs/                   # Model and class metadata
│   └── models/                    # selected_model.keras
├── src/
│   ├── data/                      # Dataset audit, split, and input pipeline
│   ├── models/                    # Baseline CNN and EfficientNetB0
│   ├── training/                  # Training entry point and callbacks
│   ├── evaluation/                # Held-out evaluation script
│   ├── explainability/            # Grad-CAM utilities
│   └── utils/                     # Shared class/image configuration
├── streamlit_app/
│   ├── app.py                     # Entry point: page setup and routing
│   └── components/                # Pages, charts, styles, storage and model code
├── kaggle_notebooks/              # Executed combined Kaggle notebook (training and evaluation)
├── tests/                         # Data workflow and history unit tests
└── docs/                          # Architecture, reports, guide, viva and slides outline
```

## 7. Documentation index

- [Installation and Setup](docs/installation.md)
- [Dashboard User Guide](docs/user_guide.md)
- [System Architecture](docs/architecture/system.md)
- [Dataset Audit](docs/reports/archive_dataset_audit.md)
- [Dataset Research](docs/reports/dataset_research.md)
- [Model Training and Performance](docs/reports/model_performance.md)
- [Testing Results](docs/reports/testing_results.md)
- [Privacy, Safety and Limitations](docs/reports/privacy_and_safety.md)
- [Implementation Status](docs/reports/implementation_status.md)
- [Presentation Outline](docs/presentation_outline.md)
- [Viva Notes](docs/viva_notes.md)

## 8. Reproducibility and technical notes

- The project class order is defined in `src/utils/config.py` and mirrored in `model_artifacts/configs/class_mapping.json`.
- The selected model metadata is in `model_artifacts/configs/model_config.json`.
- The training input pipeline resizes images to 224 × 224 RGB and uses train-only augmentation.
- EfficientNet inputs are kept in the 0–255 range expected by the configured Keras EfficientNet implementation.
- The test split is intended for final evaluation, not repeated model tuning.
- Exact duplicates are removed/grouped before splitting; this does not replace patient-level grouping or external validation.

The model config records TensorFlow 2.21.0 for the training export. The local runtime previously used for model checks was TensorFlow 2.22.0. When reproducing, use a compatible TensorFlow/Keras environment and record its exact versions.

## 9. Limitations and responsible use

1. Dataset source, license, patient IDs, acquisition metadata, and complete provenance are not verified from the supplied archive.
2. Exact duplicate detection does not identify every resized, cropped, recompressed, or otherwise near-duplicate image.
3. Patient-level independence cannot be established from the available `client_*` directory names.
4. The evaluation is limited to the available dataset and does not establish external or clinical generalization.
5. Softmax scores are uncalibrated model scores, not clinical probabilities.
6. Grad-CAM highlights regions associated with a model score; it is not segmentation, proof of tumor location, or a medical explanation.
7. The application saves analyzed images locally for history restoration. Users should only process images they are authorized to use and should protect the project directory.

## 10. Project status

The selected model artifact is included in this project archive. The dashboard has been manually exercised by the project owner: the six reported test groups (valid class examples, invalid inputs, history, persistence, and exports) passed. This manual confirmation is distinct from an independent clinical validation. See [Testing Results](docs/reports/testing_results.md).

---

**OBEX — Seeing Beyond the Scan**  
Educational research prototype. Not for clinical diagnosis or treatment decisions.