# OBEX system architecture

## End-to-end workflow

```mermaid
flowchart TD
    A[Authorized brain MRI image dataset] --> B[Dataset audit: decode, class labels, SHA-256]
    B --> C[Resolve exact duplicates and label conflicts]
    C --> D[Stratified train / validation / test manifest]
    D --> E[TensorFlow input pipeline: RGB, resize to 224x224]
    E --> F1[Baseline CNN]
    E --> F2[EfficientNetB0 transfer learning]
    F1 --> G[Compare validation performance]
    F2 --> G
    G --> H[Select model and export Keras artifact + metadata]
    H --> I[Streamlit dashboard]
    I --> J[Four class scores and predicted dataset label]
    I --> K[Grad-CAM heatmap / overlay]
    I --> L[Local persistent history and image files]
    L --> M[Clickable history restoration]
    L --> N[CSV / JSON / ZIP export]
    D --> O[One-time held-out test evaluation]
```

## 1. Data layer

The audit workflow scans supported image files, checks that images can be decoded, maps folder labels to the project's four class names, and computes SHA-256 hashes. Exact duplicate contents are collapsed before splitting. Duplicate groups with conflicting labels are excluded for review by the split workflow.

The supplied archive contained 10,417 readable files and 7,470 unique exact hashes. Its split manifest contains 5,228 training, 1,121 validation, and 1,121 test images. Near-duplicate detection and patient-level separation are not established.

## 2. Preprocessing and training

The TensorFlow pipeline decodes images as RGB, resizes to 224 × 224, and converts pixel values to float tensors. Random rotation, zoom, and contrast augmentation are applied to training batches only. Validation and test batches are not augmented.

Two model approaches are implemented:

- **Baseline CNN:** three convolution / batch-normalization / ReLU / max-pooling blocks, global average pooling, dropout, and a four-unit softmax output.
- **EfficientNetB0:** ImageNet-initialized convolutional backbone, global average pooling, dropout, and a four-class softmax head; the training entry point supports later fine-tuning of the final backbone layers.

Model selection is based on validation results. The selected artifact in this archive is EfficientNetB0. The held-out test metrics are reported in `../reports/model_performance.md`.

## 3. Inference layer

The Streamlit app loads `model_artifacts/models/selected_model.keras` and its configuration. It converts an uploaded image to RGB, resizes it to the model input size, obtains four class scores, and displays the highest-scoring class. The score values are not calibrated clinical probabilities.

## 4. Explainability layer

Grad-CAM uses gradients for a target class and convolutional feature maps to create a heatmap/overlay. It is a model-inspection aid only. It does not outline a tumor, establish pathology, or prove that the model used clinically meaningful evidence.

## 5. Application persistence and exports

The dashboard provides three pages: Overview, MRI Analysis, and About & Limitations. Analysis history is persisted locally in `data/app_state.json`; original images and Grad-CAM overlays are stored under `data/app_history_images/`. The app retains up to 100 records. Selecting a row in the Analysis records table restores that saved result and its images without repeating model inference.

Users can export history as CSV or JSON, or as a ZIP containing those metadata files and available saved images. Clearing history removes the saved record data and associated images managed by the app. These are local files; protect them as potentially sensitive data.

## 6. Trust boundaries and limitations

The supplied `client_*` folder names do not establish patient identity. Exact-hash grouping reduces one form of data leakage but does not prove patient-level independence. Dataset provenance/license remain unresolved. The dashboard is an educational research prototype and must not be used for medical decisions.

## Report output

The dashboard builds a one-page PDF in memory with Pillow from the original image, the blended Grad-CAM image and the scores. Scores below 0.70 are flagged as uncertain.