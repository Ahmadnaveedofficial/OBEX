# OBEX implementation status

**Updated:** 2026-12-12  
**Scope:** Status of the project files and application workflow represented in the supplied project archive, combined with the project owner's latest manual test confirmation. This is not a clinical validation statement.

## Phase status

| Phase | Component | Status | Evidence / notes |
|---|---|---|---|
| 1 | Project structure and environment | Complete for current prototype | Source modules, requirements, selected model, Streamlit app, and documentation are present. Local runtime checks previously used TensorFlow 2.22.0. |
| 2 | Dataset audit | Completed with limitation | 10,417 readable files, 7,470 unique SHA-256 contents, 2,947 extra exact copies, and 0 reported decode failures. Unique count is below 10,000; provenance/license and patient IDs unresolved. |
| 3 | Data preparation and splitting | Completed for current dataset | Duplicate-safe stratified split: 5,228 train, 1,121 validation, 1,121 test. Exact hashes grouped; patient-level separation not claimed. |
| 4 | Baseline CNN | Implemented and trained | Baseline best validation accuracy reported as 71.19%. |
| 5 | EfficientNetB0 transfer learning | Trained and selected | Best validation accuracy reported as 88.22%; selected artifact is `selected_model.keras`. |
| 6 | Held-out model evaluation | Completed | Test accuracy 87.60%, 982/1,121 correct. Per-class precision/recall/F1 in `model_performance.md`. |
| 7 | Grad-CAM | Implemented and exercised | Grad-CAM overlays were generated and displayed in the dashboard during prior project checks. It is an inspection aid, not segmentation. |
| 8 | Streamlit dashboard | Implemented | Overview, MRI Analysis, and About & Limitations pages; image upload, score display, Grad-CAM, local history, row selection, exports. |
| 9 | Persistent analysis history | Implemented and manually checked | `data/app_state.json` plus `data/app_history_images/`; up to 100 records. Selected row restores saved details without inference. |
| 10 | Export functionality | Implemented and manually checked | CSV, JSON, and ZIP + images exports. |
| 11 | Application testing | Manual test groups reported passed | Owner reported six groups passed on 2026-12-12. See `testing_results.md` and `frontend_test_plan.md`. |
| 12 | Documentation | Updated in this documentation pass | Root README and all existing Markdown guides/reports updated; additional setup, user, performance, testing, and safety guides added. |

## Notebook requirement change

Only the combined notebook `kaggle_notebooks/obex-brain-tumor-classification.ipynb` is used. The separate notebooks 01-08 are no longer required.

## Dashboard update

The interface was redesigned and now includes charts, a tabbed About page, a heatmap strength slider, a PDF report and a low-score warning.

## Still pending

- Final report, screenshots and presentation slides.

## Model results summary

| Metric | Result |
|---|---:|
| Baseline best validation accuracy | 71.19% |
| EfficientNetB0 best validation accuracy | 88.22% |
| Selected model test accuracy | 87.60% |
| Correct test samples | 982 / 1,121 |

Meningioma recall is 0.653, the weakest class recall in the reported test evaluation. Do not hide this limitation behind overall accuracy.

## Current limitations and open academic items

1. The supplied archive has 7,470 unique exact hashes, not 10,000 unique images.
2. Dataset citation, version, license, and redistribution permission have not been verified from the archive itself.
3. Patient-level separation cannot be confirmed from `client_*` folder labels.
4. Near-duplicate and cross-source overlap analysis is incomplete.
5. No external cohort or clinical validation is documented.
6. Meningioma recall requires investigation and likely further data/model work.
7. The local app stores analysis images and metadata; users must protect the project data folder.

## Verification notes

- The selected Keras model artifact and model configuration are included in the project archive.
- The model metadata records EfficientNet, 224 × 224 input, four class names, 0–255 input scale, and TensorFlow 2.21.0 for the export.
- Previous local checks reported TensorFlow 2.22.0, successful model loading/dummy prediction, successful Grad-CAM generation, and 2/2 data workflow unit tests passing (7/7 tests pass as of 2026-12-12).
- The project owner subsequently confirmed all six manual application test groups passed.
- Hand-selected sample images are smoke tests; they do not replace held-out test evaluation or external validation.

## Recommended next academic steps

- Resolve dataset provenance and licensing with the original supplier.
- If required, acquire at least 10,000 unique images and rerun audit, split, training, and evaluation.
- Investigate Meningioma recall and inspect class-wise errors.
- Obtain patient-level grouping information if available and evaluate with patient-level splits.
- Perform external validation before any real-world or clinical claims.