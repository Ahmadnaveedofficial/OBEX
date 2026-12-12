# OBEX presentation outline

Suggested 10–12 minute presentation. Use screenshots and charts generated from the actual project; do not fabricate outputs.

## Slide sequence

1. **Title and scope** — OBEX: Seeing Beyond the Scan; educational brain MRI classification prototype.
2. **Problem statement** — demonstrate an image-classification workflow for four dataset labels; clarify that this is not a diagnostic system.
3. **Objectives** — audit data, prevent exact-duplicate leakage, train and compare models, evaluate on held-out data, provide an interactive interface, and inspect model attention with Grad-CAM.
4. **Dataset and audit** — 10,417 files, 7,470 unique SHA-256 contents, 2,947 extra exact copies, 0 decode failures in the audit. Explain why raw file count is not unique-image count and disclose unresolved provenance/license.
5. **Preprocessing and split** — RGB, 224 × 224, train-only augmentation, exact duplicate handling, stratified split: 5,228 train / 1,121 validation / 1,121 test. State that patient-level separation is not verified.
6. **Baseline CNN** — convolution blocks, batch normalization, ReLU, pooling, global average pooling, dropout, and four-class output.
7. **EfficientNetB0** — ImageNet initialization, frozen feature extractor and classification head, optional fine-tuning; validation accuracy 88.22%.
8. **Final evaluation** — held-out test accuracy 87.60% (982/1,121); show class precision/recall/F1 from `docs/reports/model_performance.md`. Emphasize Meningioma recall 0.653.
9. **Explainability** — show an actual Grad-CAM output; explain that it indicates score-associated regions, not segmentation or clinical reasoning.
10. **Dashboard demonstration** — Overview, MRI Analysis, image upload, scores, original/overlay comparison, Analysis records row selection, persistent history, and CSV/JSON/ZIP export, PDF report, heatmap strength slider and the low-score warning.
11. **Testing and limitations** — report the six manual test groups as user-confirmed; explain dataset and clinical limitations.
12. **Conclusion and future work** — improve dataset provenance and patient-level grouping, test on independent external data, investigate Meningioma recall, calibrate scores, and pursue appropriate clinical validation before any medical use.

## Results to include

| Metric | Result |
|---|---:|
| Best validation accuracy | 88.22% |
| Held-out test accuracy | 87.60% |
| Correct test predictions | 982 / 1,121 |
| Lowest class recall | Meningioma: 0.653 |

Use the class metrics table in `reports/model_performance.md`. Use `reports/confusion_matrix.png` for the confusion matrix. Do not claim external validation or patient-level splitting.

## Demo checklist

- Start the Streamlit app from the project root.
- Show the three navigation pages.
- Upload an authorized sample MRI and show the predicted dataset label and four scores.
- Show Grad-CAM alongside the original image.
- Click an existing Analysis records row and demonstrate restoration without a new prediction.
- Refresh the browser and show that history remains.
- Demonstrate CSV, JSON, and ZIP exports.
- Finish with the non-clinical disclaimer and limitations.