# Model Training and Performance Report

## 1. Objective

The project compares a compact baseline convolutional neural network with an EfficientNetB0 transfer-learning model for four-way classification of brain MRI images into the dataset labels Glioma, Meningioma, Pituitary Tumor, and No Tumor.

## 2. Dataset used

The supplied archive audit reported 10,417 readable files but only 7,470 unique SHA-256 contents after exact duplicate detection. The duplicate-safe split used:

| Partition | Images |
|---|---:|
| Training | 5,228 |
| Validation | 1,121 |
| Test | 1,121 |
| **Total** | **7,470** |

Exact duplicate hashes are kept within one partition. Patient-level grouping is not verified, and near-duplicate assessment is incomplete. Dataset provenance and license are unresolved; see `archive_dataset_audit.md`.

Dataset: [OBEX on Kaggle](https://www.kaggle.com/datasets/ahmadnaveedofficial/obex-seeing-beyond-the-scan)

## 3. Input pipeline

- Decode supported image files as three-channel RGB.
- Resize to 224 × 224 pixels.
- Convert to floating-point tensor values.
- Apply random rotation, zoom, and contrast augmentation to training batches only.
- Keep validation and test data unaugmented.
- Use the stable class-index order: Glioma (0), Meningioma (1), Pituitary Tumor (2), No Tumor (3).

## 4. Model approaches

### Baseline CNN

The baseline contains three convolutional blocks. Each block uses convolution, batch normalization, ReLU, and max pooling. Global average pooling, dropout, and a four-unit softmax classification layer follow.

Reported best validation accuracy: **71.19%**.

### EfficientNetB0 transfer learning

The selected transfer model uses an ImageNet-initialized EfficientNetB0 backbone without its original top classifier. A global-average-pooling layer, dropout, and a four-unit softmax head produce the OBEX class scores. The training workflow supports fine-tuning the final backbone layers with a smaller learning rate.

Reported best validation accuracy: **88.22%**.

EfficientNetB0 was selected based on validation performance. The selected artifact is `model_artifacts/models/selected_model.keras`.

## 5. Held-out test performance

The selected model achieved **87.60% test accuracy**, correctly classifying **982 of 1,121** held-out test images.

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Glioma | 0.895 | 0.905 | 0.900 |
| Meningioma | 0.851 | 0.653 | 0.739 |
| Pituitary Tumor | 0.802 | 0.989 | 0.886 |
| No Tumor | 0.964 | 0.931 | 0.947 |

### Interpretation

- No Tumor has the strongest reported precision and F1-score.
- Pituitary Tumor has the strongest recall (0.989), but lower precision (0.802) indicates that some predicted Pituitary Tumor cases may be incorrect.
- Meningioma has the lowest recall (0.653) and F1-score (0.739), making it the clearest class-specific weakness in this evaluation.
- Overall accuracy should be interpreted alongside class-wise precision, recall, and F1.

### Confusion matrix (test set, 1,121 images)

| Actual \ Predicted | Glioma | Meningioma | Pituitary Tumor | No Tumor |
|---|---:|---:|---:|---:|
| Glioma | 316 | 17 | 13 | 3 |
| Meningioma | 32 | 160 | 47 | 6 |
| Pituitary Tumor | 1 | 2 | 264 | 0 |
| No Tumor | 4 | 9 | 5 | 242 |

![Confusion matrix](confusion_matrix.png)

### Model weaknesses

- **Meningioma:** only 160 of 245 correct (recall 0.653). 47 were predicted as Pituitary Tumor and 32 as Glioma.
- **Pituitary Tumor precision:** 0.802, mostly because Meningioma images are predicted as this class.
- **Possible next steps (not tried):** class weights, fine-tuning more layers, and reviewing misclassified Meningioma images, judged on the validation set only.

## 6. Model artifact details

- Artifact: `model_artifacts/models/selected_model.keras`
- Architecture: EfficientNetB0 transfer learning
- Input: 224 × 224 × 3
- Output: four class scores
- Total parameter count previously inspected: 4,054,695
- Model configuration records TensorFlow 2.21.0 and ImageNet weights.

The local runtime used for previous checks reported TensorFlow 2.22.0. Record exact environment versions when reproducing the experiment.

## 7. Limitations

1. The dataset contains 7,470 unique exact image contents, below a 10,000 unique-image threshold.
2. Dataset provenance and license are not verified from the supplied archive.
3. Patient-level split independence is not established.
4. Exact hash deduplication does not eliminate all near-duplicate or source overlap risks.
5. The test set comes from the same supplied dataset context; external generalization is unknown.
6. Softmax scores are not calibrated clinical probabilities.
7. No prospective, clinical, or external-hospital validation is documented.

## 8. Conclusion

EfficientNetB0 outperformed the baseline CNN on validation accuracy and achieved 87.60% accuracy on the project's held-out test split. Class-wise results show a meaningful Meningioma recall weakness that should be investigated. These results support an educational machine-learning demonstration only; they do not establish clinical reliability or readiness for deployment.
