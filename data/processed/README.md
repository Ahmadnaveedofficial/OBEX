# Processed data artifacts

This directory is intended for generated dataset-audit outputs, exclusion manifests, metadata, and duplicate-safe split manifests.

Typical outputs include:

- `dataset_audit.json` — per-file audit results, labels, hashes, and exclusions.
- `splits.csv` — deterministic train/validation/test assignment created after duplicate and label-conflict handling.

These files are derived from the raw dataset and should be regenerated when the source dataset or audit logic changes. Do not hand-edit a split manifest after model training. Keep exact duplicates in the same group and keep the test set out of model selection.

The current reported project split contains 5,228 training, 1,121 validation, and 1,121 test images (7,470 unique SHA-256 contents total). Patient-level separation is not established.