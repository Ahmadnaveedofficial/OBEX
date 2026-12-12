# OBEX Testing Results

**Manual test confirmation date:** 2026-12-12  
**Confirmation source:** Project owner tested the local Streamlit application and reported that all test groups passed.

## Automated tests (2026-12-12)

`python -m unittest discover -s tests` ran 7 tests, all passed. They cover the data audit and duplicate-safe split, corrupt and unsupported files in the audit, saving and loading history, the 100-record limit, a damaged state file, and missing, corrupt or out-of-project history images.

Not covered automatically (still manual): the upload screen, model inference, Grad-CAM, row selection and exports.

The PDF report, heatmap slider and uncertain-result warning were added after the manual test groups below and are not covered by the automated tests.

## 1. Manual application smoke tests

| # | Test | What was checked | Result |
|---:|---|---|---|
| 1 | MRI upload and prediction | Valid image upload, prediction output, original image display, and Grad-CAM display | Passed (owner-reported) |
| 2 | Four output categories | Representative examples for Glioma, Meningioma, Pituitary Tumor, and No Tumor | Passed (owner-reported) |
| 3 | Invalid image handling | Unsupported/corrupt input handling without breaking the application | Passed (owner-reported) |
| 4 | History record selection | Clicking a record restores the corresponding saved details | Passed (owner-reported) |
| 5 | Persistence | Saved records remain available after browser refresh | Passed (owner-reported) |
| 6 | Exports | CSV, JSON, and ZIP downloads work | Passed (owner-reported) |

These are application workflow checks, not a statistical assessment of model correctness.

## 2. Previously recorded technical checks

The project work log reports:

- Model input shape `(None, 224, 224, 3)` and output shape `(None, 4)`.
- Model loading and dummy prediction completed successfully.
- Grad-CAM generated successfully for checked examples.
- Data workflow unit tests: 2/2 passed.
- Python compile checks passed for project source, Streamlit app, and tests.

These checks were recorded during earlier project work. Re-run them in the final submission environment if fresh reproducibility evidence is required.

## 3. Sample image smoke checks

Four previously tested sample images produced the expected dataset labels. Their observed top scores were:

| Sample category | Observed top score |
|---|---:|
| Glioma | 64.58% |
| Meningioma | 94.95% |
| Pituitary Tumor | 66.24% |
| No Tumor | 99.05% |

These four examples are not a representative test set and must not be presented as model accuracy. The quantitative held-out test result is 87.60% (982/1,121), with per-class metrics in `model_performance.md`.

## 4. Remaining quality-assurance recommendations

- Re-run automated tests from a clean environment before release.
- Preserve the exact dependency versions used for the final demonstration.
- Inspect the actual contents of downloaded CSV, JSON, and ZIP files.
- Back up `data/app_state.json` and `data/app_history_images/` before replacing or moving the project directory.
- Test with a fresh copy of the project and a clean browser session.
- Do not interpret passing software tests as clinical validation.