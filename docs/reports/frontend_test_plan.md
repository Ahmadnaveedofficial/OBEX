# Frontend and integration test plan

This file defines the main manual test cases for the current Streamlit application. The project owner reported that all six test groups below passed on 2026-12-12. This is a manual application smoke-test report, not independent clinical validation or a substitute for automated regression testing.

| Test group | Procedure | Expected result | Reported status |
|---|---|---|---|
| Valid MRI upload and inference | Upload a valid supported MRI image | Image preview, four class scores, predicted dataset label, and Grad-CAM when supported | Passed |
| Four class sample checks | Test representative examples for Glioma, Meningioma, Pituitary Tumor, and No Tumor | Dashboard completes analysis and displays result for each sample | Passed |
| Invalid input handling | Try unsupported and/or unreadable image files | User-facing validation/error; app remains usable | Passed |
| Analysis history and row selection | Generate records and click different rows in Analysis records | The selected record's saved image and details are restored; inference is not repeated | Passed |
| Persistence after refresh | Refresh the browser and inspect saved history | Previously saved records remain available | Passed |
| Export downloads | Download CSV, JSON, and ZIP exports | Files download successfully and include the expected history data; ZIP includes available images | Passed |

## Additional checks to retain for future regression runs

- Start the app from the documented project root and verify the model-ready status.
- Verify the active page is retained after browser refresh.
- Confirm image preprocessing remains RGB and 224 × 224, matching the model metadata.
- Confirm class order remains Glioma, Meningioma, Pituitary Tumor, No Tumor.
- Check behavior if the model artifact is missing or cannot load.
- Check older history records that may contain summary fields only.
- Confirm clear-history removes the app-managed saved records and associated image files.
- Re-open exported CSV/JSON and inspect ZIP contents rather than checking only that a download was triggered.

## Automated test distinction

The project's data-workflow unit tests cover image auditing, duplicate-safe splitting, corrupt and unsupported files, and history save/load. The run on 2026-12-12 passed 7/7. Manual sample images are smoke tests only; they do not estimate generalization accuracy. Quantitative model performance must be reported from the held-out test evaluation in `model_performance.md`.
