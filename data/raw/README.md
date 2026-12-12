# Raw dataset directory

Place an authorized and documented brain MRI dataset here, or set the dataset root explicitly when running the audit/split workflow.

Expected class-folder names:

- `glioma_tumor`
- `meningioma_tumor`
- `pituitary_tumor`
- `no_tumor`

Nested source/client directories are supported by the audit workflow. Keep the original source structure where possible so that provenance can be traced.

**Do not commit or distribute raw MRI images in this repository.** Confirm dataset citation, license, access terms, and privacy permissions before use. Directory names such as `client_1` are not proof of patient identity or patient-level independence.