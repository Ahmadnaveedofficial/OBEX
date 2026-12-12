# Privacy, Safety, Ethics, and Limitations

## Intended use

OBEX is an educational research prototype demonstrating a deep-learning image-classification pipeline and an interactive Streamlit dashboard. It is not a medical device, has not been clinically validated, and is not intended for diagnosis, screening, triage, treatment selection, or ruling out disease.

## Medical safety

- A predicted class is a model output, not a medical diagnosis.
- Raw softmax scores are not calibrated probabilities of disease.
- Grad-CAM visualizes regions associated with a model score; it does not provide tumor segmentation or prove a clinically meaningful explanation.
- False positives and false negatives are possible. The reported Meningioma recall is 0.653 on the held-out test split.
- A qualified medical professional must interpret MRI scans and make clinical decisions.

## Dataset ethics and provenance

The supplied archive does not contain enough information to verify its original citation, version, license, patient identifiers, or acquisition context. Do not redistribute the archive or model on the assumption that the data is openly licensed. Obtain source documentation and permission from the original provider.

The archive has 7,470 unique exact image contents after duplicate detection, despite containing 10,417 files. Exact duplicate grouping does not establish patient-level independence and does not identify all near-duplicates. The `client_*` folder names are not verified patient IDs.

## Local data storage

The Streamlit app persists analysis history locally:

- `data/app_state.json` stores prediction metadata and relative image paths.
- `data/app_history_images/` stores saved original images and Grad-CAM overlays.
- The app retains up to 100 history records.
- CSV/JSON/ZIP exports can contain filenames, predictions, timestamps, scores, and image files.

Therefore, the statement that uploaded images are never saved would be incorrect for this version of the application. Images associated with saved analysis records are written to the local project directory so that records can be restored after refresh/restart. Keep the project folder private, restrict file permissions, and do not upload identifiable medical images unless authorized.

## Good practices

1. Use only images you are authorized to process.
2. Avoid patient names, IDs, dates of birth, or other identifiers in filenames.
3. Do not commit `data/app_state.json` or `data/app_history_images/` to a public repository.
4. Review exported files before sharing them; remove any sensitive metadata where appropriate.
5. Back up history only to a secure location and delete it when no longer needed.
6. Follow the dataset provider's license, consent, privacy, and redistribution conditions.
7. Do not deploy this prototype in a clinical workflow.

## Research limitations

- Single supplied dataset context; no external cohort validation is documented.
- Unique image count is below the stated 10,000-image threshold.
- Dataset provenance and license unresolved.
- Patient-level split not verified.
- Near-duplicate and source overlap not fully assessed.
- Meningioma recall is lower than the other class recalls.
- No calibration study, prospective study, or clinical validation is documented.

## Responsible communication

When presenting OBEX, describe it as a four-class educational MRI image classifier. Report the held-out test metrics and class-wise weaknesses accurately. Do not describe it as an AI doctor, a tumor detector validated for hospitals, or a replacement for radiologists.

## PDF reports

A downloaded PDF contains the MRI image and file name. Share it only if you are allowed to share that image.