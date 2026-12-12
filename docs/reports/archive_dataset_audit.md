# Supplied archive dataset audit

Dataset page: <https://www.kaggle.com/datasets/ahmadnaveedofficial/obex-seeing-beyond-the-scan>

## Summary

The supplied archive was audited for supported image files, decodability, and exact byte-level duplicates. The reported audit found 10,417 readable image files and 7,470 unique SHA-256 contents.

| Folder label | Files |
|---|---:|
| `glioma_tumor` | 2,547 |
| `meningioma_tumor` | 2,712 |
| `pituitary_tumor` | 2,658 |
| `no_tumor` | 2,500 |
| **Total** | **10,417** |

| Audit measure | Result |
|---|---:|
| Readable image files | 10,417 |
| Unique SHA-256 hashes | 7,470 |
| Extra exact duplicate copies | 2,947 |
| Duplicate groups | 2,374 |
| Decode failures reported | 0 |

The archive contains four client-named folders. A byte-identical file has the same SHA-256 hash. The duplicate count is the number of extra copies beyond one copy per unique hash.

## Acceptance decision

The archive has more than 10,000 raw files but fewer than 10,000 unique exact image contents. It therefore **does not satisfy a requirement of at least 10,000 unique images**. The trained model and evaluation in this project were produced using the available 7,470-image duplicate-safe dataset split; this does not remove the dataset requirement gap.

The archive did not provide a verifiable dataset citation, version, license, patient identifiers, acquisition metadata, or source documentation. These remain unresolved. Do not claim that the dataset is licensed for redistribution or that the `client_*` folders represent separate patients.

## Split used for the reported model

After exact duplicate grouping and label-conflict handling, the project split contains:

| Split | Unique images |
|---|---:|
| Train | 5,228 |
| Validation | 1,121 |
| Test | 1,121 |
| **Total** | **7,470** |

The split is stratified and seeded. Exact duplicates are not intentionally distributed across different splits. Patient-level independence is not established.

## Integrity and leakage notes

- The audit reported no unreadable image payloads.
- Exact duplicates exist across the archive, so naive random file splitting could leak identical copies between partitions.
- Near-duplicates (resized, cropped, recompressed, or altered copies) were not comprehensively assessed.
- `client_1` through `client_4` are folder labels only; they are not verified patient IDs.
- Dataset provenance and redistribution permissions must be confirmed with the original provider.

## Recommended actions

1. Obtain the original dataset citation, version, license, and written access/redistribution terms.
2. Confirm whether the academic requirement means raw files or unique independent scans; document the supervisor's decision.
3. If at least 10,000 unique images are mandatory, obtain an appropriately licensed larger dataset and repeat the audit, split, training, and evaluation.
4. If patient IDs are available under suitable privacy controls, create a patient-level split and re-evaluate.
5. Assess near-duplicate and cross-source overlap before making stronger generalization claims.

This report describes the supplied archive audit; it does not establish dataset provenance or clinical suitability.
