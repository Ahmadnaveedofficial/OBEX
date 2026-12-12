# Dataset research and collection status

## Purpose

The project needs a documented brain MRI dataset with the four required categories and enough unique, usable images. Raw file count alone is insufficient: duplicates, class-label conflicts, provenance, licensing, and patient/source overlap must also be considered.

## Dataset used by this project

[OBEX | Seeing Beyond the Scan (Kaggle)](https://www.kaggle.com/datasets/ahmadnaveedofficial/obex-seeing-beyond-the-scan)

## Candidate review

| Candidate | Reported scale / classes | Access and license notes | Assessment |
|---|---|---|---|
| Supplied archive | 10,417 files; 7,470 unique exact hashes; four expected categories | Archive itself has no verified citation or license metadata | Used for current project pipeline/model work, but below a 10,000 unique-image threshold and provenance remains unresolved |
| Brain MRI ND-5 | 17,888 reported images; Glioma, Meningioma, Pituitary, No Tumor | Arché Lab page reports academic access by request and CC BY 4.0; DOI 10.21227/q2vt-tf46 | Potential larger source; request access and independently audit duplicates, source overlap, labels, and license conditions |
| Zenodo Brain Tumor MRI Dataset | 7,022 reported images; four categories | DOI 10.5281/zenodo.7786009; record lists CC BY 4.0 | Traceable candidate, but reported count is below 10,000 |
| Kaggle Brain Tumor MRI Dataset by Masoud Nickparvar | About 7,200 images in public descriptions | Verify current dataset version, license, and exact file contents directly on Kaggle | Candidate for comparison only; count below 10,000 and duplicate/source overlap concerns require fresh audit |

## Recommendation

The supplied archive supports implementation and experimentation but should not be represented as satisfying a 10,000-unique-image requirement. Request access to Brain MRI ND-5 or another documented dataset, then verify the package version, license, unique image count, label conflicts, near-duplicates, and patient/source overlap. Do not pad the dataset by copying images.

If the requirement cannot be met, obtain written academic supervisor approval to revise it and state the actual unique count transparently.

## Sources consulted in the earlier research notes

- Arché Lab, [Brain MRI ND-5 dataset page](https://www.archelab.org/datasets/brain-mri-nd-5), reported count, source list, access instructions, and license statement.
- Zenodo, [Brain Tumor MRI Dataset record](https://zenodo.org/records/7786009), dataset composition and license metadata.
- Kaggle, [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset). Check the live record for current metadata before use.
- [Research paper describing a multi-class MRI collection](https://www.mdpi.com/2673-4591/163/1/112).

These references describe candidate datasets only. They do not prove that the supplied archive came from any of them or that the supplied archive is licensed for redistribution.
