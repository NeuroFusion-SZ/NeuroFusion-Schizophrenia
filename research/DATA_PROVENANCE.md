# Data provenance

## Source

OpenNeuro ds000030, the UCLA Consortium for Neuropsychiatric Phenomics study, collected in the United States. The processed slices are in the Kaggle dataset `elijahjunior/neurofusion-sz-v2`. No MRI data is stored in this repository.

## Cohort construction

The dataset's cohort file records two inclusion criteria: diagnosis of CONTROL or SCHZ, and an available T1-weighted scan. This gave 125 controls and 50 schizophrenia participants. The source has 130 controls and 50 schizophrenia participants; five controls have no T1-weighted scan. The surviving records mention no exclusions for image quality, age, sex, medication or scanner.

From the OpenNeuro `participants.tsv`, the groups differ on several variables that could affect images:

| Variable | Controls (n = 125) | Schizophrenia (n = 50) | Unadjusted p |
|---|---:|---:|---:|
| Scanner 35426 | 23 (18%) | 25 (50%) | < 0.001 |
| Scanner 35343 | 102 (82%) | 25 (50%) | |
| Marked "ghost" in `ghost_NoGhost` | 15 (12%) | 20 (40%) | < 0.001 |
| Male | 66 (53%) | 38 (76%) | 0.006 |
| Age, mean (SD) | 31.5 (8.8) | 36.5 (8.9) | < 0.001 |

Fisher exact tests, and a t test for age. The model has not been checked or adjusted for these differences.

## Preprocessing

From the full-cohort preprocessing cell of the [Day 6 Kaggle notebook](https://www.kaggle.com/code/elijahjunior/reconstructed-cnn-day-6), consistent with the dataset file `v2_preprocessing_spec.json` except where noted:

1. Load the T1-weighted volume and reorient it to the closest canonical orientation.
2. Set non-finite voxels to 0 (the specification says such volumes are rejected).
3. Scale each whole volume to 0–1 by its own minimum and maximum.
4. Extract axial slices, keeping all 256, including empty ones.
5. Resize each slice to 224 × 224 by linear interpolation, clip to 0–1 and save as float32. Height and width are scaled separately, so non-square slices change shape.

**Not in the code, and not to be claimed:** N4 bias-field correction, skull stripping, resampling to a common voxel size, z-score normalization, registration to a template. Earlier versions of the README and dashboard listed the first four in error.

## Gaps

- The preprocessing code is on Kaggle, not in this repository. The saved notebook has no execution counts or outputs, so it does not itself prove which cells ran.
- `📂 notebooks/NeuroFusion-SZ.ipynb` has been an empty placeholder since it was created. No earlier version was found.
- The manifest and split fingerprints prove cohort identity, not that every image byte is unchanged.
- The specification reports a 0–1 range and 224 × 224 shape; training checks both for each slice it loads.
