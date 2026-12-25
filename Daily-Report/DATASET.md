# NeuroFusion-SZ

**Structural MRI classification for schizophrenia — dataset engineering, QA, and PyTorch pipeline development.**

![Status](https://img.shields.io/badge/Status-Checkpoint%20Reached-brightgreen) ![Framework](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![GPU](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?logo=nvidia&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900)

![Subjects](https://img.shields.io/badge/Subjects-175-blue) ![Slices](https://img.shields.io/badge/Slices-23%2C800-orange) ![SliceSize](https://img.shields.io/badge/Slice%20Size-224x224-purple) ![Training](https://img.shields.io/badge/Training-Not%20Started-red)

---

## Overview

NeuroFusion-SZ investigates whether structural brain MRI contains reproducible patterns associated with schizophrenia. The project treats schizophrenia as a multifactorial, heterogeneous disorder — structural MRI classification is developed as a potential decision-support and biomarker-discovery tool, **not** as a standalone diagnostic replacement for clinical assessment.

| | |
|---|---|
| **Task** | Structural MRI classification for schizophrenia |
| **Dataset** | OpenNeuro `ds000030` |
| **Modality** | T1-weighted structural MRI |
| **Framework** | PyTorch |
| **Compute** | Kaggle Notebooks — Tesla T4, CUDA 12.8 |
| **Storage** | Persistent Kaggle Dataset (`elijahjunior/neurofusion-sz-project`) |

**Current stage:** dataset acquisition, preprocessing, and PyTorch input-pipeline validation are complete. Model training has not yet begun.

---

## Dataset Split Statistics

| | Total | Train | Validation | Test |
|---|---|---|---|---|
| **Slices** | 23,800 | 16,592 (69.7%) | 3,536 (14.9%) | 3,672 (15.4%) |
| **Control** | 17,000 | 11,832 | 2,584 | 2,584 |
| **Schizophrenia** | 6,800 | 4,760 | 952 | 1,088 |

**Class balance:** 71.4% control / 28.6% schizophrenia — imbalanced, addressed with class-weighted loss during training.

> ⚠️ Train/validation/test splits were created with **no subject overlap** — every slice from a given subject stays in exactly one split, preventing data leakage.

---

## What Was Completed

**Project Infrastructure**
- Created `NeuroFusion-SZ` project structure on Kaggle
- Defined schizophrenia-vs-control cohort (175 subjects)
- Established persistent-dataset checkpoint workflow

**Data Acquisition**
- Retrieved and validated OpenNeuro `ds000030` metadata
- Downloaded and validated 175 T1-weighted MRI files
- Created a Kaggle Dataset backup

**Preprocessing**
- MRI preprocessing and intensity normalization
- Subject-level train/validation/test splits (no overlap)
- Extracted 23,800 standardized 224×224 slices

**Validation & QA**
- Built and validated the full slice manifest
- Verified PyTorch `Dataset` and `DataLoader` output shapes and intensity ranges
- Caught and fixed an intensity double-scaling bug (see below)
- Generated 7 publication-ready dataset figures

---

## Engineering Highlight: Intensity Scaling QA

A layered QA check (raw `.npy` → PyTorch `Dataset` → `DataLoader`) caught an unintended double-normalization: MRI slices already scaled to `0.0–1.0` were being passed through an additional `/255` transform inside the DataLoader, compressing the entire intensity range by ~255×. The telltale value — `0.003921568... ≈ 1/255` — confirmed the cause. The pipeline was corrected; the DataLoader now correctly preserves the intended `0.0–1.0` range.

---

## Architecture Note: Persistent Dataset Design

The full dataset (~20GB) is **not** copied into the Kaggle working directory. An earlier attempt via `shutil.copytree` hit `OSError: No space left on device`. The project instead reads slices directly from the persistent Kaggle Dataset mount, keeping the working directory lightweight:

```
Persistent Kaggle Dataset
    ├── data/raw
    ├── data/processed/slices
    ├── data/metadata
    ├── results
    ├── project_manifest.json
    └── checkpoint_status.json
```

> ⚠️ **Kaggle session rule:** `/kaggle/working` is temporary runtime storage. A new/reset session will **not** retain it. Always create a persistent Kaggle Dataset backup before ending a session.

---

## Dataset Figures

> This page and these figures describe the first dataset version (23,800 slices, indices 20–155). Later experiments use v2 (44,800 slices, all 256 per participant). "Spatial Standardization" in the pipeline figure does not mean registration, bias-field correction, skull stripping or physical-voxel resampling. See [data provenance](../research/DATA_PROVENANCE.md).

| | |
|---|---|
| ![Subject cohort distribution](results/figures/06_subject_cohort_distribution.png) | ![Slice class distribution](results/figures/07_slice_class_distribution.png) |
| Subject cohort distribution | Slice-level class distribution |
| ![Dataset split distribution](results/figures/08_dataset_split_distribution.png) | ![Split by diagnosis](results/figures/09_split_by_diagnosis.png) |
| Dataset split distribution | Split by diagnosis |
| ![Representative MRI slices](results/figures/10_representative_mri_slices.png) | ![Preprocessing pipeline](results/figures/11_neurofusion_preprocessing_pipeline.png) |
| Representative MRI slices | Preprocessing pipeline |
| ![Dataset overview](results/figures/12_neurofusion_dataset_overview.png) | |
| Dataset overview | |

---

## Model & Training Status

| Framework | Architecture | Training Status |
|---|---|---|
| PyTorch | CNN (definition pending) | ⏸️ Not started |

> ⚠️ CNN training has **not** been initiated. The next session begins from this protected preprocessing checkpoint — 16,592 train slices are ready for model ingestion.

---

## Errors Encountered & Resolutions

| Issue | Resolution |
|---|---|
| Kaggle runtime volatility (`/kaggle/working` doesn't persist) | Established `checkpoint_status.json` and a persistent Kaggle Dataset backup before every session end |
| `OSError: No space left on device` copying ~20GB dataset | Switched to reading slices directly from the persistent Kaggle Dataset mount instead of duplicating into working storage |
| Intensity double-scaling (`1/255` applied twice) | Identified via layered QA (raw → Dataset → DataLoader); corrected the DataLoader transform |
| Class imbalance (71.4% / 28.6%) | Documented for training phase — class-weighted loss planned; stratified splits preserve group ratios |
| Subject overlap risk across splits | Enforced strict no-overlap policy — verified with a subject-level split audit |

---

## Project Position

**Completed**
- Dataset acquisition (OpenNeuro `ds000030`)
- MRI preprocessing and slice extraction
- Manifest creation and persistent dataset backup
- Dataset restoration and path remapping
- Dataset + intensity QA
- PyTorch `Dataset` and `DataLoader` verification
- Publication figures

**Next**
- CNN architecture definition + forward-pass sanity check
- Training (with class-imbalance handling)
- Validation and test-set evaluation (ROC-AUC, sensitivity, specificity, precision, recall, F1, confusion matrix)
- Grad-CAM explainability
- Subject-level analysis

Full technical logs: [`docs/development-log/`](docs/development-log/)

---

## Tech Stack

Kaggle Notebooks (Tesla T4, CUDA 12.8) · PyTorch · nibabel · nilearn · pandas · scikit-learn

---

<div align="center">

Logged by Elijah · Kaggle Dataset: `elijahjunior/neurofusion-sz-project`

</div>
