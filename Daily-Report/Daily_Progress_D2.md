# 📓 Daily Research Log — NeuroFusion-SZ — Day 2 & 3

**Date:** August 22, 2026 to August 23, 2026
**Status:** ✅ Checkpoint Reached — Dataset & PyTorch Pipeline Ready
**Stage:** Dataset Engineering and Model-Readiness
**Next Stage:** PyTorch CNN training pipeline

![Status](https://img.shields.io/badge/Status-Checkpoint%20Reached-brightgreen) ![Framework](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Subjects](https://img.shields.io/badge/Subjects-175-blue) ![Slices](https://img.shields.io/badge/Slices-23%2C800-orange) ![Training](https://img.shields.io/badge/Training-Not%20Started-red)

---

## 1. Project Overview

NeuroFusion-SZ is a neuroimaging machine-learning project investigating structural MRI patterns associated with schizophrenia. It is deliberately developed as a multifactorial neuroimaging investigation rather than assuming schizophrenia has a single structural cause — structural MRI classification is treated as a potential decision-support and research tool, not a standalone diagnostic replacement for clinical assessment.

Today's stage focused on building a reproducible, quality-controlled MRI data pipeline before model training begins.

---

## 2. Dataset Status

The persistent Kaggle dataset was successfully restored and verified.

**Kaggle Dataset:** `elijahjunior/neurofusion-sz-project`

| | |
|---|---|
| Subjects | 175 |
| Total MRI slice observations | 23,800 |
| CONTROL slices | 17,000 (71.4%) |
| SCHZ slices | 6,800 (28.6%) |

Class distribution is imbalanced and will be handled during model development.

---

## 3. Dataset Split

| Split | Total | CONTROL | SCHZ |
|---|---|---|---|
| Train | 16,592 | 11,832 | 4,760 |
| Validation | 3,536 | 2,584 | 952 |
| Test | 3,672 | 2,584 | 1,088 |

Split-by-diagnosis structure was verified against the manifest.

---

## 4. MRI Slice Structure

- **Shape:** 224 × 224
- **dtype:** float32
- **Range:** 0.0 – 1.0

A representative slice was independently loaded and verified directly from the persistent dataset:

```
Subject: sub-10958
Slice: 20
Shape: (224, 224)
Dtype: float32
Minimum: 0.0
Maximum: 1.0
Mean: 0.055206325
```

---

## 5. Persistent Dataset Architecture

A major infrastructure decision was made today: **the full dataset is not copied into `/kaggle/working`.** The persistent Kaggle Dataset is used directly as the storage layer:

```
Persistent Kaggle Dataset
    ├── data/raw
    ├── data/processed/slices
    ├── data/metadata
    ├── results
    ├── project_manifest.json
    └── checkpoint_status.json
```

The notebook uses lightweight working files and reads MRI data directly from the persistent dataset, avoiding the temporary working-disk quota entirely.

---

## 6. Storage Problem Discovered and Resolved

An attempt to restore the complete dataset using `shutil.copytree(BACKUP_ROOT, PROJECT_ROOT)` failed:

```
OSError: [Errno 28] No space left on device
```

**Cause:** the persistent dataset is ~20GB; the Kaggle working environment has limited temporary storage.

**Resolution:** switched to a lightweight workspace architecture — read directly from the persistent dataset instead of copying it wholesale.

---

## 7. Persistent Slice Path Remapping

The restored manifest originally contained stale paths (`/kaggle/working/NeuroFusion-SZ/data/processed/slices/...`) that no longer existed in the new lightweight workspace. Paths were remapped to the persistent dataset location (`/kaggle/input/datasets/elijahjunior/neurofusion-sz-project/`). A 20/20 sample-path verification completed successfully after remapping.

---

## 8. Intensity QA — Bug Found and Corrected

A direct NumPy check confirmed correctly normalized slices (`0.0 – 1.0`). However, the first PyTorch `DataLoader` test produced:

```
Image minimum: 0.0
Image maximum: 0.003921568859368563
```

**Diagnosis:** `0.003921568... ≈ 1/255`. The already-normalized `0–1` data was being passed through an additional `/255`-style scaling transform inside the DataLoader — compressing the entire intensity range ~255×.

**Fix:** corrected the PyTorch preprocessing pipeline so normalized slices remain in the intended `0.0 – 1.0` range. Verified after the fix:

```
Image batch shape: torch.Size([32, 1, 224, 224])
Image dtype: torch.float32
Image minimum: 0.0
Image maximum: 1.0
Image mean: 0.17311154305934906
```

This was not a failure of the underlying data — the raw `.npy` files were correct throughout. The bug was introduced between NumPy and PyTorch, and was only caught because QA was performed in layers: raw `.npy` → `Dataset` → `DataLoader`.

This QA layer was run specifically because of the cross-machine migration (switching work computers and re-uploading the dataset as a persistent Kaggle Dataset) — a known point where silent normalization or scaling bugs can be introduced even when the underlying data itself is untouched.

---

## 9. PyTorch Dataset & DataLoader Verification

| | |
|---|---|
| Train dataset | 16,592 |
| Validation dataset | 3,536 |
| Test dataset | 3,672 |

DataLoader sanity check:

```
Image batch shape: torch.Size([32, 1, 224, 224])
Label batch shape: torch.Size([32])
Intensity range: 0.0 – 1.0
Example batch class distribution — CONTROL: 23, SCHZ: 9
```

---

## 10. QA Checklist Completed

- [x] Persistent dataset exists
- [x] Project manifest exists
- [x] Checkpoint status exists
- [x] Slice manifest exists (23,800 rows, 175 subjects verified)
- [x] Train/validation/test split verified
- [x] Diagnosis distribution verified
- [x] Persistent slice paths verified
- [x] NumPy shape, dtype, intensity range verified
- [x] Multi-subject intensity QA completed
- [x] PyTorch Dataset verified
- [x] PyTorch DataLoader verified
- [x] Intensity scaling issue identified **and corrected**

---

## 11. Publication-Ready Figures Generated

| | |
|---|---|
| ![Subject cohort distribution](../../results/figures/06_subject_cohort_distribution.png) | ![Slice class distribution](../../results/figures/07_slice_class_distribution.png) |
| Subject cohort composition | Slice-level class distribution |
| ![Dataset split distribution](../../results/figures/08_dataset_split_distribution.png) | ![Split by diagnosis](../../results/figures/09_split_by_diagnosis.png) |
| Dataset partitioning | Diagnosis distribution across partitions |
| ![Representative MRI slices](../../results/figures/10_representative_mri_slices.png) | ![Preprocessing pipeline](../../results/figures/11_neurofusion_preprocessing_pipeline.png) |
| Representative structural MRI slices | Preprocessing workflow |
| ![Dataset overview](../../results/figures/12_neurofusion_dataset_overview.png) | |
| Overall dataset architecture and composition | |

---

## 12. Backup & Reproducibility

A lightweight checkpoint was created containing `TODAY_PROJECT_STATUS.txt`, `checkpoint_status.json`, `project_manifest.json`, `data/metadata/participants.tsv`, `data/processed/slice_manifest.csv`, and `results/figures/`, compressed into `NeuroFusion-SZ_checkpoint_backup.zip` (0.89 MB).

> ⚠️ Note: this checkpoint zip covers manifests, metadata, and figures only — **not** the ~20GB of raw slice data, which lives in the persistent Kaggle Dataset, not the working-directory backup.

---

## 13. What Was NOT Done Today

**CNN training has not been started.** This is intentional — the pipeline was validated end-to-end first:

```
Data → Manifest → Persistent paths → NumPy loading → Intensity QA →
PyTorch Dataset → PyTorch DataLoader → READY FOR MODEL TRAINING
```

The accurate claim for today: *"The structural MRI dataset and PyTorch input pipeline have been validated and are ready for CNN model development."* Not "the model works" — no model has been trained yet.

---

## 14. Next Technical Stage

**Phase 1 — Model:** define CNN architecture, verify input/output tensor dimensions, forward-pass sanity check, confirm loss calculation and backpropagation.

**Phase 2 — Training:** establish training configuration, address class imbalance, train, monitor validation performance, save best checkpoint.

**Phase 3 — Evaluation:** ROC-AUC, sensitivity, specificity, precision, recall, F1-score, confusion matrix, potentially subject-level performance — not accuracy alone.

**Phase 4 — Explainability:** Grad-CAM and related methods to investigate which MRI regions drive predictions.

**Phase 5 — Scientific Interpretation:** distinguish classification performance from potential imaging biomarkers, subject-level discrimination, model interpretability, and clinically meaningful evidence. A high-performing classifier will not automatically be interpreted as a clinical diagnostic device.

---

## 15. Scientific Positioning

Schizophrenia is treated as a multifactorial and heterogeneous disorder — structural MRI is not framed as revealing a single anatomical "cause." The project investigates whether structural neuroimaging contains reproducible patterns contributing to diagnostic decision support, risk stratification, patient subgroup characterization, biomarker discovery, phenotype/subtype investigation, and potentially multimodal psychiatric research. The CNN is one component of a broader investigation, not the final clinical endpoint.

---

<div align="center">

Logged by Elijah · August 23, 2026 · Kaggle Dataset: `elijahjunior/neurofusion-sz-project`

</div>
