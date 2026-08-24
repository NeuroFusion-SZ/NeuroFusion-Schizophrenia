<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=28&pause=1000&color=2323E8&center=true&vCenter=true&width=700&lines=NeuroFusion-Schizophrenia;Structural+MRI+Deep+Learning;Day+4+%E2%80%94+Baseline+%26+Diagnostics" alt="Typing SVG" />

<br>

<img src="https://img.shields.io/badge/status-active-2ECC71?style=for-the-badge&labelColor=1a1a1a" alt="status" />
<img src="https://img.shields.io/badge/stage-baseline%20investigation-F4A66E?style=for-the-badge&labelColor=1a1a1a" alt="stage" />
<img src="https://img.shields.io/badge/day-4-2323E8?style=for-the-badge&labelColor=1a1a1a" alt="day" />

</div>

<br>

<div align="center">

## 🧠 NeuroFusion-Schizophrenia

**A reproducible neuroimaging ML pipeline investigating whether structural MRI contains discriminative patterns associated with schizophrenia**

🔬 Research Investigation, Not a Diagnostic Tool &nbsp;·&nbsp; 📅 Day 4 of Development &nbsp;·&nbsp; 🟢 Actively Maintained

</div>

---

## 🧰 Stack & Tools

<p align="left">
<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
<img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
<img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" />
<img src="https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" />
<img src="https://img.shields.io/badge/Tesla%20T4-76B900?style=for-the-badge&logo=nvidia&logoColor=white" />
</p>

---

## 📊 Project at a Glance

| Component                 | Current Status                         |
| ------------------------- | --------------------------------------- |
| Subjects                  | **175**                                 |
| MRI slices                | **23,800**                              |
| CONTROL slices            | **17,000**                              |
| SCHZ slices                | **6,800**                               |
| Train / Validation / Test | **16,592 / 3,536 / 3,672**              |
| CNN parameters            | **101,441**                             |
| Best validation ROC-AUC   | **0.8603**                              |
| Best checkpoint           | **Epoch 2**                             |
| GPU                       | **NVIDIA Tesla T4**                     |
| Current status            | **Baseline investigation in progress**  |

---

## 📸 Results Gallery

<div align="center">

### 🧩 Slice Class Distribution

<img src="results/figures/07_slice_class_distribution.png" width="720" />

### 🧪 Dataset Split Distribution

<img src="results/figures/08_dataset_split_distribution.png" width="720" />

### 🧬 Split by Diagnosis

<img src="results/figures/09_split_by_diagnosis.png" width="720" />

### 🧠 Representative MRI Slices

<img src="results/figures/10_representative_mri_slices.png" width="720" />

### ⚙️ Preprocessing Pipeline

<img src="results/figures/11_neurofusion_preprocessing_pipeline.png" width="720" />

### 🔬 Dataset Overview

<img src="results/figures/12_neurofusion_dataset_overview.png" width="720" />

### 🚨 The Instability Problem

<img src="results/figures/13%20problem%20CNN%201.png" width="720" />

### 📉 Stabilization — Training vs. Validation Loss

<img src="results/figures/14%20NeuroFusion-SZ%20Stabilization-%20Training%20vs%20Validation%20Loss.png" width="720" />

### 📈 Validation ROC-AUC

<img src="results/figures/15%20NeuroFusion-SZ%20Validation%20ROC-AUC.png" width="720" />

### ⚖️ Class-Balance Behavior

<img src="results/figures/16%20NeuroFusion-SZ%20Class-Balance%20Behavior.png" width="720" />

</div>

> ⚠️ Filename #14 above is a best guess reconstructed from a truncated view — double-check it exactly matches the file in `results/figures/` or the image will render broken on GitHub.

---

## 🔬 Dataset Overview

The current NeuroFusion-Schizophrenia dataset contains **175 subjects and 23,800 processed MRI slice observations**.

Processed slices are standardized to:

```text
224 × 224
float32
intensity range: 0–1
```

The cohort deliberately treats schizophrenia as a **multifactorial and heterogeneous disorder** rather than assuming that structural MRI represents a single anatomical cause.

Because CONTROL (17,000) and SCHZ (6,800) are imbalanced, class weighting was built into the baseline training configuration.

---

## 🧪 Dataset Splits & Leakage Verification

| Split      | Slices |
| ---------- | -----: |
| Train      | 16,592 |
| Validation |  3,536 |
| Test       |  3,672 |

The split was verified at the **subject level**:

```text
Train subjects:       122
Validation subjects:   26
Test subjects:         27

Train ∩ Validation = 0
Train ∩ Test       = 0
Validation ∩ Test  = 0
```

✅ Leakage check passed before model training.

---

## 🚨 Important Data-Engineering Finding

During DataLoader QA, an unintended second intensity scaling operation was discovered — the data was already `0.0 → 1.0`, but the first pipeline produced a maximum of `≈ 0.0039215686` (≈ `1/255`). The pipeline was corrected and re-verified:

```text
dtype:    float32
minimum:  0.0
maximum:  1.0
shape:    [32, 1, 224, 224]
```

---

## 🤖 CNN Baseline

```text
Trainable parameters: 101,441
Batch size:            32

Optimizer:             AdamW
Learning rate:         0.0003
Weight decay:          0.0001

Loss:                  BCEWithLogitsLoss
SCHZ pos_weight:       2.4857

Scheduler:              ReduceLROnPlateau
Factor:                 0.5
Patience:               1
Minimum LR:             1e-6
```

### Best Validation Result (Epoch 2)

| Metric             |    Result |
| ------------------ | --------: |
| Validation ROC-AUC | **0.8603** |
| Accuracy           | **0.7916** |
| Sensitivity        | **0.6460** |
| Specificity        | **0.8452** |
| Precision          | **0.6059** |
| F1                 | **0.6253** |

The result demonstrates useful discriminative signal but is **not yet a stable final model**.

---

## ⚠️ The Interesting Problem: Training Instability

<details open>
<summary><b>📉 Click to expand — Epoch-by-epoch behavior</b></summary>

<br>

| Epoch | Train Loss | Val Loss | Val ROC-AUC |
| ----: | ---------: | -------: | ----------: |
|     1 |     0.8332 |   0.8551 |      0.8463 |
|     2 |     0.7256 |   0.6738 |  **0.8603** |
|     3 |     0.6662 |   3.3957 |      0.7214 |
|     4 |     0.6148 |   0.8180 |      0.8437 |
|     5 |     0.5463 |   2.3403 |      0.7944 |

Training loss decreased consistently while validation behavior oscillated:

```text
Epoch 3 → Sensitivity: 1.0000   Specificity: 0.0000
Epoch 5 → Sensitivity: 0.0053   Specificity: 1.0000
```

This suggests that simply running additional epochs is not the appropriate next step.

</details>

---

## 🎯 Probability & Threshold Analysis

<details open>
<summary><b>📊 Click to expand — Epoch-2 diagnostic</b></summary>

<br>

Median predicted SCHZ probability by true class:

| True class | Median SCHZ probability |
| ---------- | -----------------------: |
| CONTROL    |               **0.1428** |
| SCHZ       |               **0.6099** |

Median separation: **0.4671** · ROC-AUC: **0.8603**

Best balanced-accuracy threshold:

```text
Threshold:          0.30
Balanced accuracy:  0.7900
Sensitivity:        0.8761
Specificity:        0.7039
F1:                 0.6539
```

This is why a binary classifier should not be judged solely using the default 0.50 probability threshold.

</details>

---

## 🔍 Current Scientific Question

> **Why does the 101k-parameter CNN demonstrate promising discrimination at Epoch 2 but then oscillate dramatically between class-dominant prediction states?**

The next investigation will examine:

1. Training batch composition
2. Class distribution across batches
3. Gradient stability
4. Model normalization/regularization
5. Optimization dynamics
6. Slice-level redundancy
7. Subject-level behavior

No additional architectural complexity will be introduced until the baseline behavior is understood.

---

## 🧪 Current Status

<details open>
<summary><b>✅ Click to expand — Checklist</b></summary>

<br>

**Completed**

- [x] Dataset restoration
- [x] Persistent dataset verification
- [x] MRI slice QA
- [x] Intensity normalization QA
- [x] DataLoader construction
- [x] Subject-level leakage verification
- [x] CNN forward-pass test
- [x] Class imbalance analysis
- [x] Stabilized CNN experiment
- [x] Best checkpoint selection
- [x] Probability analysis
- [x] Threshold analysis
- [x] Diagnostic CSV generation
- [x] Publication figure generation

**In Progress**

- [ ] Training stability investigation
- [ ] Subject-level evaluation
- [ ] Test-set evaluation
- [ ] Explainability / Grad-CAM
- [ ] Final model selection

</details>

---

## 🧠 Clinical Interpretation

NeuroFusion-Schizophrenia is a **research investigation**, not a clinical diagnostic system. A classification signal in structural MRI does not establish a single anatomical cause of schizophrenia and should not be interpreted as replacing clinical assessment.

The long-term objective is to investigate whether reproducible neuroimaging patterns can contribute to research into decision support, neuroimaging biomarkers, patient stratification, phenotype characterization, and multimodal psychiatric research.

---

## 🗂️ Repository Structure

```
NeuroFusion-Schizophrenia/
├── 📄 README.md
├── 📚 docs/
│   ├── daily_logs/
│   │   └── DAY_04_CNN_BASELINE_AND_DIAGNOSTICS.md
│   └── experiments/
│       └── DAY_04_CNN_STABILIZATION.md
├── 📊 results/
│   ├── figures/
│   ├── diagnostics/
│   └── checkpoints/
├── 🗃️ data/
└── project_manifest.json
```

> ⚠️ The full-resolution MRI dataset lives in Kaggle's persistent dataset storage and is **not** committed to this repository.

---

## 🚀 Next Milestone

> **Understand and stabilize the baseline before increasing model complexity.**

The next experiment investigates the source of the observed optimization instability rather than blindly extending training.

---

<div align="center">

<img src="https://img.shields.io/badge/NeuroFusion-Schizophrenia-2323E8?style=for-the-badge&labelColor=1a1a1a" />
<img src="https://img.shields.io/badge/Day-4-F4A66E?style=for-the-badge&labelColor=1a1a1a" />

⭐ **Star this repo to follow the investigation as it progresses.**

</div>
