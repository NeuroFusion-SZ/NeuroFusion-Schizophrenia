<div align="center"> <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=28&pause=1000&color=2323E8&center=true&vCenter=true&width=800&lines=NeuroFusion-SZ+v2;Pipeline+Reconstruction;%E2%80%A2+Day+6+%E2%80%94+Validation+%26+Prediction+Diagnostics" alt="Typing SVG" /> <br> <img src="https://img.shields.io/badge/status-active-2ECC71?style=for-the-badge&labelColor=1a1a1a" alt="status" /> <img src="https://img.shields.io/badge/stage-prediction%20behaviour%20investigation-F4A66E?style=for-the-badge&labelColor=1a1a1a" alt="stage" /> <img src="https://img.shields.io/badge/day-6-2323E8?style=for-the-badge&labelColor=1a1a1a" alt="day" /> </div> <br> <div align="center">

## 🧠 NeuroFusion-SZ v2 — Day 6

**Pipeline reconstruction, validation diagnostics, and prediction behaviour investigation for CONTROL vs SCHZ classification**

🔬 Research Investigation, Not a Diagnostic Tool &nbsp;·&nbsp; 📅 Day 6 of Development &nbsp;·&nbsp; 🟢 Actively Maintained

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

| Component                 | Current Status                          |
| -------------------------- | --------------------------------------- |
| Subjects                   | **175**                                 |
| CONTROL subjects           | **125**                                 |
| SCHZ subjects              | **50**                                  |
| Total slices                | **44,800**                              |
| CNN parameters              | **249,281**                             |
| Best val loss (Epoch 4)     | **0.4707**                              |
| Best val accuracy, slices (Epoch 4) | **78.06%**                              |
| Validation ROC-AUC, slices  | **0.8030**                              |
| GPU                          | **NVIDIA Tesla T4**                     |
| Current status               | **Prediction behaviour investigation**  |

---

## 📸 Results Gallery — Day 6

### 📉 Training vs. Validation Loss

![Training vs Validation Loss](01_training_validation_loss.png)

### 📈 Training vs. Validation Accuracy

![Training vs Validation Accuracy](02_training_validation_accuracy.png)

### ⚖️ Generalization Gap

![Generalization Gap](03_generalization_gap.png)

### 📊 Accuracy & Generalization Gap

![Accuracy and Generalization Gap](04_accuracy_generalization_gap.png)

### 🧩 Validation Confusion Matrix

![Validation Confusion Matrix](05_day6_validation_confusion_matrix.png)

*Slice level: 6,656 validation slices.*

### 🎯 Validation ROC Curve

![Validation ROC Curve](06_day6_validation_roc_curve.png)

*Slice level: 6,656 validation slices.*

### 📉 Validation Probability Distribution

![Validation Probability Distribution](07_day6_validation_probability_distribution.png)

---

## 🔬 Objective

Day 6 focused on reconstructing the NeuroFusion-SZ v2 modelling pipeline after the previous working environment was no longer available, using the persistent Kaggle dataset as the source of truth.

The workflow included:

```text
1. Reconstructing the project structure
2. Recreating the subject-level split
3. Rebuilding the model manifest
4. Rebuilding the PyTorch Dataset/DataLoader
5. Reconstructing the CNN
6. Reproducing the five-epoch diagnostic
7. Generating validation diagnostics
8. Investigating prediction behaviour
9. Saving checkpoints and project artifacts
```

---

## 🗃️ Dataset Reconstruction

The persistent dataset contained **175 subjects, 125 CONTROL, 50 SCHZ, and 44,800 MRI slices**, standardized to:

```text
224 × 224
Single channel
float32
Normalized intensity range
```

---

## 🧪 Subject-Level Split

The split was reconstructed using **seed 42**.

| Split      | CONTROL | SCHZ | Total Subjects |
| ---------- | ------: | ---: | --------------: |
| Train      |      87 |   35 |              122 |
| Validation |      19 |    7 |               26 |
| Test       |      19 |    8 |               27 |

✅ No subject appeared in more than one split.

### Slice distribution

| Split      | Slices |
| ---------- | -----: |
| Train      | 31,232 |
| Validation |  6,656 |
| Test       |  6,912 |
| **Total**  | **44,800** |

---

## 🤖 PyTorch Pipeline & CNN Reconstruction

```text
Batch size:     64
Workers:        2
Input:          1 × 224 × 224
dtype:          float32
GPU transfer:   successful
GPU:            Tesla T4
```

All 44,800 physical slice paths were resolved successfully.

The CNN was reconstructed with:

```text
Trainable parameters:   249,281
Output:                 Binary logit
Loss:                   BCEWithLogitsLoss
Optimizer:               AdamW-compatible
Gradient clipping:       max norm 5.0
```

Forward pass, loss computation, and backpropagation all passed sanity checks.

**Model artifact:** `results/models/neurofusion_sz_v2_cnn_architecture.pt`

---

## 📈 Five-Epoch Reproduction (slice-level accuracy)

| Epoch | Train Loss | Val Loss | Train Acc. | Val Acc. |
| ----: | ---------: | -------: | ----------: | -------: |
|     1 |     0.5617 |   0.6993 |      72.68% |   58.08% |
|     2 |     0.5028 |   0.4919 |      76.91% |   76.26% |
|     3 |     0.4722 |   0.5190 |      78.69% |   76.11% |
|     4 |     0.4518 | **0.4707** |    79.83% | **78.06%** |
|     5 |     0.4268 |   0.5008 |      81.09% |   76.95% |

```text
Best validation loss:      Epoch 4 — 0.47069
Best validation accuracy:  Epoch 4 — 78.06%
Final loss gap:             0.07401
Final accuracy gap:         4.14 percentage points
```

---

## ⚖️ Overfitting Assessment

<details open>
<summary><b>📉 Click to expand — Comparison with Day 5</b></summary>

<br>

The five-epoch reproduction did **not** show the same strong overfitting pattern observed during Day 5. Training loss decreased continuously, while validation loss fluctuated rather than increasing monotonically.

**No strong overfitting signal was detected during this five-epoch reproduction.**

This is an important result: it shows the Day 5 behaviour should not be treated as an immutable property of the architecture without considering the exact training state and pipeline conditions.

</details>

---

## 🎯 Validation Performance (slice level)

> **Evaluation level: slices.** These figures describe 6,656 validation slices from 26 participants (epoch 5, threshold 0.50). They are not participant-level or test-set results.

| Metric      |    Result |
| ----------- | --------: |
| ROC-AUC     | **0.8030** |
| Accuracy    | **76.95%** |
| Sensitivity | **15.68%** |
| Specificity | **99.53%** |
| F1-score    | **0.2681** |

The high specificity combined with very low sensitivity indicates that the default classification threshold produced a strong bias toward the CONTROL class. Validation accuracy alone was therefore **not** considered an adequate description of model behaviour.

---

## 🔍 Prediction Behaviour Investigation

The validation prediction analysis examined slice-level probabilities, subject-level probabilities, threshold behaviour, predicted SCHZ rate, and probability distributions.

```text
Mean CONTROL probability:            0.1125
Mean SCHZ probability:               0.2905
Predicted SCHZ rate (default thr.):  4.57%
```

These findings indicate the model was conservative in assigning the SCHZ class — investigated further rather than immediately interpreted as simple model failure.

---

## 🗂️ Diagnostic Figures

### Training diagnostics

| # | Figure | File |
|---|---|---|
| 1 | Training vs. Validation Loss | `01_training_validation_loss.png` |
| 2 | Training vs. Validation Accuracy | `02_training_validation_accuracy.png` |
| 3 | Generalization Gap | `03_generalization_gap.png` |
| 4 | Accuracy & Generalization Gap | `04_accuracy_generalization_gap.png` |

### Validation diagnostics

| # | Figure | File |
|---|---|---|
| 5 | Validation Confusion Matrix | `05_day6_validation_confusion_matrix.png` |
| 6 | Validation ROC Curve | `06_day6_validation_roc_curve.png` |
| 7 | Validation Probability Distribution | `07_day6_validation_probability_distribution.png` |

### Prediction behaviour

| # | Figure | File |
|---|---|---|
| 8 | Prediction Probability Distribution | `08_day6_prediction_probability_distribution.png` |
| 9 | Threshold Behaviour | `09_day6_threshold_behaviour.png` |
| 10 | Subject-Level Probability Distribution | `10_day6_subject_level_probability_distribution.png` |

---

## 💾 Saved Evaluation Artifacts

| Artifact | Path |
|---|---|
| Validation metrics | `results/evaluation/day6_validation_metrics.json` |
| Classification report | `results/evaluation/day6_classification_report.csv` |
| Validation predictions | `results/evaluation/day6_validation_predictions.csv` |
| Threshold analysis | `results/prediction_analysis/day6_threshold_analysis.csv` |
| Subject-level predictions | `results/prediction_analysis/day6_subject_level_predictions.csv` |
| Slice-level behaviour | `results/prediction_analysis/day6_slice_level_prediction_behaviour.csv` |
| Prediction summary | `results/prediction_analysis/day6_prediction_behaviour_summary.json` |

**Checkpoint:** `NeuroFusion-SZ-v2_DAY6_CHECKPOINT.zip` (results, figures, checkpoints, documentation) · **State file:** `results/DAY6_STATE.txt`

---

## 🧪 Current Status

<details open>
<summary><b>✅ Click to expand — Checklist</b></summary>

<br>

**Completed**

- [x] Project structure reconstruction
- [x] Subject-level split reconstruction (seed 42)
- [x] Model manifest rebuild
- [x] Dataset/DataLoader rebuild
- [x] CNN reconstruction
- [x] Five-epoch diagnostic reproduction
- [x] Validation diagnostics (ROC, confusion matrix, probability distribution)
- [x] Prediction behaviour investigation
- [x] Checkpoint packaging

**In Progress**

- [ ] Controlled training / model selection
- [ ] PR-AUC evaluation
- [ ] Subject-level evaluation
- [ ] Calibration / probability analysis
- [ ] Final test-set evaluation
- [ ] Grad-CAM / explainability
- [ ] Publication-quality figures

</details>

---

## 🧠 Key Scientific Finding

Day 6 demonstrated the reconstructed pipeline was operational and reproducible from the persistent dataset. At slice level on the validation set, the model achieved **ROC-AUC = 0.8030**, but its default threshold produced **Sensitivity = 15.68%** and **Specificity = 99.53%** — revealing an important prediction-behaviour issue that requires further investigation before final model selection.

---

## 🧠 Clinical Interpretation

NeuroFusion-SZ v2 is a **research investigation**, not a clinical diagnostic system. Observed classification signal in structural MRI does not establish a single anatomical cause of schizophrenia and should not be interpreted as replacing clinical assessment.

---

## 🗂️ Repository Structure

```
NeuroFusion-Schizophrenia/
├── 📄 README.md
├── 📚 Daily-Report/
│   ├── Day_4_report/
│   ├── Day_5_Report/
│   └── Day_6_Report/
│       ├── Day_6_Report.md
│       ├── 01_training_validation_loss.png
│       ├── 02_training_validation_accuracy.png
│       ├── 03_generalization_gap.png
│       ├── 04_accuracy_generalization_gap.png
│       ├── 05_day6_validation_confusion_matrix.png
│       ├── 06_day6_validation_roc_curve.png
│       └── 07_day6_validation_probability_distribution.png
├── 📊 results/
│   ├── evaluation/
│   ├── prediction_analysis/
│   └── models/
├── ⚙️ configs/
└── 🗃️ src/
```

---

## 🚀 Next Step

The project should **not** be declared final based on validation accuracy alone.

```text
1. Controlled training
2. Model selection using validation performance
3. ROC-AUC / PR-AUC
4. Sensitivity and specificity
5. Subject-level evaluation
6. Confusion matrix
7. Calibration / probability analysis
8. Final test-set evaluation
9. Grad-CAM / explainability
10. Publication-quality figures
```

---

<div align="center">

<img src="https://img.shields.io/badge/NeuroFusion--SZ-v2-2323E8?style=for-the-badge&labelColor=1a1a1a" />
<img src="https://img.shields.io/badge/Day-6-F4A66E?style=for-the-badge&labelColor=1a1a1a" />

⭐ **Star this repo to follow the investigation as it progresses.**

</div>
