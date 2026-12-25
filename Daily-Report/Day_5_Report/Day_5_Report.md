<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=28&pause=1000&color=2323E8&center=true&vCenter=true&width=700&lines=NeuroFusion-SZ+v2;CNN+Stability+%26+Overfitting+Investigation;Day+5+%E2%80%94+Generalization+Diagnostics" alt="Typing SVG" />

<br>

<img src="https://img.shields.io/badge/status-active-2ECC71?style=for-the-badge&labelColor=1a1a1a" alt="status" />
<img src="https://img.shields.io/badge/stage-generalization%20diagnostics-F4A66E?style=for-the-badge&labelColor=1a1a1a" alt="stage" />
<img src="https://img.shields.io/badge/day-5-2323E8?style=for-the-badge&labelColor=1a1a1a" alt="day" />

</div>

<br>

<div align="center">

## 🧠 NeuroFusion-SZ v2 — Day 5

**CNN training stability and early overfitting investigation for CONTROL vs SCHZ classification**

🔬 Research Investigation, Not a Diagnostic Tool &nbsp;·&nbsp; 📅 Day 5 of Development &nbsp;·&nbsp; 🟢 Actively Maintained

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
| Image size                  | **224 × 224**                           |
| Batch size                  | **64**                                  |
| Epochs run                  | **5**                                   |
| Best val loss (Epoch 1)     | **0.4298**                              |
| Best val accuracy, slices (Epoch 4) | **81.73%**                              |
| GPU                          | **NVIDIA Tesla T4**                     |
| Current status               | **Overfitting diagnostics in progress** |

---

## 📸 Results Gallery — Day 5

### 📉 Training vs. Validation Loss

![Training vs Validation Loss](NeuroFusion-SZ-v2-loss-stability.png)

### 📈 Training vs. Validation Accuracy

![Training vs Validation Accuracy](NeuroFusion-SZ-v2-accuracy-stability.png)

### ⚖️ Generalization Gap

![Generalization Gap](Generalization%20gap.png)

### 🖥️ Training Run — Kaggle Environment

![Model Training](Model%20training.png)

---

## 🔬 Objective

Day 5 aimed to determine whether the CNN could train stably across complete epochs, and whether continued training caused deterioration in generalization.

The analysis focused on:

```text
Training stability
Training/validation loss
Training/validation accuracy
Generalization gap
Early overfitting behaviour
```

---

## 🧪 Experimental Configuration

| Parameter         | Value                |
| ------------------ | --------------------- |
| Dataset             | NeuroFusion-SZ v2      |
| Subjects            | 175                    |
| CONTROL             | 125                    |
| SCHZ                | 50                     |
| Total slices        | 44,800                 |
| Image size          | 224 × 224               |
| Input channels      | 1                       |
| Batch size          | 64                      |
| Epochs              | 5                       |
| Optimizer           | AdamW                   |
| Learning rate       | 1e-4                    |
| Weight decay        | 1e-4                    |
| Gradient clipping   | 5.0                     |
| Loss                | BCEWithLogitsLoss        |
| GPU                 | Tesla T4                |

---

## 📈 Five-Epoch Results

| Epoch | Train Loss | Val Loss | Train Accuracy | Val Accuracy |
| ----: | ---------: | -------: | --------------: | ------------: |
|     1 |     0.4809 |   0.4298 |          77.25% |         79.15% |
|     2 |     0.3546 |   0.4439 |          84.02% |         80.74% |
|     3 |     0.2754 |   0.4613 |          87.96% |         80.99% |
|     4 |     0.2263 |   0.4824 |          90.28% |     **81.73%** |
|     5 |     0.1921 |   0.5641 |          91.76% |         80.36% |

---

## 🔍 Main Findings

<details open>
<summary><b>📊 Click to expand — Training vs. validation behaviour</b></summary>

<br>

**Training behaviour**

Training loss decreased continuously from 0.4809 to 0.1921, and training accuracy increased from 77.25% to 91.76% — indicating successful optimization across the five epochs.

**Validation behaviour**

Validation loss was lowest at Epoch 1 (**0.4298**) and increased to **0.5641** by Epoch 5. Validation accuracy peaked at Epoch 4 (**81.73%**) before falling to 80.36% at Epoch 5.

</details>

---

## ⚖️ Generalization Analysis

The train–validation loss gap widened substantially across training:

| Epoch | Loss Gap |
| ----: | -------: |
|     1 |  -0.0511 |
|     2 |   0.0894 |
|     3 |   0.1859 |
|     4 |   0.2561 |
|     5 |   0.3720 |

By Epoch 5, training loss was substantially lower than validation loss. The accuracy gap at Epoch 5 reached:

```text
91.76% − 80.36% = 11.40 percentage points
```

---

## ⚠️ Overfitting Assessment

<details open>
<summary><b>📉 Click to expand — Overfitting pattern</b></summary>

<br>

The results provide evidence of early overfitting / generalization degradation. The defining pattern was:

```text
Training loss        ↓
Training accuracy    ↑
Validation loss       ↑
Validation accuracy   → plateau / decrease
```

This indicates the model continued improving on the training data without corresponding improvements on unseen validation subjects.

</details>

---

## 🧠 Important Interpretation

Optimization stability and generalization are separate properties. The CNN optimized successfully without numerical instability, but continued optimization did not translate into improved validation performance.

Accuracy alone was therefore **not** considered sufficient for model selection — validation loss and the train–validation performance gap were also considered.

---

## 🗂️ Diagnostic Figures

The following figures were generated during Day 5:

| # | Figure | File |
|---|---|---|
| 1 | Training vs. Validation Loss | `NeuroFusion-SZ-v2-loss-stability.png` |
| 2 | Training vs. Validation Accuracy | `NeuroFusion-SZ-v2-accuracy-stability.png` |
| 3 | Generalization Gap | `Generalization gap.png` |
| 4 | Kaggle Training Run | `Model training.png` |

> ℹ️ Duplicate exports of the loss/accuracy charts (`neurofusion_sz_v2_training_stability_*.png`, `neurofusion_v2_training_stability_*.png`) and the reference PDF (`Neurofusion-SZ update Day 5.pdf`) also exist in this folder — kept as backups, not referenced above to avoid duplicate renders.

---

## 🧪 Current Status

<details open>
<summary><b>✅ Click to expand — Checklist</b></summary>

<br>

**Completed**

- [x] Full 5-epoch training run
- [x] Training/validation loss tracking
- [x] Training/validation accuracy tracking
- [x] Generalization gap analysis
- [x] Early overfitting diagnosis
- [x] Diagnostic figure generation

**In Progress**

- [ ] Environment reconstruction from persistent dataset (Day 6)
- [ ] Prediction behaviour analysis
- [ ] Class sensitivity / specificity analysis
- [ ] Probability distribution analysis
- [ ] Regularization strategy (dropout / augmentation / early stopping)

</details>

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
│   └── Day_5_Report/
│       ├── Day_5_Report.md
│       ├── NeuroFusion-SZ-v2-loss-stability.png
│       ├── NeuroFusion-SZ-v2-accuracy-stability.png
│       ├── Generalization gap.png
│       ├── Model training.png
│       ├── Image Kaggle.png
│       └── Neurofusion-SZ update Day 5.pdf
├── 📊 results/
├── ⚙️ configs/
└── 🗃️ src/
```

---

## 🚀 Transition to Day 6

Day 6 focuses on reconstructing the complete project environment from the persistent NeuroFusion-SZ v2 dataset and reproducing the training diagnostic under the rebuilt pipeline.

> **Next stage: investigate prediction behaviour — class sensitivity, specificity, and probability distributions — not just overfitting.**

---

<div align="center">

<img src="https://img.shields.io/badge/NeuroFusion--SZ-v2-2323E8?style=for-the-badge&labelColor=1a1a1a" />
<img src="https://img.shields.io/badge/Day-5-F4A66E?style=for-the-badge&labelColor=1a1a1a" />

⭐ **Star this repo to follow the investigation as it progresses.**

</div>
