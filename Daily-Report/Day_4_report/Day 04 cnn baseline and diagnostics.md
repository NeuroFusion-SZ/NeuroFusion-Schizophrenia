# NeuroFusion-Schizophrenia — Day 4 Daily Development Log

## CNN Baseline Stabilization, Leakage Verification and Probability Diagnostics

**Project:** NeuroFusion-Schizophrenia
**Development Day:** 4
**Stage:** Baseline Model Investigation
**Status:** Completed for today
**Next session:** Training stability investigation

---

## 1. Objective

Today's objective was to move NeuroFusion-Schizophrenia from a verified PyTorch data pipeline into its first CNN baseline experiment while maintaining strict data-quality and scientific controls.

The primary goals were:

- verify subject-level separation,
- establish a reproducible CNN baseline,
- quantify class imbalance,
- test whether the model can learn meaningful discrimination,
- investigate unexpected training instability,
- analyze the best checkpoint independently of additional training,
- and preserve the complete experimental state for the next development session.

---

## 2. Subject-Level Leakage Verification

```text
Train subjects:        122
Validation subjects:    26
Test subjects:          27

Train ∩ Validation = 0
Train ∩ Test       = 0
Validation ∩ Test  = 0
```

**Result: Subject-level leakage QA passed.**

This matters because multiple MRI slices from the same subject are highly correlated. Allowing slices from the same subject to appear across partitions could produce overly optimistic validation performance.

---

## 3. CNN Forward-Pass Test

```text
Trainable parameters: 101,441
GPU: Tesla T4
Input: [32, 1, 224, 224]
Output: [32, 1]
Loss: BCEWithLogitsLoss
```

Forward propagation and backpropagation both succeeded.

---

## 4. Class Imbalance

```text
CONTROL: 11,832
SCHZ:     4,760

pos_weight = 2.4857
```

The weight was applied to the SCHZ class because SCHZ is encoded as label `1`.

---

## 5. Initial Smoke Test

```text
Training loss:       0.8095
Training accuracy:   0.70456
Epoch time:          51.16 seconds
```

Established the model could train on the Tesla T4 within the project's practical runtime constraints.

---

## 6. Initial 5-Epoch Smoke Test

```text
Epoch 1
Train loss: 0.8285  Train accuracy: 0.7010
Val loss:   2.0911  Val accuracy:   0.7313
SCHZ sensitivity: 0.0021   CONTROL specificity: 1.0000

Epoch 3
Train loss: 0.6576  Train accuracy: 0.7861
Val loss:   1.4976  Val accuracy:   0.3131
SCHZ sensitivity: 1.0000   CONTROL specificity: 0.0600

Epoch 5
Train loss: 0.5553  Train accuracy: 0.8256
Val loss:   2.8618  Val accuracy:   0.7311
SCHZ sensitivity: 0.0011   CONTROL specificity: 1.0000
```

The model repeatedly moved toward one-class-dominant predictions — the decision was made not to blindly proceed to a full training run.

---

## 7. Stabilized Baseline

Learning rate reduced from `0.001` to `0.0003`.

```text
Optimizer: AdamW
Weight decay: 0.0001

Scheduler: ReduceLROnPlateau
Factor: 0.5
Patience: 1
Minimum LR: 1e-6
```

Five-epoch stabilized experiment completed in `176.01 seconds` (≈ 2.93 minutes).

---

## 8. Best Model

Best checkpoint occurred at **Epoch 2**.

| Metric      |     Result |
| ----------- | ---------: |
| Accuracy    |     0.7916 |
| Sensitivity |     0.6460 |
| Specificity |     0.8452 |
| Precision   |     0.6059 |
| F1          |     0.6253 |
| ROC-AUC     | **0.8603** |

Checkpoint: `neurofusion_sz_best_stabilized.pt`

---

## 9. Instability After Epoch 2

| Epoch | Train Loss | Validation Loss |    ROC-AUC |
| ----: | ---------: | --------------: | ---------: |
|     1 |     0.8332 |          0.8551 |     0.8463 |
|     2 |     0.7256 |          0.6738 | **0.8603** |
|     3 |     0.6662 |          3.3957 |     0.7214 |
|     4 |     0.6148 |          0.8180 |     0.8437 |
|     5 |     0.5463 |          2.3403 |     0.7944 |

```text
Epoch 3 → Sensitivity: 1.0000   Specificity: 0.0000
Epoch 5 → Sensitivity: 0.0053   Specificity: 1.0000
```

Additional training was deliberately stopped.

---

## 10. Probability Diagnostic

Validation set: `CONTROL: 2,584 · SCHZ: 952 · Total: 3,536`

```text
Predicted SCHZ probability
Minimum: 0.0158
Maximum: 0.9602
Mean:    0.3309
Median:  0.2427
```

Median probability by true class:

```text
CONTROL: 0.1428
SCHZ:    0.6099
```

Median separation: `0.4671` — meaningful probability separation despite overlap between the two distributions.

---

## 11. Threshold Analysis

```text
Best balanced accuracy
Threshold:          0.30
Balanced accuracy:  0.7900
Sensitivity:        0.8761
Specificity:        0.7039
Precision:          0.5216
F1:                 0.6539

Best F1
Threshold: 0.35
F1:        0.6567
```

Model evaluation should not rely on accuracy at a single arbitrary classification threshold.

---

## 12. Important Interpretation

Today's experiment does **not** establish a clinically reliable classifier. Instead, it establishes three findings:

1. The CNN can learn a meaningful signal from the current structural MRI representation.
2. The best checkpoint achieved a validation ROC-AUC of `0.8603`.
3. The optimization trajectory is unstable — the model alternates between strongly favoring SCHZ and strongly favoring CONTROL.

> **Why is the baseline CNN oscillating despite demonstrating promising discrimination at Epoch 2?**

---

## 13. What Was Saved

```text
results/checkpoints/neurofusion_sz_best_stabilized.pt

results/diagnostics/
├── epoch2_threshold_analysis.csv
├── epoch2_validation_probabilities.csv
└── epoch2_diagnostic_summary.csv
```

Publication figures and dataset metadata generated during previous stages were also retained.

---

## 14. What Was Deliberately Not Done

- No additional 20-epoch training run was performed.
- No architectural complexity was added.
- No test-set performance was presented as a final result.
- No clinical diagnostic claim was made.

The baseline should be understood and stabilized before increasing model complexity.

---

## 15. Next Session

The next session begins with a training-stability diagnostic, examining:

1. Training batch class composition
2. Batch-to-batch SCHZ proportion
3. Single-class batches
4. Gradient norms
5. Model normalization layers
6. Dropout/regularization
7. Optimizer state
8. Learning-rate behavior
9. Potential slice-level redundancy
10. Subject-level behavior

The current model will not be modified until these factors are examined.

---

## 16. Day 4 Conclusion

Day 4 progressed NeuroFusion-Schizophrenia from a simple CNN training attempt to a **quantified baseline experiment with a clearly defined scientific problem**.

The stronger engineering result is not simply the ROC-AUC of 0.8603 — it's that the project now has:

```text
✓ Subject-independent split
✓ Verified CNN pipeline
✓ Class imbalance handling
✓ Stable checkpointing
✓ Quantified model performance
✓ Probability diagnostics
✓ Threshold analysis
✓ Identified optimization instability
✓ Reproducible experimental outputs
```

**Next milestone:** Diagnose the instability before attempting to make the CNN more sophisticated.
