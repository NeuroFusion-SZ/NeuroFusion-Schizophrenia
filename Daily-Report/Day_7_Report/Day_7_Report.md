# NeuroFusion-SZ v2 — Day 7

## Class weighting test and a working code pipeline

**Date:** 26 October 2026 · **Stage:** prediction-bias investigation · **Status:** research investigation, not a diagnostic tool

---

## 1. Why this run

Day 6 reached a validation ROC-AUC of 0.8030 but caught only 15.68% of SCHZ slices at the 0.50 threshold. Reading the Day 6 notebook showed that its loss was `BCEWithLogitsLoss()` with **no `pos_weight`**, whereas Day 4 trained with `pos_weight = 2.4857` and reached 64.6% sensitivity on the earlier dataset.

Day 7 tests that single hypothesis: **was the CONTROL bias caused by dropping class weighting?**

## 2. What changed, and what did not

| Setting | Day 6 | Day 7 |
| --- | --- | --- |
| Data, split, seed 42 | 175 subjects, 122 / 26 / 27 | identical (re-verified, zero overlap) |
| Model | NeuroFusionCNN, 249,281 params | identical |
| Optimiser | AdamW, lr 1e-4, wd 1e-4, clip 5.0, batch 64, 5 epochs | identical |
| Loss | `BCEWithLogitsLoss()` | `BCEWithLogitsLoss(pos_weight=2.4857)` |
| Model evaluated | final epoch (5) | lowest validation loss (epoch 4); final epoch also reported |

Validation loss is computed without weighting in both runs so the numbers stay comparable.

## 3. Training history

| Epoch | Train loss | Val loss | Val acc | Val sensitivity | Val specificity | Val ROC-AUC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.9105 | 0.9473 | 32.83% | 99.83% | 8.14% | 0.6899 |
| 2 | 0.8168 | 0.5446 | 76.02% | 68.92% | 78.64% | 0.8277 |
| 3 | 0.7651 | 1.2150 | 30.21% | 100.00% | 4.50% | 0.7452 |
| 4 | 0.7290 | 0.5301 | 75.47% | 9.26% | 99.86% | 0.7458 |
| 5 | 0.6882 | 0.5390 | 76.47% | 16.07% | 98.73% | 0.7506 |

![Loss curves](01_day7_loss_curves.png)

![Class behaviour by epoch](02_day7_class_behaviour_by_epoch.png)

## 4. Day 6 vs Day 7 — validation slices at threshold 0.50

| Metric | Day 6 (final epoch) | Day 7 (best epoch 4) |
| --- | ---: | ---: |
| ROC-AUC | 0.8030 | 0.7458 |
| Accuracy | 0.7695 | 0.7547 |
| Balanced accuracy | 0.5760 | 0.5456 |
| Sensitivity | 0.1568 | 0.0926 |
| Specificity | 0.9953 | 0.9986 |
| F1-score | 0.2681 | 0.1690 |

Day 7 final epoch (5) for a like-for-like comparison with Day 6: sensitivity 16.07%, specificity 98.73%, ROC-AUC 0.7506.

![Confusion matrices](03_day6_vs_day7_confusion_matrices.png)

**Finding.** At threshold 0.50, slice-level sensitivity went from 15.68% (Day 6) to 9.26% (Day 7, epoch 4) and specificity from 99.53% to 99.86%. **The hypothesis is not supported:** class weighting did not remove the CONTROL bias.

The more important result is instability. Training accuracy rose smoothly, but validation behaviour swung between extremes: at epochs 1 and 3 the model labelled almost every slice SCHZ (specificity below 20%), while at epochs 4 and 5 it labelled almost every slice CONTROL (sensitivity below 20%). Day 4 recorded the same pattern on the earlier dataset. The Day 6 CONTROL bias is therefore best read as one snapshot of an unstable decision boundary, not a fixed property of the model.

Model selection matters here. Choosing the epoch with the lowest validation loss picked epoch 4, a CONTROL-biased state. Epoch 2 had the best balance (sensitivity 68.92%, specificity 78.64%, ROC-AUC 0.8277). On imbalanced data, validation loss can favour the majority class, so a class-balanced selection criterion is needed.

Ranking held up better than the threshold: participant-level ROC-AUC at epoch 4 was 0.962. With only 7 SCHZ participants this estimate is very uncertain.

## 5. Operating points and participant-level results

Participant predictions are the mean SCHZ probability over each participant's 256 slices. The tuned threshold was chosen on **validation** slices (Youden's J), so the tuned rows are optimistic. They show what is achievable, not an unbiased estimate. The test split was not evaluated.

| Level | Threshold | Sensitivity | Specificity | Balanced acc. | ROC-AUC | TP / FN / TN / FP |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Slices | 0.50 | 9.26% | 99.86% | 54.56% | 0.7458 | 166 / 1626 / 4857 / 7 |
| Slices | 0.13 | 78.57% | 62.25% | 70.41% | 0.7458 | 1408 / 384 / 3028 / 1836 |
| Participants | 0.50 | 0.00% | 100.00% | 50.00% | 0.9624 | 0 / 7 / 19 / 0 |
| Participants | 0.13 | 100.00% | 21.05% | 60.53% | 0.9624 | 7 / 0 / 4 / 15 |

The participant rows marked with the tuned threshold apply the *slice*-tuned threshold to participant means, which is not the right operating point for averaged probabilities. A separate participant threshold would need its own validation; 26 participants is too few to tune one reliably.

The validation set has only **7 SCHZ and 19 CONTROL participants**, so one participant moves participant-level sensitivity by about 14 percentage points.

![Validation ROC](04_day7_validation_roc.png)

![Participant-level probabilities](05_day7_subject_level_probabilities.png)

## 6. Corrections to earlier records

- **Architecture.** The v2 model is a plain four-block 2D CNN with 249,281 parameters, not a residual network. The 101,441-parameter model belongs to Day 4 on the earlier 23,800-slice dataset.
- **Day 6 evaluated the final epoch.** Its checkpoint was saved after epoch 5. The Day 6 metrics (76.95% accuracy, 15.68% sensitivity) therefore describe epoch 5, not the epoch-4 best.
- **Mislabelled confusion matrix.** A confusion matrix of 4,626 / 238 / 1,150 / 642 that appeared in the Day 6 PDF gives 79.15% accuracy, which matches Day 5 epoch 1 exactly. It most likely came from the Day 5 run. The Day 6 figure in this repository (4,841 / 23 / 1,511 / 281) matches the Day 6 metrics.

## 7. Code now in the repository

The pipeline used for this run is committed under `src/`, replacing the empty placeholders:

| File | Contents |
| --- | --- |
| `src/data/loader.py` | manifest loading, locked seed-42 subject split with leakage checks, PyTorch dataset and loaders |
| `src/models/cnn.py` | `NeuroFusionCNN` (replaces the empty `cnn3d.py`; the model is 2D) |
| `src/evaluation/metrics.py` | slice and participant metrics, threshold sweep, validation-only threshold selection |
| `src/pipeline.py` | training loop with per-epoch class metrics, best and final checkpoints |
| `configs/config.yaml` | the exact Day 7 configuration |

Checkpoints and raw MRI slices are not committed. They live in the Kaggle notebook output and the `elijahjunior/neurofusion-sz-v2` dataset.

## 8. Limitations

- Five epochs, one seed, and one validation set of 26 participants. Differences of a few points may not survive a different seed.
- Thresholds tuned on validation are not evaluated on independent data.
- No test-set result is reported. No clinical claim is made.

## 9. Next step

Diagnose the epoch-to-epoch instability before tuning anything else. Candidate causes to test one at a time: (1) BatchNorm running statistics, by evaluating each epoch with and without them; (2) the learning rate, with a lower rate or warm-up and decay; (3) the order and composition of training batches. Select checkpoints by a class-balanced validation metric, and repeat over three seeds before any single, final test-set evaluation.

---

*Environment: Tesla T4, PyTorch 2.11.0+cu128. Artifacts: `day7_metrics.json`, `day7_training_history.csv`, `day7_threshold_sweep.csv`. Participant-level predictions are kept private.*
