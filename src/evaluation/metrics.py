"""Evaluation for NeuroFusion-SZ.

Slice-level and participant-level metrics are kept separate. Participant
predictions are the mean SCHZ probability over that participant's slices.
Thresholds are chosen on validation data only; the test split is never used
for selection.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def binary_metrics(labels, probs, threshold=0.5):
    """Confusion-matrix metrics at one threshold plus threshold-free AUCs."""
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()

    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
    both_classes = len(np.unique(labels)) == 2

    return {
        "threshold": float(threshold),
        "n": int(len(labels)),
        "accuracy": float((tp + tn) / len(labels)),
        "balanced_accuracy": float((sens + spec) / 2),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(prec),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(labels, probs)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(labels, probs)) if both_classes else float("nan"),
        "predicted_positive_rate": float(preds.mean()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def threshold_sweep(labels, probs, thresholds=None):
    """Metrics across a grid of thresholds (for the threshold-behaviour figure)."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.951, 0.05), 2)
    return pd.DataFrame([binary_metrics(labels, probs, t) for t in thresholds])


def youden_threshold(labels, probs):
    """Threshold maximising sensitivity + specificity - 1. Validation data only."""
    sweep = threshold_sweep(labels, probs, np.round(np.arange(0.01, 0.991, 0.01), 2))
    j = sweep["sensitivity"] + sweep["specificity"] - 1
    return float(sweep.loc[j.idxmax(), "threshold"])


def aggregate_subjects(frame, prob_col="prob"):
    """One row per participant: mean slice probability and the participant label."""
    return (
        frame.groupby("subject_id")
        .agg(label=("label", "first"), diagnosis=("diagnosis", "first"),
             mean_prob=(prob_col, "mean"), n_slices=(prob_col, "size"))
        .reset_index()
    )
