"""Training and inference loops for NeuroFusion-SZ.

Every epoch records validation loss plus class-specific behaviour
(sensitivity, specificity, ROC-AUC), so a CONTROL-biased model is visible
during training rather than only afterwards. Checkpoints are kept for both
the best epoch (lowest validation loss) and the final epoch.
"""

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.evaluation.metrics import binary_metrics


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def slice_pos_weight(train_frame):
    """negatives / positives over training slices, applied to SCHZ (label 1)."""
    n_pos = int((train_frame["label"] == 1).sum())
    n_neg = int((train_frame["label"] == 0).sum())
    return n_neg / n_pos


@torch.no_grad()
def predict(model, loader, device, criterion=None):
    """Return (probabilities, labels, mean loss) in loader order."""
    model.eval()
    probs, labels, loss_sum = [], [], 0.0
    for images, y in loader:
        images = images.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(images)
        if criterion is not None:
            loss_sum += criterion(logits, y).item() * images.size(0)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.cpu().numpy())
    probs, labels = np.concatenate(probs), np.concatenate(labels).astype(int)
    return probs, labels, loss_sum / len(labels)


def train_one_epoch(model, loader, criterion, optimizer, device, max_grad_norm):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for images, y in loader:
        images = images.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        loss_sum += loss.item() * images.size(0)
        correct += ((torch.sigmoid(logits) >= 0.5).float() == y).sum().item()
        total += y.size(0)
    return loss_sum / total, correct / total


def run_training(model, loaders, cfg, device, checkpoint_dir, pos_weight=None):
    """Train for cfg['epochs']; save best-by-val-loss and final checkpoints."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    weight = None if pos_weight is None else torch.tensor([pos_weight], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
    # Unweighted loss for reporting, so validation loss stays comparable with Day 6.
    report_criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    history, best_loss = [], float("inf")
    for epoch in range(1, cfg["epochs"] + 1):
        start = time.time()
        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device, cfg["max_grad_norm"]
        )
        val_probs, val_labels, val_loss = predict(model, loaders["val"], device, report_criterion)
        m = binary_metrics(val_labels, val_probs, 0.5)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_acc,
            "val_accuracy": m["accuracy"],
            "val_sensitivity": m["sensitivity"],
            "val_specificity": m["specificity"],
            "val_roc_auc": m["roc_auc"],
            "val_pred_schz_rate": m["predicted_positive_rate"],
            "minutes": (time.time() - start) / 60,
        }
        history.append(row)

        state = {"model_state_dict": model.state_dict(), "epoch": epoch, "config": cfg,
                 "pos_weight": pos_weight, "history": history}
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(state, checkpoint_dir / "day7_best.pt")
        torch.save(state, checkpoint_dir / "day7_last.pt")

        print(
            f"Epoch {epoch}/{cfg['epochs']} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {m['accuracy']:.4f} sens {m['sensitivity']:.4f} "
            f"spec {m['specificity']:.4f} AUC {m['roc_auc']:.4f} | {row['minutes']:.1f} min"
        )
    return history
