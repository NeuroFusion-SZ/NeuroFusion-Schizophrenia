"""NeuroFusion-SZ v2 data pipeline.

Manifest loading, the locked seed-42 subject-level split, and the PyTorch
dataset. Reproduces the Day 6 pipeline exactly: same subject ordering, same
split calls, same slice-path convention, no rescaling (slices are already 0-1).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

EXPECTED = {
    "slices": 44_800,
    "subjects": 175,
    "train_subjects": 122,
    "val_subjects": 26,
    "test_subjects": 27,
    "train_slices": 31_232,
    "val_slices": 6_656,
    "test_slices": 6_912,
}

REQUIRED_COLUMNS = ["subject_id", "diagnosis", "label", "slice_idx"]


def find_data_root(input_root="/kaggle/input"):
    """Locate the v2 dataset's data/ folder under the Kaggle input mount.

    A valid root holds metadata/v2_slice_manifest.csv AND processed/slices/all,
    so copies of the manifest inside notebook outputs are ignored.
    """
    for manifest in sorted(Path(input_root).rglob("v2_slice_manifest.csv")):
        root = manifest.parent.parent
        if manifest.parent.name == "metadata" and (root / "processed" / "slices" / "all").is_dir():
            return root
    raise FileNotFoundError(
        "No v2 dataset found under /kaggle/input. "
        "Attach elijahjunior/neurofusion-sz-v2 as a notebook input."
    )


def load_manifest(data_root, strict=True):
    """Read the slice manifest and resolve every slice to its physical path."""
    data_root = Path(data_root)
    df = pd.read_csv(data_root / "metadata" / "v2_slice_manifest.csv")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Manifest missing columns: {missing}")

    slice_root = data_root / "processed" / "slices" / "all"
    df["resolved_path"] = [
        str(slice_root / sid / f"{sid}_slice_{int(idx):03d}.npy")
        for sid, idx in zip(df["subject_id"], df["slice_idx"])
    ]

    n_missing = int((~df["resolved_path"].map(lambda p: Path(p).exists())).sum())
    if n_missing:
        raise FileNotFoundError(f"{n_missing:,} slice files could not be found")

    if strict:
        assert len(df) == EXPECTED["slices"], f"Expected 44,800 slices, got {len(df):,}"
        assert df["subject_id"].nunique() == EXPECTED["subjects"], "Expected 175 subjects"
    return df


def subject_split(df, seed=42, strict=True):
    """Locked subject-level split (122 / 26 / 27), identical to Day 6.

    Returns the manifest with a 'split' column and a one-row-per-subject table.
    """
    subjects = (
        df[["subject_id", "diagnosis", "label"]]
        .drop_duplicates("subject_id")
        .reset_index(drop=True)
    )
    n_subjects = len(subjects)
    n_temp = 53 if strict else round(n_subjects * 53 / 175)
    n_test = 27 if strict else round(n_subjects * 27 / 175)

    train_s, temp_s = train_test_split(
        subjects, test_size=n_temp, stratify=subjects["label"], random_state=seed
    )
    val_s, test_s = train_test_split(
        temp_s, test_size=n_test, stratify=temp_s["label"], random_state=seed
    )

    ids = {
        "train": set(train_s["subject_id"]),
        "val": set(val_s["subject_id"]),
        "test": set(test_s["subject_id"]),
    }
    assert not (ids["train"] & ids["val"]), "train/val subject overlap"
    assert not (ids["train"] & ids["test"]), "train/test subject overlap"
    assert not (ids["val"] & ids["test"]), "val/test subject overlap"

    lookup = {sid: name for name, members in ids.items() for sid in members}
    df = df.copy()
    df["split"] = df["subject_id"].map(lookup)
    assert df["split"].notna().all(), "Every slice must belong to a split"

    subjects = subjects.copy()
    subjects["split"] = subjects["subject_id"].map(lookup)

    if strict:
        for name in ("train", "val", "test"):
            assert len(ids[name]) == EXPECTED[f"{name}_subjects"], f"{name} subject count"
            assert (df["split"] == name).sum() == EXPECTED[f"{name}_slices"], f"{name} slice count"
    return df, subjects


class NeuroFusionDataset(Dataset):
    """One 224x224 float32 slice per item, returned as (1, H, W) plus a float label."""

    def __init__(self, dataframe):
        self.paths = dataframe["resolved_path"].tolist()
        self.labels = dataframe["label"].astype(int).tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        # Slices are already normalised to 0-1: do NOT divide by 255.
        image = np.load(self.paths[idx]).astype(np.float32, copy=True)
        image = torch.from_numpy(image).unsqueeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return image, label


def make_loaders(df, batch_size=64, num_workers=2):
    """Train loader shuffles; val/test keep manifest order so predictions align with rows."""
    loaders, frames = {}, {}
    for name in ("train", "val", "test"):
        frames[name] = df[df["split"] == name].reset_index(drop=True)
        loaders[name] = DataLoader(
            NeuroFusionDataset(frames[name]),
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders, frames
