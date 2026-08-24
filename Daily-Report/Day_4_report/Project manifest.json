{
  "project": "NeuroFusion-Schizophrenia",
  "day": 4,
  "stage": "baseline_investigation",
  "status": "in_progress",
  "dataset": {
    "subjects": 175,
    "slices_total": 23800,
    "classes": { "CONTROL": 17000, "SCHZ": 6800 },
    "slice_shape": [224, 224],
    "dtype": "float32",
    "intensity_range": [0.0, 1.0]
  },
  "splits": {
    "train": { "slices": 16592, "subjects": 122 },
    "validation": { "slices": 3536, "subjects": 26 },
    "test": { "slices": 3672, "subjects": 27 }
  },
  "leakage_check": {
    "train_intersect_validation": 0,
    "train_intersect_test": 0,
    "validation_intersect_test": 0,
    "passed": true
  },
  "model": {
    "architecture": "CNN",
    "trainable_parameters": 101441,
    "batch_size": 32,
    "optimizer": "AdamW",
    "learning_rate": 0.0003,
    "weight_decay": 0.0001,
    "loss": "BCEWithLogitsLoss",
    "pos_weight_SCHZ": 2.4857,
    "scheduler": {
      "type": "ReduceLROnPlateau",
      "factor": 0.5,
      "patience": 1,
      "min_lr": 1e-6
    }
  },
  "best_checkpoint": {
    "epoch": 2,
    "file": "results/checkpoints/neurofusion_sz_best_stabilized.pt",
    "roc_auc": 0.8603,
    "accuracy": 0.7916,
    "sensitivity": 0.6460,
    "specificity": 0.8452,
    "precision": 0.6059,
    "f1": 0.6253
  },
  "known_issue": "validation behavior oscillates sharply between class-dominant prediction states across epochs 3 and 5; root cause not yet diagnosed",
  "raw_mri_data_location": "Kaggle persistent dataset (not committed to this repository)"
}
