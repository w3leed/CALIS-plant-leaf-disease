"""Fixed experimental configuration.

All hyperparameters and paths are centralised here so that every experiment in the paper runs
under exactly the same protocol. The values match those reported in the manuscript (Table 3).
"""

from pathlib import Path
import os
import random
import numpy as np
import tensorflow as tf

# Random seed used everywhere to make runs reproducible.
SEED = 42


def set_global_seed(seed: int = SEED) -> None:
    """Fix the seeds of the Python, NumPy and TensorFlow random generators."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# Output directory for all artifacts (metrics, predictions, tables, models).
OUT_DIR = Path("runs_v2")

# Core configuration.
CFG = {
    # PlantVillage on Kaggle.
    "plantvillage_slug": "emmarex/plantdisease",

    # Input and training settings.
    "img_size": 224,
    "batch_size": 32,
    "train_ratio": 0.70,   # gives 14,446 / 3,095 / 3,097 for PlantVillage
    "val_ratio": 0.15,
    "epochs_backbone": 20,
    "epochs_calis": 20,
    "early_stop_patience": 2,
    "lr": 1e-4,
    "weight_decay": 1e-5,

    # CALIS loss weights (attention, background-invariance, confusion margin) and margin size.
    "lambda_att": 0.5,
    "lambda_bg": 0.5,
    "lambda_margin": 0.5,
    "margin_m": 1.0,

    # Number of bootstrap resamples for confidence intervals.
    "n_bootstrap": 2000,
}

# Supported image extensions when indexing an image-folder dataset.
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
