"""Zero-shot cross-dataset evaluation.

Because the external datasets (PlantDoc, RoCoLe, BRACOL) span different crops and label spaces
that do not overlap with the PlantVillage taxonomy, a direct multi-class transfer is ill-posed.
We therefore evaluate a label-free Background Sensitivity Index on every dataset and, where a
healthy/diseased split is recoverable, a zero-shot binary accuracy. The model is applied as-is,
without any fine-tuning on the target data.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import kagglehub
from sklearn.metrics import f1_score

from config import CFG, OUT_DIR, IMG_EXT
from data_pipeline import leaf_mask_from_corners, background_perturb

IMG_SIZE = CFG["img_size"]
AUTOTUNE = tf.data.AUTOTUNE

TARGET_DATASETS = {
    "PlantDoc": "nirmalsankalana/plantdoc-dataset",
    "RoCoLe": "nirmalsankalana/rocole-a-robusta-coffee-leaf-images-dataset",
    "BRACOL": "jonatanfragoso/bracol-for-yolov8-detection",
}

# Keywords used to label a folder as diseased; folders without them are treated as healthy.
DISEASE_KEYWORDS = ["blight", "rust", "spot", "mold", "mildew", "virus", "mite", "bacterial",
                    "scab", "mosaic", "rot", "curl", "gall", "measle", "greening", "blast",
                    "smut", "septoria", "spider", "target", "yellow", "leaf_spot"]


def binary_label_with_source(path_lower):
    """Return (label, source): label 0 = healthy, 1 = diseased; source is "match" when a
    "healthy" or disease token decided the label and "fallback" when the path contains neither.

    The input is "<parent directory name>/<file name>" in lower case (see index_target).
    The "healthy" test runs first, so a path containing "unhealthy" would be labeled healthy.
    No image path in PlantDoc, RoCoLe or BRACOL contains "unhealthy", or both "healthy" and a
    disease token, so the test order affects no label in this study; the order is kept exactly
    as it was when the reported results were produced. See count_label_mapping.py.
    """
    if "healthy" in path_lower:
        return 0, "match"
    if any(keyword in path_lower for keyword in DISEASE_KEYWORDS):
        return 1, "match"
    return 0, "fallback"


def binary_label_from_path(path_lower):
    """Return 0 (healthy) or 1 (diseased) from an image path using disease keywords."""
    return binary_label_with_source(path_lower)[0]


def index_target(root):
    """List target images and their binary labels."""
    paths, labels = [], []
    for f in Path(root).rglob("*"):
        if f.is_file() and f.suffix.lower() in IMG_EXT:
            paths.append(str(f))
            labels.append(binary_label_from_path((f.parent.name + "/" + f.name).lower()))
    return np.array(paths), np.array(labels, np.int32)


def make_target_dataset(paths, labels):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def _map(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
        image = tf.cast(image, tf.float32) / 255.0

        def _numpy(u8):
            mask = leaf_mask_from_corners(u8)
            return mask, background_perturb(u8, mask)

        mask, background = tf.numpy_function(
            _numpy, [tf.cast(image * 255.0, tf.uint8)], [tf.float32, tf.uint8])
        mask.set_shape([IMG_SIZE, IMG_SIZE, 1])
        background.set_shape([IMG_SIZE, IMG_SIZE, 3])
        return (image, tf.cast(background, tf.float32) / 255.0, mask), tf.cast(label, tf.int32)

    return ds.map(_map, num_parallel_calls=AUTOTUNE).batch(CFG["batch_size"]).prefetch(AUTOTUNE)


def evaluate_target(model, dataset, healthy_indices):
    """Zero-shot binary accuracy and predicted-class BSI on a target dataset."""
    y_true, y_pred, bsi = [], [], []
    for (image, background, _mask), label in dataset:
        _, logits = model(image, training=False)
        _, logits_bg = model(background, training=False)
        p = tf.nn.softmax(logits, axis=-1).numpy()
        q = tf.nn.softmax(logits_bg, axis=-1).numpy()
        predicted = p.argmax(axis=1)
        binary = np.array([0 if k in healthy_indices else 1 for k in predicted])
        rows = np.arange(len(predicted))
        bsi.append(np.abs(p[rows, predicted] - q[rows, predicted]))  # predicted-class BSI
        y_true.append(label.numpy())
        y_pred.append(binary)
    y_true, y_pred, bsi = np.concatenate(y_true), np.concatenate(y_pred), np.concatenate(bsi)
    return {
        "acc": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "bsi_pred_mean": float(bsi.mean()),
        "n_healthy": int((y_true == 0).sum()),
        "n_diseased": int((y_true == 1).sum()),
    }


def main(classes):
    healthy_indices = {i for i, c in enumerate(classes) if "healthy" in c.lower()}
    baseline = tf.keras.models.load_model(
        OUT_DIR / "baseline_resnet50" / "best_featlogits.keras", compile=False)
    calis = tf.keras.models.load_model(
        OUT_DIR / "calis_resnet50" / "best_featlogits.keras", compile=False)

    rows = []
    for name, slug in TARGET_DATASETS.items():
        paths, labels = index_target(Path(kagglehub.dataset_download(slug)))
        if len(paths) == 0:
            continue
        dataset = make_target_dataset(paths, labels)
        rb = evaluate_target(baseline, dataset, healthy_indices)
        rc = evaluate_target(calis, dataset, healthy_indices)
        rows.append({"dataset": name,
                     "base_acc": rb["acc"], "calis_acc": rc["acc"],
                     "base_macro_f1": rb["macro_f1"], "calis_macro_f1": rc["macro_f1"],
                     "base_bsi": rb["bsi_pred_mean"], "calis_bsi": rc["bsi_pred_mean"]})
    pd.DataFrame(rows).to_csv(OUT_DIR / "table_cross_dataset.csv", index=False)
