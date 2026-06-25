"""Explanation-faithfulness metrics and confusion-reduction analysis.

For a sample of test images we compute Grad-CAM for each model and measure how much of the
explanation falls on the leaf (leaf-IoU, leaf-fraction) and whether the highlighted regions are
causally important (insertion and deletion area-under-curve). We also compare the most frequent
baseline confusion pairs against their rates under CALIS.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import cv2
from sklearn.metrics import confusion_matrix

from config import CFG, OUT_DIR

IMG_SIZE = CFG["img_size"]


def grad_cam(model, image_batch, class_index):
    """Grad-CAM from a (feature_map, logits) model, returned as a [0, 1] heatmap."""
    image_batch = tf.convert_to_tensor(image_batch, tf.float32)
    with tf.GradientTape() as tape:
        features, logits = model(image_batch, training=False)
        rows = tf.stack(
            [tf.range(tf.shape(logits)[0]), tf.cast(class_index, tf.int32)], axis=1)
        target = tf.gather_nd(logits, rows)
    gradients = tape.gradient(target, features)
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))
    cam = cam / (tf.reduce_max(cam, axis=(1, 2), keepdims=True) + 1e-8)
    cam = tf.image.resize(cam[..., None], [IMG_SIZE, IMG_SIZE])[..., 0]
    return cam.numpy()


def leaf_iou(cam, mask, threshold=0.5):
    """Intersection-over-union between the thresholded heatmap and the leaf mask."""
    a = cam >= threshold
    b = mask[..., 0] >= 0.5
    return float(np.logical_and(a, b).sum() / (np.logical_or(a, b).sum() + 1e-8))


def leaf_fraction(cam, mask):
    """Fraction of the explanation mass that falls on the leaf region."""
    return float((cam * mask[..., 0]).sum() / (cam.sum() + 1e-8))


def insertion_deletion_auc(model, image, cam, class_index, steps=8):
    """Insertion and deletion area-under-curve for one image.

    Deletion progressively removes the most salient pixels; insertion progressively reveals them
    over a blurred background. Lower deletion AUC and higher insertion AUC indicate more faithful
    explanations.
    """
    order = np.argsort(-cam.reshape(-1))
    n = len(order)
    blurred = cv2.GaussianBlur((image * 255).astype(np.uint8), (0, 0), 8).astype(np.float32) / 255.0
    deletion, insertion = [], []
    for s in range(steps + 1):
        k = int(s / steps * n)
        keep = np.ones(n, np.float32)
        keep[order[:k]] = 0.0
        keep = keep.reshape(IMG_SIZE, IMG_SIZE, 1)
        deletion.append(image * keep)
        insertion.append(image * (1 - keep) + blurred * keep)
    batch = np.stack(deletion + insertion, axis=0).astype(np.float32)
    _, logits = model(batch, training=False)
    probs = tf.nn.softmax(logits, axis=-1).numpy()[:, class_index]
    xs = np.linspace(0, 1, steps + 1)
    half = steps + 1
    return float(np.trapezoid(probs[:half], xs)), float(np.trapezoid(probs[half:], xs))


def faithfulness(model, images, masks):
    """Average faithfulness metrics over a sample of images."""
    iou, frac, deletion, insertion = [], [], [], []
    for image, mask in zip(images, masks):
        _, logits = model(image[None], training=False)
        c = int(tf.nn.softmax(logits, axis=-1).numpy()[0].argmax())
        cam = grad_cam(model, image[None], np.array([c]))[0]
        iou.append(leaf_iou(cam, mask))
        frac.append(leaf_fraction(cam, mask))
        d, i = insertion_deletion_auc(model, image, cam, c)
        deletion.append(d)
        insertion.append(i)
    return {"leaf_iou": float(np.mean(iou)), "leaf_fraction": float(np.mean(frac)),
            "deletion_auc": float(np.mean(deletion)), "insertion_auc": float(np.mean(insertion))}


def confusion_reduction(num_classes, classes, top_k=10):
    """Compare the top baseline confusion pairs against their rates under CALIS."""
    baseline = np.load(OUT_DIR / "baseline_resnet50" / "preds_baseline_resnet50.npz")
    calis = np.load(OUT_DIR / "calis_resnet50" / "preds_calis_resnet50.npz")
    labels = baseline["y_true"]
    cm_b = confusion_matrix(labels, baseline["y_pred"], labels=list(range(num_classes)))
    cm_c = confusion_matrix(labels, calis["y_pred"], labels=list(range(num_classes)))

    def rate(cm, i, j):
        total = cm[i].sum()
        return cm[i, j] / total if total else 0.0

    pairs = [(i, j, rate(cm_b, i, j))
             for i in range(num_classes) for j in range(num_classes)
             if i != j and cm_b[i, j] > 0]
    pairs.sort(key=lambda t: t[2], reverse=True)

    rows = []
    for i, j, rb in pairs[:top_k]:
        rc = rate(cm_c, i, j)
        rows.append({"true": classes[i], "pred": classes[j],
                     "baseline_rate_%": round(100 * rb, 2),
                     "calis_rate_%": round(100 * rc, 2),
                     "reduction_%": round(100 * (rb - rc) / rb, 1) if rb else 0.0})
    pd.DataFrame(rows).to_csv(OUT_DIR / "table_confusion_reduction.csv", index=False)
