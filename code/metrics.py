"""Evaluation metrics, the Background Sensitivity Index, and statistical tests.

These functions produce the numbers reported in the manuscript: accuracy, Macro-F1, the
Background Sensitivity Index (BSI), 95% bootstrap confidence intervals, and the McNemar and
Wilcoxon significance tests.
"""

import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
from scipy import stats as scipy_stats

from config import CFG, SEED


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def collect_predictions(featlogits_model, dataset):
    """Return ground-truth labels, predicted labels, and softmax probabilities for a dataset."""
    y_true, y_pred, y_prob = [], [], []
    for (image, _background, _mask), label in dataset:
        _, logits = featlogits_model(image, training=False)
        prob = tf.nn.softmax(logits, axis=-1).numpy()
        y_true.append(label.numpy())
        y_pred.append(prob.argmax(axis=1))
        y_prob.append(prob)
    return np.concatenate(y_true), np.concatenate(y_pred), np.concatenate(y_prob)


def background_sensitivity_per_sample(featlogits_model, dataset):
    """Per-sample Background Sensitivity Index: |p(y|x) - p(y|x_background)| for the true class.

    Returning the per-sample array (rather than only the mean) allows bootstrap confidence
    intervals and the paired Wilcoxon test.
    """
    differences = []
    for (image, background, _mask), label in dataset:
        _, logits = featlogits_model(image, training=False)
        _, logits_bg = featlogits_model(background, training=False)
        p = tf.nn.softmax(logits, axis=-1).numpy()
        q = tf.nn.softmax(logits_bg, axis=-1).numpy()
        labels = label.numpy()
        rows = np.arange(len(labels))
        differences.append(np.abs(p[rows, labels] - q[rows, labels]))
    return np.concatenate(differences)


def bootstrap_ci(values, statistic=np.mean, n_resamples=None, seed=SEED, alpha=0.05):
    """95% bootstrap confidence interval for a statistic of a 1-D array of per-sample values."""
    n_resamples = n_resamples or CFG["n_bootstrap"]
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    point = float(statistic(values))
    n = len(values)
    samples = np.empty(n_resamples)
    for b in range(n_resamples):
        samples[b] = statistic(values[rng.integers(0, n, n)])
    low, high = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(low), float(high)


def macro_f1_ci(y_true, y_pred, n_resamples=None, seed=SEED):
    """Bootstrap confidence interval for Macro-F1, resampling at the example level."""
    n_resamples = n_resamples or CFG["n_bootstrap"]
    rng = np.random.default_rng(seed)
    point = f1_score(y_true, y_pred, average="macro")
    n = len(y_true)
    samples = [f1_score(y_true[idx], y_pred[idx], average="macro")
               for idx in (rng.integers(0, n, n) for _ in range(n_resamples))]
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(point), float(low), float(high)


def mcnemar_test(y_true, pred_a, pred_b):
    """McNemar's exact test on paired predictions of two models over the same test set."""
    a_correct = (pred_a == y_true)
    b_correct = (pred_b == y_true)
    b = int(np.sum(a_correct & ~b_correct))
    c = int(np.sum(~a_correct & b_correct))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    p_value = scipy_stats.binomtest(min(b, c), n, 0.5).pvalue
    return {"b": b, "c": c, "p_value": float(p_value)}


def wilcoxon_test(values_a, values_b):
    """Wilcoxon signed-rank test on paired per-sample values (e.g. BSI of two models)."""
    statistic, p_value = scipy_stats.wilcoxon(values_a, values_b)
    return {"statistic": float(statistic), "p_value": float(p_value)}


def full_evaluation(featlogits_model, dataset, num_classes, tag, out_dir):
    """Evaluate a model and write metrics, per-sample predictions, and the confusion matrix."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true, y_pred, y_prob = collect_predictions(featlogits_model, dataset)
    bsi = background_sensitivity_per_sample(featlogits_model, dataset)

    acc, acc_lo, acc_hi = bootstrap_ci((y_true == y_pred).astype(np.float32))
    f1, f1_lo, f1_hi = macro_f1_ci(y_true, y_pred)
    bsi_mean, bsi_lo, bsi_hi = bootstrap_ci(bsi)

    result = {
        "tag": tag,
        "acc": acc, "acc_ci": [acc_lo, acc_hi],
        "macro_f1": f1, "macro_f1_ci": [f1_lo, f1_hi],
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "bsi_mean": bsi_mean, "bsi_ci": [bsi_lo, bsi_hi],
        "bsi_median": float(np.median(bsi)),
    }
    save_json(result, out_dir / f"metrics_{tag}.json")
    np.savez(out_dir / f"preds_{tag}.npz", y_true=y_true, y_pred=y_pred, y_prob=y_prob, bsi=bsi)
    np.save(out_dir / f"cm_{tag}.npy", confusion_matrix(y_true, y_pred, labels=list(range(num_classes))))
    return result
