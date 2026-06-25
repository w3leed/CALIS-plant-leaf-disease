"""Train the baselines and CALIS, then write the in-domain comparison and significance tests.

Run order:
  1. Prepare the dataset and the fixed split.
  2. Train each transfer-learning baseline (frozen backbone) and evaluate it.
  3. Select the most background-reliant backbone (highest BSI) for CALIS.
  4. Train CALIS, mining the hard-negative (confusion) map from the validation split only.
  5. Compare baseline and CALIS with bootstrap intervals and significance tests.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix
import kagglehub

from config import CFG, OUT_DIR, SEED, set_global_seed
from data_pipeline import (find_image_root, index_imagefolder, stratified_split, make_dataset)
from models import build_featlogits, CALIS
from metrics import (full_evaluation, collect_predictions, mcnemar_test, wilcoxon_test, save_json)

set_global_seed()
OUT_DIR.mkdir(parents=True, exist_ok=True)


def prepare_data():
    """Download PlantVillage and build the fixed train/validation/test datasets."""
    dataset_path = Path(kagglehub.dataset_download(CFG["plantvillage_slug"]))
    image_root = find_image_root(dataset_path)
    paths, labels, classes = index_imagefolder(image_root)
    (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = stratified_split(
        paths, labels, CFG["train_ratio"], CFG["val_ratio"], SEED
    )
    save_json(
        {"classes": classes, "n_train": int(len(tr_x)),
         "n_val": int(len(va_x)), "n_test": int(len(te_x))},
        OUT_DIR / "dataset_index.json",
    )
    return classes, (make_dataset(tr_x, tr_y, True),
                     make_dataset(va_x, va_y, False),
                     make_dataset(te_x, te_y, False))


def train_baseline(backbone, num_classes, train_ds, val_ds, test_ds):
    """Train a frozen-backbone transfer-learning baseline and evaluate it."""
    run_dir = OUT_DIR / f"baseline_{backbone}"
    featlogits = build_featlogits(backbone, num_classes, trainable_backbone=False)
    inputs = tf.keras.Input((CFG["img_size"], CFG["img_size"], 3))
    _, logits = featlogits(inputs, training=False)
    classifier = tf.keras.Model(inputs, logits)
    classifier.compile(
        optimizer=tf.keras.optimizers.Adam(CFG["lr"]),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
    )

    def image_only(ds):
        return ds.map(lambda inp, y: (inp[0], y), num_parallel_calls=tf.data.AUTOTUNE)

    classifier.fit(
        image_only(train_ds), validation_data=image_only(val_ds),
        epochs=CFG["epochs_backbone"],
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=CFG["early_stop_patience"], restore_best_weights=True)],
        verbose=1,
    )
    featlogits.save(run_dir / "best_featlogits.keras")

    inputs2 = tf.keras.Input((CFG["img_size"], CFG["img_size"], 3))
    logits2 = classifier(inputs2, training=False)
    dummy = tf.keras.layers.Lambda(lambda t: tf.zeros((tf.shape(t)[0], 1, 1, 1)))(inputs2)
    eval_model = tf.keras.Model(inputs2, [dummy, logits2])

    result = full_evaluation(eval_model, test_ds, num_classes, f"baseline_{backbone}", run_dir)
    result["params"] = int(np.sum(
        [np.prod(v.shape) for v in classifier.trainable_variables + classifier.non_trainable_variables]))
    save_json(result, run_dir / f"metrics_baseline_{backbone}.json")
    return result


def mine_hard_negatives(featlogits_model, val_ds, num_classes):
    """Mine, per class, the most frequently confused class using the validation split only."""
    y_true, y_pred, _ = collect_predictions(featlogits_model, val_ds)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    hard = np.full(num_classes, -1, np.int32)
    for i in range(num_classes):
        row = cm[i].copy()
        row[i] = 0
        if row.max() > 0:
            hard[i] = int(row.argmax())
    return hard


def train_calis(backbone, num_classes, train_ds, val_ds, test_ds,
                out_subdir=None, loss_weights=None):
    """Train CALIS, refreshing the validation-mined hard-negative map after each epoch."""
    out_subdir = out_subdir or f"calis_{backbone}"
    run_dir = OUT_DIR / out_subdir
    featlogits = build_featlogits(backbone, num_classes, trainable_backbone=True)
    model = CALIS(featlogits, num_classes)
    model.compile(optimizer=tf.keras.optimizers.Adam(CFG["lr"]))
    if loss_weights is not None:
        model.set_loss_weights(*loss_weights)

    best_val_ce, patience = float("inf"), 0
    for epoch in range(CFG["epochs_calis"]):
        model.fit(train_ds, epochs=1, verbose=1)
        model.set_hard_negative(mine_hard_negatives(model.backbone, val_ds, num_classes))

        val_ce = np.mean([
            tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(
                y, model.backbone(image, training=False)[1], from_logits=True)).numpy()
            for (image, _b, _m), y in val_ds
        ])
        if val_ce < best_val_ce:
            best_val_ce, patience = val_ce, 0
            model.backbone.save(run_dir / "best_featlogits.keras")
        else:
            patience += 1
            if patience >= CFG["early_stop_patience"]:
                break

    best = tf.keras.models.load_model(run_dir / "best_featlogits.keras", compile=False)
    return full_evaluation(best, test_ds, num_classes, out_subdir, run_dir)


def main():
    classes, (train_ds, val_ds, test_ds) = prepare_data()
    num_classes = len(classes)

    # Train and compare the baselines; the highest-BSI backbone is selected for CALIS.
    baselines = {bb: train_baseline(bb, num_classes, train_ds, val_ds, test_ds)
                 for bb in ["resnet50", "efficientnetb0", "mobilenetv2"]}
    pd.DataFrame([{"backbone": k, **{m: v[m] for m in ["acc", "macro_f1", "bsi_mean"]}}
                  for k, v in baselines.items()]).to_csv(
        OUT_DIR / "table_backbone_comparison.csv", index=False)
    selected = max(baselines, key=lambda k: baselines[k]["bsi_mean"])

    # Train CALIS on the selected backbone.
    calis = train_calis(selected, num_classes, train_ds, val_ds, test_ds)

    # Significance: paired comparison of baseline vs CALIS on the identical test set.
    b = np.load(OUT_DIR / f"baseline_{selected}" / f"preds_baseline_{selected}.npz")
    c = np.load(OUT_DIR / f"calis_{selected}" / f"preds_calis_{selected}.npz")
    save_json({
        "mcnemar_accuracy": mcnemar_test(b["y_true"], b["y_pred"], c["y_pred"]),
        "wilcoxon_bsi": wilcoxon_test(b["bsi"], c["bsi"]),
        "bsi_relative_reduction_pct": round(
            100 * (baselines[selected]["bsi_mean"] - calis["bsi_mean"]) / baselines[selected]["bsi_mean"], 1),
    }, OUT_DIR / "significance_tests.json")


if __name__ == "__main__":
    main()
