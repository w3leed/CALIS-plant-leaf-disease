"""Backbones and the CALIS training objective.

`build_featlogits` wraps a standard ImageNet-pretrained backbone so that it returns both the last
convolutional feature map (used for the attention term and for Grad-CAM) and the class logits.

`CALIS` implements the composite objective: cross-entropy plus an attention-background penalty
(Latt), a background-invariance consistency term (Lbg), and a confusion-aware margin (Lconf).
"""

import numpy as np
import tensorflow as tf

from config import CFG, SEED

IMG_SIZE = CFG["img_size"]


def build_featlogits(name, num_classes, trainable_backbone):
    """Return a model mapping an image to (feature_map, logits) for the given backbone."""
    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    if name == "resnet50":
        base = tf.keras.applications.ResNet50(include_top=False, weights="imagenet", input_tensor=inputs)
        preprocess = tf.keras.applications.resnet.preprocess_input
    elif name == "efficientnetb0":
        base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_tensor=inputs)
        preprocess = tf.keras.applications.efficientnet.preprocess_input
    elif name == "mobilenetv2":
        base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_tensor=inputs)
        preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
    else:
        raise ValueError(f"Unknown backbone: {name}")

    base.trainable = trainable_backbone
    x = preprocess(inputs * 255.0)
    features = base(x, training=False)
    pooled = tf.keras.layers.GlobalAveragePooling2D(name="gap")(features)
    pooled = tf.keras.layers.Dropout(0.2, seed=SEED)(pooled)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(pooled)
    return tf.keras.Model(inputs, [features, logits], name=f"{name}_featlogits")


class CALIS(tf.keras.Model):
    """The CALIS training objective wrapped around a (feature_map, logits) backbone.

    Loss = cross-entropy
         + lambda_att * attention-background penalty
         + lambda_bg  * background-invariance consistency
         + lambda_margin * confusion-aware margin

    The per-class hard negative (the most frequently confused class) is supplied externally and is
    mined from the validation split only.
    """

    def __init__(self, featlogits_model, num_classes):
        super().__init__(name="CALIS")
        self.backbone = featlogits_model
        self.num_classes = num_classes
        # hard_negative[i] is the class most often confused with class i (mined on validation).
        self.hard_negative = tf.Variable(tf.fill([num_classes], -1), trainable=False, dtype=tf.int32)

        self.m_loss = tf.keras.metrics.Mean(name="loss")
        self.m_ce = tf.keras.metrics.Mean(name="ce")
        self.m_att = tf.keras.metrics.Mean(name="att")
        self.m_bg = tf.keras.metrics.Mean(name="bg")
        self.m_margin = tf.keras.metrics.Mean(name="margin")
        self.m_acc = tf.keras.metrics.SparseCategoricalAccuracy(name="acc")

        # Loss weights are stored as variables so the ablation can disable individual terms.
        self.w_att = tf.Variable(CFG["lambda_att"], trainable=False, dtype=tf.float32)
        self.w_bg = tf.Variable(CFG["lambda_bg"], trainable=False, dtype=tf.float32)
        self.w_margin = tf.Variable(CFG["lambda_margin"], trainable=False, dtype=tf.float32)

    @property
    def metrics(self):
        return [self.m_loss, self.m_ce, self.m_att, self.m_bg, self.m_margin, self.m_acc]

    def set_hard_negative(self, array):
        """Set the per-class hard-negative map (mined from the validation split)."""
        self.hard_negative.assign(tf.convert_to_tensor(array, tf.int32))

    def set_loss_weights(self, attention, background, margin):
        """Override the loss weights, used by the ablation study."""
        self.w_att.assign(attention)
        self.w_bg.assign(background)
        self.w_margin.assign(margin)

    def train_step(self, data):
        (image, background, mask), label = data
        with tf.GradientTape() as tape:
            features, logits = self.backbone(image, training=True)
            _, logits_background = self.backbone(background, training=True)

            # Standard classification term.
            cross_entropy = tf.reduce_mean(
                tf.keras.losses.sparse_categorical_crossentropy(label, logits, from_logits=True)
            )

            # Attention-background penalty: penalise feature activation outside the leaf mask.
            attention = tf.reduce_mean(tf.nn.relu(features), axis=-1, keepdims=True)
            attention = attention / (tf.reduce_max(attention, axis=(1, 2, 3), keepdims=True) + 1e-8)
            attention_full = tf.image.resize(attention, [IMG_SIZE, IMG_SIZE])
            attention_loss = (
                tf.reduce_sum(attention_full * (1.0 - mask)) / (tf.reduce_sum(attention_full) + 1e-8)
            )

            # Background-invariance: predictions should be stable under background replacement.
            p = tf.nn.softmax(logits, axis=-1)
            q = tf.nn.softmax(logits_background, axis=-1)
            background_loss = tf.reduce_mean(
                tf.reduce_sum(p * (tf.math.log(p + 1e-8) - tf.math.log(q + 1e-8)), axis=-1)
            )

            # Confusion-aware margin: enforce a margin between the true class and its hard negative.
            hard_neg = tf.gather(self.hard_negative, label)
            top2 = tf.math.top_k(logits, k=2).indices
            fallback = tf.where(top2[:, 0] == tf.cast(label, tf.int32), top2[:, 1], top2[:, 0])
            hard_neg = tf.where(hard_neg < 0, fallback, hard_neg)
            index = tf.range(tf.shape(logits)[0])
            logit_true = tf.gather_nd(logits, tf.stack([index, tf.cast(label, tf.int32)], axis=1))
            logit_hard = tf.gather_nd(logits, tf.stack([index, tf.cast(hard_neg, tf.int32)], axis=1))
            margin_loss = tf.reduce_mean(tf.nn.relu(CFG["margin_m"] - (logit_true - logit_hard)))

            loss = (
                cross_entropy
                + self.w_att * attention_loss
                + self.w_bg * background_loss
                + self.w_margin * margin_loss
            )
            l2 = tf.add_n(
                [tf.nn.l2_loss(v) for v in self.trainable_variables if "kernel" in v.name]
            ) * CFG["weight_decay"]
            loss = loss + l2

        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))

        self.m_loss.update_state(loss)
        self.m_ce.update_state(cross_entropy)
        self.m_att.update_state(attention_loss)
        self.m_bg.update_state(background_loss)
        self.m_margin.update_state(margin_loss)
        self.m_acc.update_state(label, p)
        return {m.name: m.result() for m in self.metrics}
