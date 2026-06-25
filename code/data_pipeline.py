"""Dataset preparation and the input pipeline.

This module indexes the PlantVillage image folder, produces a fixed stratified train/validation/
test split, computes a soft leaf mask from the image corners, and builds the TensorFlow input
pipeline. Each training/evaluation example is a tuple ((image, background_perturbed, mask), label)
so that the same batch can be used both for standard classification and for the
background-invariance and attention terms of the CALIS objective.
"""

from pathlib import Path
import numpy as np
import tensorflow as tf
import cv2
from sklearn.model_selection import train_test_split

from config import CFG, IMG_EXT, SEED

IMG_SIZE = CFG["img_size"]
AUTOTUNE = tf.data.AUTOTUNE


def find_image_root(root: Path) -> Path:
    """Return the directory that looks like an image-folder dataset.

    The dataset archive may contain nested directories; we select the directory whose immediate
    subdirectories hold the most images, i.e. the class-per-folder layout.
    """
    best, best_count = None, -1
    for d in [root] + [p for p in root.rglob("*") if p.is_dir()]:
        subdirs = [x for x in d.iterdir() if x.is_dir()]
        if len(subdirs) < 2:
            continue
        count = sum(
            sum(1 for f in sd.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXT)
            for sd in subdirs[:10]
        )
        if count > best_count:
            best_count, best = count, d
    if best is None:
        raise FileNotFoundError(f"No image-folder layout found under {root}")
    return best


def index_imagefolder(img_root: Path):
    """List all image paths and integer labels, sorted for deterministic ordering."""
    classes = sorted([d.name for d in img_root.iterdir() if d.is_dir()])
    class_to_index = {c: i for i, c in enumerate(classes)}
    paths, labels = [], []
    for c in classes:
        for f in sorted((img_root / c).rglob("*")):
            if f.is_file() and f.suffix.lower() in IMG_EXT:
                paths.append(str(f))
                labels.append(class_to_index[c])
    return np.array(paths), np.array(labels), classes


def stratified_split(paths, labels, train_ratio, val_ratio, seed):
    """Split into train/validation/test, preserving the class proportions in each subset."""
    test_ratio = 1.0 - train_ratio - val_ratio
    x_train, x_rest, y_train, y_rest = train_test_split(
        paths, labels, test_size=(val_ratio + test_ratio), random_state=seed, stratify=labels
    )
    val_fraction = val_ratio / (val_ratio + test_ratio)
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=(1.0 - val_fraction), random_state=seed, stratify=y_rest
    )
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def leaf_mask_from_corners(image_uint8):
    """Estimate a soft leaf mask from corner-background statistics.

    The four image corners are assumed to be background. We compute the mean background colour in
    the LAB colour space and mark pixels whose LAB distance from it exceeds the 55th percentile as
    leaf. Morphological opening/closing and a light Gaussian blur produce a soft mask in [0, 1].
    """
    h, w = image_uint8.shape[:2]
    corners = np.concatenate([
        image_uint8[0:10, 0:10].reshape(-1, 3), image_uint8[0:10, w - 10:w].reshape(-1, 3),
        image_uint8[h - 10:h, 0:10].reshape(-1, 3), image_uint8[h - 10:h, w - 10:w].reshape(-1, 3),
    ], axis=0).astype(np.uint8)

    lab = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2LAB).astype(np.float32)
    corners_lab = cv2.cvtColor(corners.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    background_mean = corners_lab.mean(axis=0, keepdims=True)

    distance = np.linalg.norm(lab.reshape(-1, 3) - background_mean, axis=1).reshape(h, w)
    mask = (distance > np.percentile(distance, 55)).astype(np.uint8)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)
    return np.clip(mask, 0.0, 1.0)[..., None].astype(np.float32)


# A single fixed generator is used for the background perturbation so that the Background
# Sensitivity Index is reproducible across runs.
_background_rng = np.random.default_rng(SEED)


def background_perturb(image_uint8, mask01):
    """Replace background pixels (outside the leaf mask) with a reproducible random field.

    Leaf pixels are left unchanged. This is the perturbation used to measure background
    sensitivity: a model that relies on the background changes its prediction under it.
    """
    image = image_uint8.astype(np.float32) / 255.0
    noise = _background_rng.random(image.shape).astype(np.float32)
    out = image * mask01 + noise * (1.0 - mask01)
    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


def _decode_resize(path):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    return tf.cast(tf.clip_by_value(image, 0, 255), tf.uint8)


@tf.function
def _augment(image_uint8):
    x = tf.cast(image_uint8, tf.float32) / 255.0
    x = tf.image.random_flip_left_right(x, seed=SEED)
    x = tf.image.random_brightness(x, 0.10, seed=SEED)
    x = tf.image.random_contrast(x, 0.85, 1.15, seed=SEED)
    return tf.clip_by_value(x, 0.0, 1.0)


def _attach_mask_and_background(image_uint8):
    def _numpy(u8):
        mask = leaf_mask_from_corners(u8)
        background = background_perturb(u8, mask)
        return mask, background

    mask, background = tf.numpy_function(_numpy, [image_uint8], [tf.float32, tf.uint8])
    mask.set_shape([IMG_SIZE, IMG_SIZE, 1])
    background.set_shape([IMG_SIZE, IMG_SIZE, 3])
    return mask, background


def make_dataset(paths, labels, training):
    """Build a batched tf.data pipeline yielding ((image, background, mask), label)."""
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(4096, seed=SEED, reshuffle_each_iteration=True)

    def _map(path, label):
        image_uint8 = _decode_resize(path)
        image = _augment(image_uint8) if training else tf.cast(image_uint8, tf.float32) / 255.0
        mask, background_uint8 = _attach_mask_and_background(tf.cast(image * 255.0, tf.uint8))
        background = tf.cast(background_uint8, tf.float32) / 255.0
        return (image, background, mask), tf.cast(label, tf.int32)

    return ds.map(_map, num_parallel_calls=AUTOTUNE).batch(CFG["batch_size"]).prefetch(AUTOTUNE)
