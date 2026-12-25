"""Step 4 - the shared data-loading API used by both models.

Usage (identical for the custom CNN and for MobileNetV2):

    from dataset_loader import make_datasets

    # custom CNN  -> pixels in [0, 1]
    train_ds, val_ds, test_ds, class_names = make_datasets(normalize="zero_one")

    # MobileNetV2 -> pixels in [-1, 1]
    train_ds, val_ds, test_ds, class_names = make_datasets(normalize="mobilenet")

Both calls read exactly the same prepared files in exactly the same order, so
the comparison between the two models is fair by construction.
"""

from __future__ import annotations

import json
from pathlib import Path

import tensorflow as tf

from .config import (
    BATCH_SIZE,
    CLASS_INDICES,
    CLASS_INDICES_PATH,
    IMG_CHANNELS,
    IMG_SIZE,
    MANIFEST_PATH,
    NORMALIZE_MOBILENET,
    NORMALIZE_NONE,
    NORMALIZE_ZERO_ONE,
    PROCESSED_DIR,
    ROOT_DIR,
    SEED,
)

AUTOTUNE = tf.data.AUTOTUNE


# ---------------------------------------------------------------------------
# Label contract
# ---------------------------------------------------------------------------
def class_names() -> list[str]:
    """Label order, read from data/class_indices.json (falls back to config)."""
    if Path(CLASS_INDICES_PATH).exists():
        mapping = json.loads(Path(CLASS_INDICES_PATH).read_text(encoding="utf-8"))
    else:
        mapping = CLASS_INDICES
    return [name for name, _ in sorted(mapping.items(), key=lambda item: item[1])]


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------
def _normalizer(mode: str):
    """Return a callable/dataset layer applying the requested pixel scaling."""
    mode = (mode or NORMALIZE_NONE).lower()
    if mode == NORMALIZE_NONE:
        return None
    if mode == NORMALIZE_ZERO_ONE:
        return tf.keras.layers.Rescaling(1.0 / 255.0)
    if mode == NORMALIZE_MOBILENET:
        # same formula Keras uses for MobileNetV2: x / 127.5 - 1
        return lambda images: tf.keras.applications.mobilenet_v2.preprocess_input(images)
    raise ValueError(
        f"Unknown normalize={mode!r}. Use 'zero_one', 'mobilenet' or 'none'."
    )


def _augmenter():
    """Light, label-preserving augmentation. Only ever applied to train."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=SEED),
            tf.keras.layers.RandomRotation(0.04, fill_mode="nearest", seed=SEED),
            tf.keras.layers.RandomZoom(0.10, fill_mode="nearest", seed=SEED),
            tf.keras.layers.RandomTranslation(0.05, 0.05, fill_mode="nearest", seed=SEED),
        ],
        name="augmentation",
    )


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------
def make_datasets(
    normalize: str = NORMALIZE_ZERO_ONE,
    batch_size: int = BATCH_SIZE,
    image_size: tuple[int, int] = IMG_SIZE,
    augment: bool = False,
    seed: int = SEED,
    cache: bool = False,
):
    """Return ``(train_ds, val_ds, test_ds, class_names)``.

    Parameters
    ----------
    normalize : 'zero_one' (custom CNN), 'mobilenet' (MobileNetV2) or 'none'.
    augment   : adds light augmentation to the training set only.
    cache     : keep decoded batches in RAM (faster, needs ~3 GB for train).
    """
    if not PROCESSED_DIR.exists():
        raise FileNotFoundError(
            f"{PROCESSED_DIR} not found - run: python -m src.brain_tumor.build_dataset"
        )

    names = class_names()
    normalizer = _normalizer(normalize)
    augmenter = _augmenter() if augment else None

    datasets = {}
    for split in ("train", "val", "test"):
        is_train = split == "train"
        ds = tf.keras.utils.image_dataset_from_directory(
            PROCESSED_DIR / split,
            label_mode="categorical",       # one-hot -> 4 outputs, loss='categorical_crossentropy'
            class_names=names,              # frozen label order
            color_mode="rgb",
            image_size=tuple(image_size),
            batch_size=batch_size,
            shuffle=is_train,
            seed=seed if is_train else None,
        )
        if normalizer is not None:
            if isinstance(normalizer, tf.keras.layers.Layer):
                ds = ds.map(lambda x, y: (normalizer(x), y), num_parallel_calls=AUTOTUNE)
            else:
                ds = ds.map(lambda x, y: (normalizer(x), y), num_parallel_calls=AUTOTUNE)
        # Cache before augmenting: caching afterwards would replay the same
        # augmented images every epoch.
        if cache:
            ds = ds.cache()
        if is_train and augmenter is not None:
            ds = ds.map(
                lambda x, y: (augmenter(x, training=True), y), num_parallel_calls=AUTOTUNE
            )
        datasets[split] = ds.prefetch(AUTOTUNE)

    return datasets["train"], datasets["val"], datasets["test"], names


def make_path_dataset(
    split: str,
    normalize: str = NORMALIZE_ZERO_ONE,
    batch_size: int = BATCH_SIZE,
    image_size: tuple[int, int] = IMG_SIZE,
    unique_only: bool = False,
):
    """Same images as ``make_datasets`` but also yields the file path.

    Useful for confusion matrices / error analysis:

        for images, labels, paths in make_path_dataset("test", "mobilenet"):
            ...

    ``unique_only=True`` keeps one image per duplicate group. The official
    test set contains 272 duplicate scans (same patient/slice saved several
    times); using this flag gives the "each scan counted once" metric.
    """
    import pandas as pd

    if split not in {"train", "val", "test"}:
        raise ValueError("split must be 'train', 'val' or 'test'")
    manifest = pd.read_csv(MANIFEST_PATH)
    subset = manifest[manifest["split"] == split].copy()

    if unique_only:
        subset["duplicate_group"] = subset["duplicate_group"].fillna("")
        grouped = (
            subset[subset["duplicate_group"] != ""]
            .sort_values(["duplicate_group", "file_name"])
            .drop_duplicates(subset=["duplicate_group"], keep="first")
        )
        ungrouped = subset[subset["duplicate_group"] == ""]
        subset = pd.concat([ungrouped, grouped])

    subset = subset.sort_values(["class_name", "file_name"]).reset_index(drop=True)
    paths = [str(ROOT_DIR / path) for path in subset["output_path"]]
    labels = tf.keras.utils.to_categorical(
        subset["class_index"].to_numpy(), num_classes=len(class_names())
    )

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    normalizer = _normalizer(normalize)

    def load(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_jpeg(image, channels=IMG_CHANNELS)
        image = tf.image.resize(image, image_size, method="bilinear")
        image = tf.cast(image, tf.float32)
        if normalizer is not None:
            image = normalizer(image)
        return image, label, path

    ds = ds.map(load, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds


def dataset_sizes() -> dict[str, int]:
    """Number of images per split, straight from the manifest."""
    import pandas as pd

    manifest = pd.read_csv(MANIFEST_PATH)
    return manifest.groupby("split").size().to_dict()
