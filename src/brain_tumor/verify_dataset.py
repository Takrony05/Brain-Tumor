"""Self-check anyone can run before training.

    python -m src.brain_tumor.verify_dataset

Prints PASS/FAIL for every item that must hold for a fair comparison between
the custom CNN and the transfer-learning model.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from PIL import Image

from .config import (
    BATCH_SIZE,
    CLASS_NAMES,
    IMG_SIZE,
    MANIFEST_PATH,
    NORMALIZE_MOBILENET,
    NORMALIZE_ZERO_ONE,
    PROCESSED_DIR,
    ROOT_DIR,
)

RESULTS: list[tuple[bool, str]] = []


def check(condition: bool, message: str) -> None:
    RESULTS.append((bool(condition), message))
    print(f"[{'PASS' if condition else 'FAIL'}] {message}")


def main() -> int:
    import tensorflow as tf

    from .data import class_names, make_datasets

    print("=== Files and label order ===")
    check(PROCESSED_DIR.exists(), f"prepared data exists: {PROCESSED_DIR}")
    check(MANIFEST_PATH.exists(), f"manifest exists: {MANIFEST_PATH}")
    if not (PROCESSED_DIR.exists() and MANIFEST_PATH.exists()):
        return 1

    manifest = pd.read_csv(MANIFEST_PATH)
    names = class_names()
    check(names == CLASS_NAMES, f"label order is {names}")

    print("\n=== Manifest vs disk ===")
    missing = [p for p in manifest["output_path"] if not (ROOT_DIR / p).exists()]
    check(not missing, f"all {len(manifest):,} manifest files exist on disk ({len(missing)} missing)")

    per_split = manifest.groupby("split").size().to_dict()
    expected = {"train": 5040, "val": 560, "test": 1600}
    check(
        all(per_split.get(split, 0) <= expected[split] for split in expected),
        f"split sizes do not exceed the planned sizes: {per_split}",
    )
    check(
        manifest.groupby("source_path")["split"].nunique().max() == 1,
        "no image is used in more than one split",
    )

    on_disk = sum(1 for _ in PROCESSED_DIR.rglob("*.jpg"))
    check(on_disk == len(manifest), f"image count on disk matches manifest ({on_disk:,})")

    print("\n=== Image format ===")
    sample = manifest.sample(n=40, random_state=0)
    wrong = []
    for _, row in sample.iterrows():
        with Image.open(ROOT_DIR / row["output_path"]) as img:
            if img.size != (IMG_SIZE[1], IMG_SIZE[0]) or img.mode != "RGB":
                wrong.append(row["output_path"])
    check(not wrong, f"sampled images are {IMG_SIZE[1]}x{IMG_SIZE[0]} RGB ({len(wrong)} wrong)")

    print("\n=== TensorFlow datasets ===")
    for normalize, expected_range in ((NORMALIZE_ZERO_ONE, (0.0, 1.0)), (NORMALIZE_MOBILENET, (-1.0, 1.0))):
        train_ds, val_ds, test_ds, ds_names = make_datasets(
            normalize=normalize, batch_size=BATCH_SIZE
        )
        for images, labels in train_ds.take(1):
            check(
                tuple(images.shape[1:]) == (IMG_SIZE[0], IMG_SIZE[1], 3),
                f"[{normalize}] image shape is {IMG_SIZE[0]}x{IMG_SIZE[1]}x3 (got {tuple(images.shape[1:])})",
            )
            check(
                labels.shape[1] == len(CLASS_NAMES),
                f"[{normalize}] labels are one-hot with {len(CLASS_NAMES)} classes (got {labels.shape[1]})",
            )
            low, high = float(tf.reduce_min(images)), float(tf.reduce_max(images))
            check(
                expected_range[0] - 1e-5 <= low and high <= expected_range[1] + 1e-5,
                f"[{normalize}] pixel range within {expected_range} (got {low:.3f}..{high:.3f})",
            )
        check(
            ds_names == names,
            f"[{normalize}] dataset class order matches manifest: {ds_names}",
        )
        check(
            val_ds.cardinality().numpy() > 0 and test_ds.cardinality().numpy() > 0,
            f"[{normalize}] validation and test sets load",
        )

    print("\n=== Reproducibility ===")
    first = next(iter(make_datasets(normalize=NORMALIZE_ZERO_ONE, batch_size=4)[0]))[0]
    second = next(iter(make_datasets(normalize=NORMALIZE_ZERO_ONE, batch_size=4)[0]))[0]
    check(
        bool(np.allclose(first.numpy(), second.numpy())),
        "same seed yields the same first training batch",
    )

    failed = [message for ok, message in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    if failed:
        print("\nFailed checks:")
        for message in failed:
            print(f" - {message}")
        return 1
    print("Dataset is ready for training.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
