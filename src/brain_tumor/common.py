"""Shared helpers: discover raw files, build the file inventory and assign splits.

The split assignment lives here (and only here) so that cleaning, dataset
building and the manifest all agree on exactly which image belongs to which
split.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import (
    CLASS_NAMES,
    IMAGE_EXTENSIONS,
    RAW_DIR,
    RAW_SPLITS,
    SEED,
    VAL_FRACTION,
)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def iter_raw_images(raw_dir: Path = RAW_DIR):
    """Yield ``(raw_split, logical_split, class_name, path)`` for every image.

    ``raw_split``   : "Training" / "Testing" (names on disk)
    ``logical_split``: "train" / "test"      (names used in code)
    """
    for raw_split, logical_split in RAW_SPLITS.items():
        base = raw_dir / raw_split
        if not base.is_dir():
            raise FileNotFoundError(f"Missing dataset folder: {base}")
        for class_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            class_name = class_dir.name.lower()
            for path in sorted(class_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    yield raw_split, logical_split, class_name, path


def build_inventory(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """One row per raw image with basic metadata (never modifies the file)."""
    rows = []
    for raw_split, logical_split, class_name, path in iter_raw_images(raw_dir):
        row = {
            "raw_split": raw_split,
            "original_split": logical_split,
            "class_name": class_name,
            "file_name": path.name,
            "source_path": path.relative_to(raw_dir.parent).as_posix(),
            "file_size": path.stat().st_size,
            "width": np.nan,
            "height": np.nan,
            "mode": None,
            "format": None,
            "readable": True,
            "read_error": "",
        }
        try:
            with Image.open(path) as img:
                row["width"], row["height"] = img.size
                row["mode"] = img.mode
                row["format"] = img.format
        except Exception as exc:  # unreadable header -> flagged for cleaning
            row["readable"] = False
            row["read_error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    inventory = pd.DataFrame(rows)
    inventory["class_index"] = inventory["class_name"].map(
        {name: i for i, name in enumerate(CLASS_NAMES)}
    )
    if inventory["class_index"].isna().any():
        unknown = sorted(inventory.loc[inventory["class_index"].isna(), "class_name"].unique())
        raise ValueError(f"Unexpected class folders: {unknown}. Expected {CLASS_NAMES}")
    inventory["class_index"] = inventory["class_index"].astype(int)
    return inventory.sort_values(["raw_split", "class_name", "file_name"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Split assignment
# ---------------------------------------------------------------------------
def assign_splits(
    inventory: pd.DataFrame,
    val_fraction: float = VAL_FRACTION,
    seed: int = SEED,
) -> pd.DataFrame:
    """Add a ``split`` column: train/val (from Training folder) + test (untouched).

    Stratified: the validation set is drawn per class, so every class keeps the
    same train/val ratio. Deterministic for a given seed.
    """
    df = inventory.copy()
    df["split"] = "test"  # every row from the original Testing folder
    rng = np.random.default_rng(seed)

    for class_name in CLASS_NAMES:
        mask = (df["original_split"] == "train") & (df["class_name"] == class_name)
        positions = df.index[mask].to_numpy()
        if len(positions) == 0:
            continue
        positions = np.sort(positions)          # stable, independent of row order
        order = rng.permutation(len(positions))
        n_val = int(round(len(positions) * val_fraction))
        val_positions = positions[order[:n_val]]
        train_positions = positions[order[n_val:]]
        df.loc[train_positions, "split"] = "train"
        df.loc[val_positions, "split"] = "val"

    return df


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Counts of images per (split, class) as a small table."""
    summary = (
        df.groupby(["split", "class_name"], observed=True)
        .size()
        .unstack("class_name")
        .reindex(["train", "val", "test"])
    )
    summary["total"] = summary.sum(axis=1)
    return summary
