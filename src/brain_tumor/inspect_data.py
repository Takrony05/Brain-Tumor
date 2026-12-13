"""Step 1 - inspect the raw dataset before touching it.

Produces:
    reports/image_inventory.csv   one row per raw image (size, mode, ...)
    reports/dataset_report.csv    per split/class counts + cleaning results
    reports/class_prefix_check.csv  sanity check of filenames vs folder labels
    results/figures/class_distribution.png
    results/figures/image_sizes.png
    results/figures/sample_grid.png

Run with:  python -m src.brain_tumor.inspect_data
"""

from __future__ import annotations

import re
from collections import Counter

import matplotlib

matplotlib.use("Agg")  # no GUI needed; write PNG files instead
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .common import build_inventory, split_summary
from .config import (
    CLASS_NAMES,
    FIGURES_DIR,
    RAW_DIR,
    REPORTS_DIR,
)

# Filename prefix -> class it should belong to.
# Kaggle naming: Tr-gl_12.jpg, Te-me_3.jpg and Tr-aug-me_5.jpg (augmented copies).
PREFIX_TO_CLASS = {"gl": "glioma", "me": "meningioma", "no": "notumor", "pi": "pituitary"}
NAME_PATTERN = re.compile(r"^(?:Tr|Te)-(?:aug-)?([a-z]{2})_")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def prefix_check(inventory: pd.DataFrame) -> pd.DataFrame:
    """Check that each filename prefix matches the folder it lives in."""
    rows = []
    for _, row in inventory.iterrows():
        match = NAME_PATTERN.match(row["file_name"])
        prefix = match.group(1) if match else None
        expected = PREFIX_TO_CLASS.get(prefix)
        rows.append(
            {
                "split": row["original_split"],
                "class_name": row["class_name"],
                "file_name": row["file_name"],
                "prefix": prefix,
                "matches_folder": expected == row["class_name"],
            }
        )
    return pd.DataFrame(rows)


def write_inventory(inventory: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(REPORTS_DIR / "image_inventory.csv", index=False)


def print_overview(inventory: pd.DataFrame) -> None:
    print("\n=== Raw dataset overview ===")
    print(f"Total images        : {len(inventory):,}")
    print(f"Distinct image sizes: {inventory[['width', 'height']].drop_duplicates().shape[0]}")
    print("\nImages per raw split:")
    print(inventory.groupby(["raw_split", "class_name"]).size().unstack().to_string())
    print("\nColor modes:")
    print(inventory["mode"].value_counts(dropna=False).to_string())
    print("\nMost common sizes:")
    sizes = Counter(zip(inventory["width"], inventory["height"]))
    for (width, height), count in sizes.most_common(5):
        print(f"  {int(width)}x{int(height)}: {count:,}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_class_distribution(inventory: pd.DataFrame, path) -> None:
    counts = (
        inventory.groupby(["class_name", "raw_split"])
        .size()
        .unstack("raw_split")
        .reindex(CLASS_NAMES)
        .fillna(0)
    )
    colors = {"Training": "#2f6db3", "Testing": "#e08a3c"}

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(counts))
    width = 0.38
    for offset, column in zip((-width / 2, width / 2), ["Training", "Testing"]):
        bars = ax.bar(x + offset, counts[column], width, label=f"{column}", color=colors[column])
        ax.bar_label(bars, fmt="%d", fontsize=8, padding=2)
    ax.set_xticks(x, [name.capitalize() for name in counts.index])
    ax.set_xlabel("Tumor class")
    ax.set_ylabel("Number of images")
    ax.set_title("Brain Tumor MRI - class distribution (raw dataset)")
    ax.legend(title="Original folder")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_image_sizes(inventory: pd.DataFrame, path) -> None:
    fig, (ax_scatter, ax_hist) = plt.subplots(1, 2, figsize=(13, 5))

    ax_scatter.scatter(
        inventory["width"], inventory["height"], s=6, alpha=0.25, c="#2f6db3", edgecolors="none"
    )
    ax_scatter.set_xlabel("Width (px)")
    ax_scatter.set_ylabel("Height (px)")
    ax_scatter.set_title("Original image dimensions")
    ax_scatter.grid(alpha=0.3)

    largest_side = inventory[["width", "height"]].max(axis=1)
    ax_hist.hist(largest_side.dropna(), bins=40, color="#2f6db3", edgecolor="white")
    ax_hist.set_xlabel("Longest side (px)")
    ax_hist.set_ylabel("Number of images")
    ax_hist.set_title("Distribution of longest side")
    ax_hist.grid(axis="y", alpha=0.3)

    fig.suptitle(
        f"{inventory[['width', 'height']].drop_duplicates().shape[0]} distinct sizes "
        f"-> all will be resized to 224x224",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sample_grid(inventory: pd.DataFrame, samples_per_class: int, path) -> None:
    fig, axes = plt.subplots(len(CLASS_NAMES), samples_per_class, figsize=(3 * samples_per_class, 9.6))
    for row_index, class_name in enumerate(CLASS_NAMES):
        candidates = inventory[inventory["class_name"] == class_name].sample(
            n=samples_per_class, random_state=0
        )
        for col_index, (_, row) in enumerate(candidates.iterrows()):
            ax = axes[row_index, col_index]
            with Image.open(RAW_DIR.parent / row["source_path"]) as img:
                ax.imshow(np.asarray(img.convert("RGB")))
            ax.set_axis_off()
            if col_index == 0:
                ax.set_title(class_name.capitalize(), loc="left", fontsize=12)
    fig.suptitle("Random raw MRI samples per class", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    inventory = build_inventory()
    write_inventory(inventory)
    print_overview(inventory)

    # Sanity check: does the filename prefix agree with the folder name?
    checks = prefix_check(inventory)
    checks.to_csv(REPORTS_DIR / "class_prefix_check.csv", index=False)
    mismatches = checks[~checks["matches_folder"]]
    print(f"\nFilename prefix vs folder label: {len(mismatches)} mismatch(es)")
    if len(mismatches):
        print(mismatches.head(10).to_string(index=False))

    plot_class_distribution(inventory, FIGURES_DIR / "class_distribution.png")
    plot_image_sizes(inventory, FIGURES_DIR / "image_sizes.png")
    plot_sample_grid(inventory, samples_per_class=4, path=FIGURES_DIR / "sample_grid.png")

    # Split preview (the real split is recomputed identically in build_dataset).
    from .common import assign_splits

    planned = assign_splits(inventory)
    print("\nPlanned split (before cleaning):")
    print(split_summary(planned).to_string())

    print(f"\nSaved figures to {FIGURES_DIR}")
    print(f"Saved tables  to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
