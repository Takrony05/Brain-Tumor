"""Step 3 - build the prepared dataset that Barawy and Ashraf train on.

Takes the raw images, drops everything listed in ``data/quarantine.csv``,
resizes to 224x224, converts to RGB and writes:

    data/processed/train/<class>/*.jpg
    data/processed/val/<class>/*.jpg
    data/processed/test/<class>/*.jpg
    data/manifest.csv            every image + its split + hashes (audit trail)
    data/class_indices.json      fixed label order
    reports/dataset_report.csv   per split/class counts and removals

Pixel values are kept at 0-255 (uint8). Each model applies its own scaling in
the loader, so MobileNetV2 preprocessing is never applied twice.

Run with:  python -m src.brain_tumor.build_dataset
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .common import assign_splits, build_inventory, split_summary
from .config import (
    CLASS_INDICES,
    CLASS_NAMES,
    DATA_DIR,
    FIGURES_DIR,
    IMG_SIZE,
    JPEG_QUALITY,
    PROCESSED_DIR,
    QUARANTINE_PATH,
    REPORTS_DIR,
    ROOT_DIR,
    SEED,
    MANIFEST_PATH,
    CLASS_INDICES_PATH,
)


def load_quarantine() -> pd.DataFrame:
    if not QUARANTINE_PATH.exists():
        raise FileNotFoundError(
            f"{QUARANTINE_PATH} not found - run 'python -m src.brain_tumor.clean_data' first."
        )
    return pd.read_csv(QUARANTINE_PATH)


def materialize(manifest: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    """Resize + convert to RGB + save JPEG. Returns (errors, manifest)."""
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)
    for split in manifest["split"].unique():
        for class_name in CLASS_NAMES:
            (PROCESSED_DIR / split / class_name).mkdir(parents=True, exist_ok=True)

    records = manifest.to_dict("records")

    def convert_one(record: dict) -> dict:
        source = ROOT_DIR / record["source_path"]
        target = PROCESSED_DIR / record["split"] / record["class_name"] / record["file_name"]
        try:
            with Image.open(source) as img:
                img = img.convert("RGB")                       # L / RGBA / P -> RGB
                img = img.resize(IMG_SIZE[::-1], Image.Resampling.BILINEAR)
                img.save(target, format="JPEG", quality=JPEG_QUALITY)
        except Exception as exc:
            return {**record, "error": f"{type(exc).__name__}: {exc}"}
        return {
            **record,
            "error": "",
            "output_path": target.relative_to(ROOT_DIR).as_posix(),
            "output_size": target.stat().st_size,
            "output_width": IMG_SIZE[1],
            "output_height": IMG_SIZE[0],
        }

    max_workers = min(32, (__import__("os").cpu_count() or 4) * 4)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(tqdm(pool.map(convert_one, records), total=len(records), desc="Converting"))

    errors = [item for item in results if item.get("error")]
    ok = [item for item in results if not item.get("error")]
    return errors, pd.DataFrame(ok)


def plot_processed_samples(dataset: pd.DataFrame, path, samples_per_class: int = 4) -> None:
    fig, axes = plt.subplots(
        len(CLASS_NAMES), samples_per_class, figsize=(3 * samples_per_class, 9.6)
    )
    for row_index, class_name in enumerate(CLASS_NAMES):
        subset = dataset[(dataset["split"] == "train") & (dataset["class_name"] == class_name)]
        subset = subset.sample(n=min(samples_per_class, len(subset)), random_state=0)
        for col_index, (_, row) in enumerate(subset.iterrows()):
            ax = axes[row_index, col_index]
            with Image.open(ROOT_DIR / row["output_path"]) as img:
                ax.imshow(np.asarray(img))
            ax.set_axis_off()
            if col_index == 0:
                ax.set_title(class_name.capitalize(), loc="left", fontsize=12)
    fig.suptitle("Prepared training images: 224x224, RGB", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def compose_summary(figures: list[Path], path: Path, width: int = 1600) -> None:
    """Stack the individual figures into one summary PNG for the presentation."""
    existing = [figure for figure in figures if figure.exists()]
    if not existing:
        return
    panels = []
    for figure in existing:
        with Image.open(figure) as img:
            height = int(img.height * width / img.width)
            panels.append(img.resize((width, height), Image.Resampling.LANCZOS).convert("RGB"))
    gap = 24
    canvas = Image.new("RGB", (width, sum(panel.height for panel in panels) + gap * (len(panels) - 1)), "white")
    y = 0
    for panel in panels:
        canvas.paste(panel, (0, y))
        y += panel.height + gap
    canvas.save(path)


def write_reports(
    inventory: pd.DataFrame,
    quarantine: pd.DataFrame,
    final: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for split in ["train", "val", "test"]:
        for class_name in CLASS_NAMES:
            raw = int(
                ((inventory["split"] == split) & (inventory["class_name"] == class_name)).sum()
            )
            removed = int(
                ((quarantine["split"] == split) & (quarantine["class_name"] == class_name)).sum()
            ) if not quarantine.empty else 0
            kept = int(((final["split"] == split) & (final["class_name"] == class_name)).sum())
            rows.append(
                {
                    "split": split,
                    "class_name": class_name,
                    "class_index": CLASS_INDICES[class_name],
                    "raw_images": raw,
                    "removed_images": removed,
                    "final_images": kept,
                }
            )
    report = pd.DataFrame(rows)
    report.to_csv(REPORTS_DIR / "dataset_report.csv", index=False)
    return report


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.parent.mkdir(parents=True, exist_ok=True)

    inventory = build_inventory()
    inventory = assign_splits(inventory, seed=SEED)
    quarantine = load_quarantine()

    quarantined_paths = set(quarantine["source_path"]) if not quarantine.empty else set()
    eligible = inventory[~inventory["source_path"].isin(quarantined_paths)].reset_index(drop=True)

    # attach fingerprints and duplicate-group ids (audit trail in the manifest)
    fingerprints = pd.read_csv(DATA_DIR / "fingerprints.csv")
    groups = pd.read_csv(DATA_DIR / "duplicate_groups.csv")[["source_path", "group_id"]]
    eligible = (
        eligible.merge(fingerprints, on="source_path", how="left")
        .merge(groups, on="source_path", how="left")
        .rename(columns={"group_id": "duplicate_group"})
    )
    eligible["duplicate_group"] = eligible["duplicate_group"].fillna("")

    print(f"Raw images      : {len(inventory):,}")
    print(f"Quarantined     : {len(quarantined_paths):,}")
    print(f"Images to build : {len(eligible):,}")
    print("\nPlanned split:")
    print(split_summary(eligible).to_string())

    errors, final = materialize(eligible)
    if errors:
        pd.DataFrame(errors).to_csv(REPORTS_DIR / "build_errors.csv", index=False)
        print(f"\nWARNING: {len(errors)} image(s) failed during conversion (see reports/build_errors.csv)")

    # ---- audit checks ----
    duplicated_outputs = final["output_path"].duplicated().sum()
    overlap = final.groupby("source_path")["split"].nunique()
    if duplicated_outputs or (overlap > 1).any():
        raise RuntimeError("Split integrity check failed: an image appears twice.")

    # ---- manifest + label order ----
    manifest = final[
        [
            "split",
            "class_name",
            "class_index",
            "file_name",
            "output_path",
            "source_path",
            "width",
            "height",
            "mode",
            "md5",
            "dhash_hex",
            "duplicate_group",
            "output_width",
            "output_height",
            "output_size",
        ]
    ].sort_values(["split", "class_name", "file_name"]).reset_index(drop=True)
    manifest.to_csv(MANIFEST_PATH, index=False)
    CLASS_INDICES_PATH.write_text(json.dumps(CLASS_INDICES, indent=2), encoding="utf-8")

    # ---- reports + figure ----
    report = write_reports(inventory, quarantine, final)
    plot_processed_samples(final, FIGURES_DIR / "processed_samples.png")
    compose_summary(
        [
            FIGURES_DIR / "class_distribution.png",
            FIGURES_DIR / "image_sizes.png",
            FIGURES_DIR / "sample_grid.png",
            FIGURES_DIR / "processed_samples.png",
        ],
        FIGURES_DIR / "dataset_visualization.png",
    )

    print("\n=== Final dataset ===")
    print(report.pivot_table(index="split", columns="class_name", values="final_images").to_string())
    print("\nTotals:", report.groupby("split")["final_images"].sum().to_dict())
    print(f"\nManifest       : {MANIFEST_PATH}")
    print(f"Class indices  : {CLASS_INDICES_PATH} -> {CLASS_INDICES}")
    print(f"Processed data : {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
