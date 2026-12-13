"""Step 2 - clean the dataset: corruption, duplicates, label conflicts.

Nothing in ``archive/`` is ever modified. Each finding becomes a row in
``data/quarantine.csv`` with an explicit reason, so every exclusion can be
justified in the report.

How duplicates are detected
---------------------------
1. **Exact duplicates** - MD5 of the file bytes. Zero false positives.
2. **Near-duplicates** - 256-bit dHash (difference hash) proposes candidates,
   then a pixel check confirms them. The pixel check is what makes this
   trustworthy on MRI scans: a 64-bit hash alone produces thousands of false
   matches because every brain MRI has black borders and a similar silhouette.
   A pair is a duplicate when
       dHash-256 distance <= 12  AND  mean absolute pixel difference <= 0.02
   (96x96 grayscale, 0-1 range). This threshold was validated visually on
   pairs across the whole distance range.
3. **Synthetic augmented copies** - files named ``*-aug-*.jpg`` are generated
   variants of existing scans (flipped / rotated / brightened). Their source is
   unknown, so they cannot be safely assigned to one split and are excluded.

Leakage policy (agreed with the team)
-------------------------------------
* a duplicate group that touches ``Testing/``  -> the test copies are kept
  (official hold-out set stays comparable), the train/val copies are removed;
* a group only inside training -> one copy is kept, the rest are removed.

Run with:  python -m src.brain_tumor.clean_data
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .common import assign_splits, build_inventory
from .config import (
    DATA_DIR,
    FIGURES_DIR,
    QUARANTINE_PATH,
    REPORTS_DIR,
    ROOT_DIR,
    SEED,
)

# --- duplicate detection settings (validated visually) ---------------------
DHASH_SIZE = 16                 # 16x16 -> 256-bit dHash
DHASH_MAX_DISTANCE = 12
PIXEL_MAX_MAE = 0.02            # on 0-1 grayscale thumbnails
THUMB_SIZE = (96, 96)
CANDIDATE_MAX_DISTANCE = 24     # pre-filter before the pixel check
BLOCK_BITS = 16                 # 16 blocks x 16 bits -> finds every pair <= 15
REPORT_MAE_LEVELS = (0.01, 0.02, 0.05)
AUG_MARKER = "-aug-"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def cpu_count() -> int:
    import os

    return os.cpu_count() or 4


def file_md5(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def difference_hash(path: Path) -> int:
    """256-bit dHash: compares neighbouring pixels on a 17x16 grayscale image."""
    with Image.open(path) as img:
        small = img.convert("L").resize((DHASH_SIZE + 1, DHASH_SIZE), Image.Resampling.LANCZOS)
        pixels = np.asarray(small, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def thumbnail(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(
            img.convert("L").resize(THUMB_SIZE, Image.Resampling.BILINEAR), dtype=np.uint8
        )


def inspect_one(row: dict) -> dict:
    """Fully decode the file, then compute its hashes and thumbnail."""
    path = ROOT_DIR / row["source_path"]
    result = {"md5": None, "dhash": None, "thumb": None, "decoded": False, "decode_error": ""}
    try:
        with Image.open(path) as img:
            img.load()                                   # real decode, not just the header
            if img.size != (row["width"], row["height"]) or min(img.size) <= 0:
                raise ValueError("inconsistent dimensions")
        result["md5"] = file_md5(path)
        result["dhash"] = difference_hash(path)
        result["thumb"] = thumbnail(path)
        result["decoded"] = True
    except Exception as exc:
        result["decode_error"] = f"{type(exc).__name__}: {exc}"
    return result


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: int, b: int) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self.parent[max(root_a, root_b)] = min(root_a, root_b)


def candidate_pairs(hashes: list[int]) -> set[tuple[int, int]]:
    """Pairs that share at least one 16-bit block of their 256-bit hash.

    With 16 blocks, any pair within Hamming distance 15 must share a block, so
    no true duplicate is missed. This replaces an O(n^2) scan (26M pairs).
    """
    mask = (1 << BLOCK_BITS) - 1
    n_blocks = 256 // BLOCK_BITS
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, value in enumerate(hashes):
        for block in range(n_blocks):
            buckets[(block, (value >> (block * BLOCK_BITS)) & mask)].append(index)

    pairs: set[tuple[int, int]] = set()
    for indices in buckets.values():
        if len(indices) < 2:
            continue
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                pairs.add((indices[i], indices[j]))
    return pairs


# ---------------------------------------------------------------------------
# Main cleaning routine
# ---------------------------------------------------------------------------
def clean(inventory: pd.DataFrame):
    """Return (quarantine, duplicates_table, label_conflicts, groups, stats)."""
    df = inventory.copy()

    # ---- 1. decode + fingerprint every image -----------------------------
    with ThreadPoolExecutor(max_workers=cpu_count() * 2) as pool:
        results = list(
            pool.map(inspect_one, df.to_dict("records"))
        )
    df["md5"] = [item["md5"] for item in results]
    df["decoded"] = [item["decoded"] for item in results]
    df["decode_error"] = [item["decode_error"] for item in results]

    decoded_mask = df["decoded"].to_numpy()
    corrupted = df.loc[~df["decoded"]]
    valid = df.loc[decoded_mask].copy().reset_index(drop=True)
    thumbs = [thumb for thumb, keep in zip([item["thumb"] for item in results], decoded_mask) if keep]
    hashes = [item["dhash"] for item, keep in zip(results, decoded_mask) if keep]
    valid["md5"] = [item["md5"] for item, keep in zip(results, decoded_mask) if keep]
    valid["dhash_hex"] = [f"{value:064x}" for value in hashes]

    # ---- 2. duplicate groups ---------------------------------------------
    union = UnionFind(len(valid))
    pair_details: dict[tuple[int, int], dict] = {}

    first_seen: dict[str, int] = {}
    for index, value in enumerate(valid["md5"]):
        if value in first_seen:
            union.union(first_seen[value], index)
            pair_details[(first_seen[value], index)] = {"kind": "exact", "distance": 0, "mae": 0.0}
        else:
            first_seen[value] = index

    candidates = candidate_pairs(hashes)
    for a, b in candidates:
        distance = (hashes[a] ^ hashes[b]).bit_count()
        if distance > CANDIDATE_MAX_DISTANCE:
            continue
        first, second = thumbs[a].astype(np.float32), thumbs[b].astype(np.float32)
        mae = float(np.abs(first - second).mean() / 255.0)
        if distance <= DHASH_MAX_DISTANCE and mae <= PIXEL_MAX_MAE:
            union.union(a, b)
            pair_details[(a, b)] = {"kind": "near", "distance": distance, "mae": mae}

    valid["group"] = [union.find(i) for i in range(len(valid))]

    # ---- 3. pair audit table ---------------------------------------------
    pair_rows = []
    for (a, b), detail in sorted(pair_details.items(), key=lambda item: item[1]["mae"]):
        row_a, row_b = valid.loc[a], valid.loc[b]
        is_exact = row_a["md5"] == row_b["md5"]
        pair_rows.append(
            {
                "group_id": f"G{row_a['group']:05d}",
                "kind": "exact" if is_exact else detail["kind"],
                "dhash_distance": 0 if is_exact else detail["distance"],
                "pixel_mae": round(detail["mae"], 5),
                "path_a": row_a["source_path"],
                "class_a": row_a["class_name"],
                "split_a": row_a["split"],
                "path_b": row_b["source_path"],
                "class_b": row_b["class_name"],
                "split_b": row_b["split"],
                "cross_split": row_a["split"] != row_b["split"],
                "cross_class": row_a["class_name"] != row_b["class_name"],
            }
        )
    duplicates_table = pd.DataFrame(pair_rows)

    # ---- 4. quarantine decisions -----------------------------------------
    quarantine_rows: list[dict] = []

    for _, row in corrupted.iterrows():
        quarantine_rows.append(
            {
                "source_path": row["source_path"],
                "class_name": row["class_name"],
                "split": row["split"],
                "reason": "corrupted",
                "duplicate_of": "",
                "group_id": "",
                "dhash_distance": np.nan,
                "pixel_mae": np.nan,
                "note": row["decode_error"],
            }
        )

    # synthetic augmented copies (cannot be traced back to a source image)
    augmented = valid[valid["file_name"].str.contains(AUG_MARKER, regex=False)]
    for _, row in augmented.iterrows():
        quarantine_rows.append(
            {
                "source_path": row["source_path"],
                "class_name": row["class_name"],
                "split": row["split"],
                "reason": "synthetic_augmented_copy",
                "duplicate_of": "",
                "group_id": "",
                "dhash_distance": np.nan,
                "pixel_mae": np.nan,
                "note": "filename contains '-aug-' (generated variant, source unknown)",
            }
        )

    group_sizes = valid["group"].value_counts()
    duplicate_groups = group_sizes[group_sizes > 1].index
    within_test_groups = 0
    within_test_images = 0

    for group_id in duplicate_groups:
        members = valid[valid["group"] == group_id].sort_values("source_path")
        splits = set(members["split"])
        if "test" in splits:
            keep = members[members["split"] == "test"]
            drop = members[members["split"] != "test"]
            reason = "duplicate_in_test_set"
            if len(keep) > 1:
                within_test_groups += 1
                within_test_images += len(keep)
        else:
            keep = members.head(1)
            drop = members.iloc[1:]
            reason = "duplicate_within_train"
        keeper = keep.iloc[0]
        for _, row in drop.iterrows():
            distance = (hashes[row.name] ^ hashes[keeper.name]).bit_count()
            pair = pair_details.get((min(row.name, keeper.name), max(row.name, keeper.name)))
            quarantine_rows.append(
                {
                    "source_path": row["source_path"],
                    "class_name": row["class_name"],
                    "split": row["split"],
                    "reason": reason,
                    "duplicate_of": keeper["source_path"],
                    "group_id": f"G{group_id:05d}",
                    "dhash_distance": distance,
                    "pixel_mae": round(pair["mae"], 5) if pair else np.nan,
                    "note": "",
                }
            )

    quarantine = pd.DataFrame(
        quarantine_rows,
        columns=[
            "source_path",
            "class_name",
            "split",
            "reason",
            "duplicate_of",
            "group_id",
            "dhash_distance",
            "pixel_mae",
            "note",
        ],
    )
    if not quarantine.empty:
        quarantine = quarantine.drop_duplicates(subset=["source_path"]).reset_index(drop=True)

    # ---- 5. label conflicts (same image, different class) ------------------
    conflicts = (
        duplicates_table[duplicates_table["cross_class"]]
        .sort_values("pixel_mae")
        .reset_index(drop=True)
    )

    # ---- 6. group map for the manifest ------------------------------------
    groups = valid.loc[valid["group"].isin(duplicate_groups), ["source_path", "group"]].copy()
    group_size_map = group_sizes.to_dict()
    groups["group_id"] = groups["group"].map(lambda value: f"G{value:05d}")
    groups["group_size"] = groups["group"].map(group_size_map).astype(int)
    groups = groups.drop(columns=["group"])

    # ---- 7. statistics -----------------------------------------------------
    stats = {
        "total_images": int(len(df)),
        "corrupted": int(len(corrupted)),
        "synthetic_augmented_copies": int(len(augmented)),
        "duplicate_groups": int(len(duplicate_groups)),
        "images_in_duplicate_groups": int(group_sizes[duplicate_groups].sum()),
        "duplicate_pairs": int(len(duplicates_table)),
        "exact_duplicate_pairs": int((duplicates_table["kind"] == "exact").sum())
        if len(duplicates_table)
        else 0,
        "cross_split_pairs": int(duplicates_table["cross_split"].sum())
        if len(duplicates_table)
        else 0,
        "cross_class_pairs": int(len(conflicts)),
        "groups_spanning_train_test": int(
            duplicates_table[duplicates_table["cross_split"]]["group_id"].nunique()
        )
        if len(duplicates_table)
        else 0,
        "duplicates_inside_test": int(within_test_images),
        "removed_from_train_val": int(
            quarantine["reason"].isin(["duplicate_in_test_set"]).sum()
        )
        if not quarantine.empty
        else 0,
        "removed_within_train": int((quarantine["reason"] == "duplicate_within_train").sum())
        if not quarantine.empty
        else 0,
    }
    for level in REPORT_MAE_LEVELS:
        stats[f"pairs_mae_below_{level}"] = (
            int((duplicates_table["pixel_mae"] <= level).sum()) if len(duplicates_table) else 0
        )

    fingerprints = valid[["source_path", "md5", "dhash_hex"]].copy()
    return quarantine, duplicates_table, conflicts, groups, fingerprints, stats


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def plot_duplicate_examples(duplicates_table: pd.DataFrame, path) -> None:
    if duplicates_table.empty:
        return
    cross = duplicates_table[duplicates_table["cross_split"]]
    if cross.empty:
        cross = duplicates_table
    cross = cross.sort_values("pixel_mae").head(6)

    fig, axes = plt.subplots(len(cross), 2, figsize=(7, 3.2 * len(cross)), squeeze=False)
    for row_index, (_, row) in enumerate(cross.iterrows()):
        for col_index, side in enumerate(("a", "b")):
            ax = axes[row_index, col_index]
            with Image.open(ROOT_DIR / row[f"path_{side}"]) as img:
                ax.imshow(np.asarray(img.convert("L")), cmap="gray")
            ax.set_axis_off()
            ax.set_title(
                f"{row[f'split_{side}']} | {row[f'class_{side}']} | "
                f"d={row['dhash_distance']} | mae={row['pixel_mae']:.3f}",
                fontsize=9,
            )
    fig.suptitle("Duplicate pairs across train/test (left vs right)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    for directory in (REPORTS_DIR, FIGURES_DIR, DATA_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    inventory = build_inventory()
    inventory = assign_splits(inventory, seed=SEED)

    quarantine, duplicates, conflicts, groups, fingerprints, stats = clean(inventory)

    quarantine.to_csv(QUARANTINE_PATH, index=False)
    duplicates.to_csv(REPORTS_DIR / "duplicates.csv", index=False)
    conflicts.to_csv(REPORTS_DIR / "label_conflicts.csv", index=False)
    groups.to_csv(DATA_DIR / "duplicate_groups.csv", index=False)
    fingerprints.to_csv(DATA_DIR / "fingerprints.csv", index=False)
    plot_duplicate_examples(duplicates, FIGURES_DIR / "duplicate_examples.png")

    pd.DataFrame([{"metric": key, "value": value} for key, value in stats.items()]).to_csv(
        REPORTS_DIR / "cleaning_report.csv", index=False
    )

    print("\n=== Cleaning summary ===")
    for key, value in stats.items():
        print(f"{key:>30}: {value}")
    print(f"\nQuarantined images: {len(quarantine)} -> {QUARANTINE_PATH}")
    if not quarantine.empty:
        print(quarantine.groupby(["reason", "split"]).size().to_string())
    if len(conflicts):
        print(f"\nLabel conflicts to review: {len(conflicts)} -> reports/label_conflicts.csv")


if __name__ == "__main__":
    main()
