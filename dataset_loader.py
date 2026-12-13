"""Convenience wrapper so teammates can simply do:

    from dataset_loader import make_datasets, make_path_dataset, class_names

The implementation lives in ``src/brain_tumor/data.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


from brain_tumor.config import (  # noqa: E402
    BATCH_SIZE,
    CLASS_INDICES,
    CLASS_NAMES,
    IMG_SIZE,
    SEED,
)
from brain_tumor.data import (  # noqa: E402
    class_names,
    dataset_sizes,
    make_datasets,
    make_path_dataset,
)

__all__ = [
    "make_datasets",
    "make_path_dataset",
    "class_names",
    "dataset_sizes",
    "CLASS_NAMES",
    "CLASS_INDICES",
    "IMG_SIZE",
    "BATCH_SIZE",
    "SEED",
]
