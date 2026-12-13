"""Central configuration for the Brain Tumor MRI data pipeline.

Every setting that Barawy (custom CNN) and Ashraf (MobileNetV2) must share
lives here, so there is exactly one source of truth.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT_DIR / "archive"
RAW_TRAINING_DIR = RAW_DIR / "Training"
RAW_TESTING_DIR = RAW_DIR / "Testing"

DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFEST_PATH = DATA_DIR / "manifest.csv"
QUARANTINE_PATH = DATA_DIR / "quarantine.csv"
CLASS_INDICES_PATH = DATA_DIR / "class_indices.json"

REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = ROOT_DIR / "results" / "figures"

# ---------------------------------------------------------------------------
# Dataset contract (agreed with Barawy and Ashraf)
# ---------------------------------------------------------------------------
# Alphabetical order -> exactly the order TensorFlow/Keras uses by default.
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_INDICES = {name: index for index, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

IMG_SIZE = (224, 224)          # (height, width) - MobileNetV2 native size
IMG_CHANNELS = 3               # everything is converted to RGB
BATCH_SIZE = 32
SEED = 42

VAL_FRACTION = 0.10            # 10% of the original Training folder -> validation
TEST_FRACTION_NOTE = "original Testing folder is kept untouched as hold-out set"

# Normalization modes handled by the shared loader.
NORMALIZE_ZERO_ONE = "zero_one"      # custom CNN: pixels in [0, 1]
NORMALIZE_MOBILENET = "mobilenet"    # MobileNetV2: pixels in [-1, 1]
NORMALIZE_NONE = "none"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Raw folder name -> logical split name used everywhere downstream.
RAW_SPLITS = {"Training": "train", "Testing": "test"}

JPEG_QUALITY = 95
