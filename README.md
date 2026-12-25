# Brain Tumor MRI Classification — Data Pipeline

Dataset preparation and preprocessing for the Brain Tumor Classification project
(CNN from scratch **vs** MobileNetV2 transfer learning).

| Member | Responsibility |
|---|---|
| **Takrony** | Dataset preparation & preprocessing (this repository's data pipeline) |
| Barawy | Custom CNN from scratch |
| Ashraf | MobileNetV2 transfer learning + comparison/evaluation |

The goal of this part is simple: **give both models exactly the same clean data**, so the final
comparison is about the models and not about differences in preprocessing.

---

## 1. Quick start

```powershell
# once
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# rebuild everything from the raw archive/ folder (inspection -> cleaning -> dataset -> checks)
powershell -ExecutionPolicy Bypass -File run_pipeline.ps1
```

Already prepared? Just verify the data:

```powershell
.\.venv\Scripts\python.exe -m src.brain_tumor.verify_dataset
```

Expected: `19/19 checks passed` and `Dataset is ready for training.`

---

## 2. What you get

```
data/
├── processed/
│   ├── train/<class>/*.jpg        4,078 images, 224x224 RGB
│   ├── val/<class>/*.jpg            446 images
│   └── test/<class>/*.jpg         1,497 images
├── manifest.csv                   every image + split + hashes (the frozen split)
├── class_indices.json             label order
├── quarantine.csv                 every excluded image + the reason
├── duplicate_groups.csv           which images are copies of each other
└── fingerprints.csv               MD5 + 256-bit dHash of every raw image

reports/
├── dataset_report.csv             raw / removed / final counts per class and split
├── cleaning_report.csv            summary of the cleaning findings
├── duplicates.csv                 every duplicate pair (distance + pixel difference)
├── label_conflicts.csv            8 pairs where one image has two different labels
├── image_inventory.csv            dimensions/mode of all 7,200 raw images
└── class_prefix_check.csv         filename prefix vs folder label (0 mismatches)

results/figures/
├── dataset_visualization.png      the one figure to put on the slide
├── class_distribution.png
├── image_sizes.png
├── sample_grid.png
├── processed_samples.png
└── duplicate_examples.png

notebooks/01_data_preprocessing.ipynb   the documented, executed walkthrough
```

---

## 3. Dataset contract (do not change per member)

| Parameter | Value |
|---|---|
| Image size | 224 × 224 |
| Channels | 3 (RGB) |
| Classes | `glioma`, `meningioma`, `notumor`, `pituitary` |
| Label order | `glioma=0, meningioma=1, notumor=2, pituitary=3` |
| Labels | one-hot (`loss="categorical_crossentropy"`) |
| Batch size | 32 |
| Seed | 42 |
| Custom CNN input | 0 – 1 |
| MobileNetV2 input | −1 – 1 |
| Train / val / test | 4,078 / 446 / 1,497 |

---

## 4. How to load the data (Barawy & Ashraf)

```python
from dataset_loader import make_datasets

# custom CNN
train_ds, val_ds, test_ds, class_names = make_datasets(normalize="zero_one")

# MobileNetV2 (do NOT rescale again afterwards)
train_ds, val_ds, test_ds, class_names = make_datasets(normalize="mobilenet")
```

Useful options:

```python
make_datasets(normalize="zero_one", batch_size=32, augment=True)   # augmentation, train only
make_path_dataset("test", normalize="mobilenet")                   # also yields file paths
make_path_dataset("test", unique_only=True)                        # one image per duplicate group
dataset_sizes()                                                    # {'train': 4078, ...}
```

Per-class counts after cleaning are imbalanced (*notumor* has fewer unique scans). Both models
should handle it the same way:

```python
from pathlib import Path
from dataset_loader import make_datasets

train_ds, val_ds, test_ds, class_names = make_datasets(normalize="zero_one")

counts = [len(list((Path("data/processed/train") / c).glob("*.jpg"))) for c in class_names]
total = sum(counts)
class_weight = {i: total / (len(counts) * n) for i, n in enumerate(counts)}
model.fit(train_ds, validation_data=val_ds, class_weight=class_weight, ...)
```

---

## 5. What was done to the data, and why

### 5.1 Inspection

7,200 JPGs, 4 classes, **447 different image sizes** (only ~70% are 512×512) and mixed color
modes: RGB 4,129 · grayscale 3,067 · RGBA 3 · palette 1.
→ Resizing and RGB conversion are mandatory, not cosmetic.

### 5.2 Cleaning

| Finding | Count |
|---|---|
| Corrupted images | **0** |
| Exact duplicates (MD5) | 227 pairs |
| Duplicate groups (incl. near-duplicates) | **599** groups / 1,725 images |
| Synthetic augmented copies (`*-aug-*.jpg`) | 203 |
| Groups crossing train/test (leakage) | 372 |
| Images with two different labels | 8 pairs |

A pair is a duplicate when `dHash-256 distance ≤ 12` **and** `pixel MAE ≤ 0.02` (96×96 gray).
The pixel check is what makes this reliable: a 64-bit perceptual hash alone matched 68% of the
dataset because every MRI has a black border and a similar silhouette.

Rules applied (original files are never modified):

* duplicate group touching `Testing/` → test copy kept, **train/val copies removed** (no leakage);
* duplicate group only inside training → one copy kept, the rest removed;
* `*-aug-*` files → removed (generated variants whose source image cannot be identified).

Every exclusion is in `data/quarantine.csv` with a reason; every pair is in `reports/duplicates.csv`.

### 5.3 Splitting

* **train/val** = stratified 90/10 of the original `Training/` folder, seed 42;
* **test** = the original `Testing/` folder (hold-out, never used for training or tuning);
* the exact file list is frozen in `data/manifest.csv`.

### 5.4 Preprocessing

1. convert to **RGB** (grayscale / RGBA / palette → 3 channels);
2. resize to **224×224** (bilinear);
3. save as JPEG q95, **pixels stay 0–255** — normalization happens in the loader:
   `zero_one` → 0–1 for the custom CNN, `mobilenet` → −1…1 for MobileNetV2.

Normalization is model-specific on purpose. Applying it twice (or applying the wrong one) is a
classic silent bug: the network still trains, but worse.

---

## 6. Honest limitations (say these in the discussion)

* **8 image pairs have conflicting labels** (glioma vs meningioma). They are in the test folder
  and kept as known label noise → `reports/label_conflicts.csv`.
* **272 test images duplicate another test image.** The official test set was kept intact for
  comparability, but `make_path_dataset("test", unique_only=True)` gives the
  "each scan counted once" metric. Report both if possible.
* **Class imbalance after deduplication**: train has glioma 1,256 · meningioma 1,072 ·
  notumor 530 · pituitary 1,220. Use class weights + macro-F1, not accuracy alone.
* Duplicate detection is automated (hash + pixel check). Very large crops or strong contrast
  changes could still hide a copy; 2,342 pairs were verified visually at the threshold boundary.

---

## 7. Rebuild commands

```powershell
.\.venv\Scripts\python.exe -m src.brain_tumor.inspect_data     # counts, sizes, sample figures
.\.venv\Scripts\python.exe -m src.brain_tumor.clean_data       # corruption + duplicates -> quarantine
.\.venv\Scripts\python.exe -m src.brain_tumor.build_dataset    # 224x224 RGB copies + manifest
.\.venv\Scripts\python.exe -m src.brain_tumor.verify_dataset   # 19 checks, exit code 0 = ready
```

Approximate runtime on a laptop: inspection 1 min · cleaning 4 min · build 20 s · verification 1 min.

Repository layout: `src/brain_tumor/` is the implementation, `dataset_loader.py` is the import
shim used by the model notebooks, `notebooks/` holds the documented walkthrough.

---

## 8. Discussion cheat-sheet (Takrony)

| Question | Short answer |
|---|---|
| What is preprocessing? | Turning raw files into a fixed-format numeric input the network can consume: decode, color conversion, resize, scaling. |
| Why 224×224? | CNNs need a fixed input shape; 224² is MobileNetV2's native size, so pretrained filters see the scale they were trained on. |
| Why normalize? | Pixel values 0–255 produce large, badly conditioned gradients; scaling to 0–1 or −1…1 makes training stable and faster. |
| Train vs val vs test? | Train learns weights, validation detects overfitting/tunes hyperparameters, test is touched once for the final unbiased number. |
| What is overfitting? | The model memorises training images and loses accuracy on unseen data; visible as rising validation loss while training loss falls. |
| What is class imbalance? | Unequal images per class; accuracy hides poor minority-class performance, so we report recall/F1 and use class weights. |
| Why RGB? | One consistent 3-channel tensor for the whole dataset; grayscale scans are replicated into 3 channels. |
| What is data leakage? | Information from test appearing in training (e.g. the same scan in both). It inflates test accuracy — here it was measured and removed. |
| Why not feed the original files? | 447 sizes, 4 color modes, corrupted/duplicate files → non-reproducible input and unfair comparisons. |

---

## 9. Team notes

* **Getting the data:** see `TEAM_SETUP.md`. Either install `share/brain_tumor_prepared_data.zip`
  (recommended, 86 MB, shared via Drive) or rebuild from the Kaggle zip with `run_pipeline.ps1`.
* Do **not** re-split the data or reorder classes. `manifest.csv` is the contract.
* Do not commit `archive/`, `data/processed/`, or model weights — they are in `.gitignore`.
* Share this repo, the Kaggle dataset link, and `run_pipeline.ps1`; each member rebuilds the
  prepared data locally in a few minutes.
* Both models must be evaluated with `make_datasets(..., normalize=...)` on the same `test`
  split and the same `class_indices.json` order.
* GPU note: native Windows TensorFlow is CPU-only; the GTX 1650 (4 GB) needs WSL2 or Colab for
  GPU training. The data pipeline itself runs fine on CPU.

---

## Models and evaluation (Ashraf)

| File | What it does |
|---|---|
| `src/brain_tumor/transfer_learning.py` | MobileNetV2 (ImageNet) → GAP → Dropout(0.3) → Dense(4). Phase 1 trains the head with the backbone frozen (Adam 1e-3); phase 2 fine-tunes layers 100+ (Adam 1e-4, BatchNorm kept frozen). Best `val_loss` over both phases is saved to `models/mobilenetv2.keras` + `models/mobilenetv2.json`. |
| `src/brain_tumor/evaluate.py` | One evaluation for **every** model on the same 1,497 test images: accuracy, per-class and macro precision/recall/F1, bootstrap 95% CIs, confusion matrices, misclassified images, a "unique scans" variant (duplicates counted once), and a McNemar test between models. |
| `notebooks/03_transfer_learning.ipynb` | Colab-ready training notebook (downloads the prepared data from Drive). |
| `notebooks/04_model_comparison.ipynb` | Colab-ready comparison of the custom CNN and MobileNetV2. |

```bash
python -m src.brain_tumor.transfer_learning                     # train (use a GPU / Colab)
python -m src.brain_tumor.evaluate \
    --model models/cnn_baseline_100ep.keras=zero_one \
    --model models/mobilenetv2.keras=mobilenet                    # compare
```

Each model must be evaluated with the normalization it was trained with (`=zero_one` / `=mobilenet`),
or with a `<model>.json` next to it that has a `"normalize"` key. Results go to `results/evaluation/`.

### Results

Both models on the same 1,497 test images (`results/evaluation/`):

| Model | Accuracy (95% CI) | Macro-F1 (95% CI) | Accuracy, unique scans |
|---|---|---|---|
| Custom CNN (`cnn_baseline_100ep`) | 81.2% (79.2–83.2) | 0.792 (0.770–0.814) | 81.3% |
| MobileNetV2 | **91.4%** (89.9–92.8) | **0.909** (0.893–0.923) | 91.5% |

| Recall per class | glioma | meningioma | notumor | pituitary |
|---|---|---|---|---|
| Custom CNN | 69.8% | 52.9% | 97.0% | 97.8% |
| MobileNetV2 | 81.5% | 83.5% | 98.5% | 100.0% |

* The difference is significant: MobileNetV2 alone is right on 170 images, the CNN alone on 17
  (exact McNemar, p < 0.001).
* **Missed tumours** (tumour predicted as `notumor`): 56 of 1,097 for MobileNetV2, 158 for the CNN.
  This is the most important weakness of both models.
* **Validation is optimistic.** MobileNetV2 scores 97.8% on validation and 91.4% on test; the CNN
  92.6% and 81.2%. Validation was split at random from the `Training/` folder, so it resembles the
  training images more than the test folder does. Quote the test numbers.
* The fine-tuning learning rate was picked on validation (1e-4 vs 1e-5). The test set was
  evaluated only once, after that choice.
* One training run per model (seed 42), so run-to-run variation is not measured.
