# Team setup — getting the prepared dataset

For **Barawy** and **Ashraf**. One of two ways. Nothing here changes the code.

---

## Way 1 (recommended) — receive the finished dataset

The prepared data is **one 86 MB zip** (`brain_tumor_prepared_data.zip`). Takrony uploads it to
Google Drive and posts the link; it contains `data/processed/` (6,021 images), `data/manifest.csv`,
`data/class_indices.json` and the `reports/` tables.

```powershell
git clone <repo-url> Brain-Tumor
cd Brain-Tumor

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# put brain_tumor_prepared_data.zip in the repo root, then:
.\.venv\Scripts\python.exe tools\install_shared_data.py brain_tumor_prepared_data.zip

# should print 19/19 checks passed
.\.venv\Scripts\python.exe -m src.brain_tumor.verify_dataset
```

macOS / Linux: replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

No Kaggle download, no cleaning run, no chance of a different split.

---

## Way 2 — rebuild it from the raw dataset

Only needed if you prefer to run the pipeline yourself.

```powershell
git clone <repo-url> Brain-Tumor
cd Brain-Tumor
# download https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
# and extract so that archive/Training/... and archive/Testing/... exist

powershell -ExecutionPolicy Bypass -File run_pipeline.ps1
```

Seeded with `42`, so the split is identical to the shared one. Takes about 6 minutes.

---

## Use the data

```python
from dataset_loader import make_datasets

# Barawy (custom CNN)
train_ds, val_ds, test_ds, class_names = make_datasets(normalize="zero_one")

# Ashraf (MobileNetV2) — do not rescale again inside the model
train_ds, val_ds, test_ds, class_names = make_datasets(normalize="mobilenet")
```

| Setting | Value |
|---|---|
| Input | 224 × 224 × 3 (RGB) |
| Labels | one-hot, 4 classes, order `glioma, meningioma, notumor, pituitary` |
| Loss | `categorical_crossentropy` |
| Batch size | 32 |
| Seed | 42 |
| Train / val / test | 4,078 / 446 / 1,497 |

Class counts are imbalanced after deduplication, so use class weights and report macro-F1:

```python
from pathlib import Path

counts = [len(list((Path("data/processed/train") / c).glob("*.jpg"))) for c in class_names]
total = sum(counts)
class_weight = {i: total / (len(counts) * n) for i, n in enumerate(counts)}

model.fit(train_ds, validation_data=val_ds, class_weight=class_weight, epochs=..., callbacks=[...])
```

For a confusion matrix with file names:

```python
from dataset_loader import make_path_dataset
for images, labels, paths in make_path_dataset("test", normalize="mobilenet"):
    predictions = model.predict(images)
```

---

## Rules

1. **Do not re-split, re-shuffle or re-label anything.** `data/manifest.csv` is the contract; both
   models must be evaluated on the same 1,497 test images.
2. **Do not commit** `archive/`, `data/processed/` or model weights — they are already in
   `.gitignore`.
3. **Do not add another normalization layer** after `make_datasets(...)`. The scaling is already
   correct for your model.
4. If `verify_dataset` fails, stop and tell Takrony instead of training — a wrong load silently
   ruins the comparison.

---

## No GPU? / Google Colab

The repo works in Colab: unzip the prepared data into the cloned repo and run from that folder.

```python
from google.colab import drive
drive.mount("/content/drive")

!git clone <repo-url> /content/Brain-Tumor
%cd /content/Brain-Tumor
!unzip -q "/content/drive/MyDrive/brain_tumor_prepared_data.zip"
!pip install -q -r requirements.txt
!python -m src.brain_tumor.verify_dataset
```

Then open your model notebook in `/content/Brain-Tumor/notebooks/`.
