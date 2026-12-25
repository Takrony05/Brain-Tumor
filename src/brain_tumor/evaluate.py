"""Shared evaluation for every saved model (custom CNN and MobileNetV2).

Both models go through exactly this code, on exactly the same 1,497 test
images, so the numbers in the comparison are directly comparable.

Run (from the repo root)::

    # each model with the normalization it was trained with
    python -m src.brain_tumor.evaluate \
        --model models/cnn_baseline_100ep.keras=zero_one \
        --model models/mobilenetv2.keras=mobilenet

``=normalize`` can be omitted when ``<model>.json`` next to the model file has
a ``"normalize"`` key (``transfer_learning.py`` writes one). Getting this wrong
silently ruins a model's score, so the script refuses to guess.

Outputs (``results/evaluation/``):

    <name>/metrics.json                  accuracy, macro/weighted P/R/F1, 95% CIs
    <name>/classification_report.csv     per-class precision / recall / F1 / support
    <name>/predictions.csv               every test image: true, predicted, probabilities
    <name>/misclassified.csv             only the errors (for error analysis)
    <name>/confusion_matrix.png          counts + row-normalized (recall per class)
    comparison.csv                       one row per model (full test + unique-scan test)
    mcnemar.csv                          paired significance test between models
    ../accuracy_comparison.png           bar chart for the slides
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    CLASS_NAMES,
    MANIFEST_PATH,
    NORMALIZE_MOBILENET,
    NORMALIZE_NONE,
    NORMALIZE_ZERO_ONE,
    REPORTS_DIR,
    ROOT_DIR,
    SEED,
)

EVAL_DIR = ROOT_DIR / "results" / "evaluation"
VALID_NORMALIZE = {NORMALIZE_ZERO_ONE, NORMALIZE_MOBILENET, NORMALIZE_NONE}
N_BOOTSTRAP = 1000


# ---------------------------------------------------------------------------
# Model spec parsing
# ---------------------------------------------------------------------------
def parse_model_spec(spec: str) -> tuple[str, Path, str]:
    """``path[=normalize]`` -> ``(name, path, normalize)``."""
    path_text, _, normalize = spec.partition("=")
    path = Path(path_text)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    if not normalize:
        meta_path = path.with_suffix(".json")
        if meta_path.exists():
            normalize = json.loads(meta_path.read_text(encoding="utf-8")).get("normalize", "")
    if normalize not in VALID_NORMALIZE:
        raise ValueError(
            f"{path.name}: unknown normalization {normalize!r}. Pass it explicitly, e.g. "
            f"--model {path_text}=zero_one  (custom CNN) or =mobilenet (MobileNetV2)."
        )
    return path.stem, path, normalize


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict_test_set(model_path: Path, normalize: str) -> pd.DataFrame:
    """Run the model over the frozen test split. One row per image."""
    import tensorflow as tf

    from .data import make_path_dataset

    model = tf.keras.models.load_model(model_path, compile=False)
    expected = tuple(model.input_shape[1:3])
    probs, labels, paths = [], [], []
    for images, y, p in make_path_dataset("test", normalize=normalize, image_size=expected):
        probs.append(model.predict_on_batch(images))
        labels.append(y.numpy())
        paths.extend(x.decode("utf-8") for x in p.numpy())
    probs = np.concatenate(probs)
    labels = np.concatenate(labels)
    if probs.shape[1] != len(CLASS_NAMES):
        raise ValueError(f"{model_path.name} outputs {probs.shape[1]} classes, expected {len(CLASS_NAMES)}")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3):
        # model ends in logits instead of softmax - convert so probabilities are meaningful
        probs = tf.nn.softmax(probs).numpy()

    frame = pd.DataFrame(
        {
            "output_path": [Path(p).resolve().relative_to(ROOT_DIR).as_posix() for p in paths],
            "true_index": labels.argmax(axis=1),
            "pred_index": probs.argmax(axis=1),
        }
    )
    frame["true"] = [CLASS_NAMES[i] for i in frame["true_index"]]
    frame["pred"] = [CLASS_NAMES[i] for i in frame["pred_index"]]
    frame["correct"] = frame["true_index"] == frame["pred_index"]
    frame["confidence"] = probs.max(axis=1)
    for i, name in enumerate(CLASS_NAMES):
        frame[f"p_{name}"] = probs[:, i]
    return attach_test_annotations(frame)


def attach_test_annotations(frame: pd.DataFrame) -> pd.DataFrame:
    """Add duplicate-group and label-conflict flags from the data pipeline."""
    manifest = pd.read_csv(MANIFEST_PATH)
    test = manifest[manifest["split"] == "test"][["output_path", "source_path", "file_name", "duplicate_group"]]
    frame = frame.merge(test, on="output_path", how="left")
    frame["duplicate_group"] = frame["duplicate_group"].fillna("")

    conflicts_path = REPORTS_DIR / "label_conflicts.csv"
    conflict_sources: set[str] = set()
    if conflicts_path.exists():
        conflicts = pd.read_csv(conflicts_path)
        conflict_sources = set(conflicts["path_a"]) | set(conflicts["path_b"])
    frame["label_conflict"] = frame["source_path"].isin(conflict_sources)
    frame["unique_scan"] = unique_scan_mask(frame)
    return frame


def unique_scan_mask(frame: pd.DataFrame) -> pd.Series:
    """True for one image per duplicate group (same rule as make_path_dataset(unique_only=True))."""
    keep = frame["duplicate_group"] == ""
    grouped = frame[~keep].sort_values(["duplicate_group", "file_name"])
    keep.loc[grouped.drop_duplicates("duplicate_group", keep="first").index] = True
    return keep


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def summary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    out = {"n": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred))}
    labels = list(range(len(CLASS_NAMES)))
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=avg, zero_division=0
        )
        out.update({f"{avg}_precision": float(p), f"{avg}_recall": float(r), f"{avg}_f1": float(f)})
    return out


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n: int = N_BOOTSTRAP, seed: int = SEED):
    """95% percentile bootstrap CI for accuracy and macro-F1 (resampling test images)."""
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(seed)
    labels = list(range(len(CLASS_NAMES)))
    acc, f1 = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        acc.append(np.mean(y_true[idx] == y_pred[idx]))
        f1.append(f1_score(y_true[idx], y_pred[idx], labels=labels, average="macro", zero_division=0))
    return {
        "accuracy_ci95": [float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))],
        "macro_f1_ci95": [float(np.percentile(f1, 2.5)), float(np.percentile(f1, 97.5))],
    }


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    """Exact (binomial) McNemar test on paired predictions over the same images.

    b = A right & B wrong, c = A wrong & B right. Under H0 (equal error rate)
    b ~ Binomial(b + c, 0.5). Two-sided p-value.
    """
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    if n == 0:
        p = 1.0
    else:
        k = min(b, c)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": p}


def plot_confusion(y_true, y_pred, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    labels = list(range(len(CLASS_NAMES)))
    counts = confusion_matrix(y_true, y_pred, labels=labels)
    normalized = counts / counts.sum(axis=1, keepdims=True).clip(min=1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(counts, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    axes[0].set_title(f"{title} - counts")
    sns.heatmap(normalized, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar=False,
                ax=axes[1], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    axes[1].set_title(f"{title} - row-normalized (diagonal = recall)")
    for ax in axes:
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(comparison: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    full = comparison[comparison["test_set"] == "full"].set_index("model")
    metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    x = np.arange(len(metrics))
    width = 0.8 / max(len(full), 1)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (name, row) in enumerate(full.iterrows()):
        values = [row[m] for m in metrics]
        bars = ax.bar(x + i * width - 0.4 + width / 2, values, width, label=name)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x, ["accuracy", "macro precision", "macro recall", "macro F1"])
    low = float(np.nanmin(full[metrics].to_numpy())) if len(full) else 0.0
    ax.set_ylim(max(0.0, low - 0.1), 1.0)
    ax.set_title(f"Test set ({int(full['n'].iloc[0]) if len(full) else 0} images) - same split, same code")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def evaluate_predictions(name: str, frame: pd.DataFrame, out_dir: Path) -> list[dict]:
    from sklearn.metrics import classification_report

    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "predictions.csv", index=False)
    frame[~frame["correct"]].sort_values("confidence", ascending=False).to_csv(
        out_dir / "misclassified.csv", index=False
    )

    rows, metrics_json = [], {"model": name}
    for subset_name, mask in [("full", np.ones(len(frame), bool)), ("unique_scans", frame["unique_scan"].to_numpy())]:
        y_true = frame.loc[mask, "true_index"].to_numpy()
        y_pred = frame.loc[mask, "pred_index"].to_numpy()
        metrics = summary_metrics(y_true, y_pred)
        metrics.update(bootstrap_ci(y_true, y_pred))
        metrics_json[subset_name] = metrics
        rows.append({"model": name, "test_set": subset_name, **{k: v for k, v in metrics.items() if not k.endswith("ci95")},
                     "accuracy_ci95_low": metrics["accuracy_ci95"][0], "accuracy_ci95_high": metrics["accuracy_ci95"][1],
                     "macro_f1_ci95_low": metrics["macro_f1_ci95"][0], "macro_f1_ci95_high": metrics["macro_f1_ci95"][1]})

    report = classification_report(
        frame["true_index"], frame["pred_index"], labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES, output_dict=True, zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(out_dir / "classification_report.csv")
    metrics_json["label_conflict_images"] = int(frame["label_conflict"].sum())
    metrics_json["label_conflict_errors"] = int((frame["label_conflict"] & ~frame["correct"]).sum())
    (out_dir / "metrics.json").write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")
    plot_confusion(frame["true_index"], frame["pred_index"], name, out_dir / "confusion_matrix.png")

    full = metrics_json["full"]
    print(f"\n=== {name} ===")
    print(classification_report(frame["true_index"], frame["pred_index"], target_names=CLASS_NAMES,
                                digits=4, zero_division=0))
    print(f"accuracy {full['accuracy']:.4f}  95% CI [{full['accuracy_ci95'][0]:.4f}, {full['accuracy_ci95'][1]:.4f}]")
    print(f"macro-F1 {full['macro_f1']:.4f}  95% CI [{full['macro_f1_ci95'][0]:.4f}, {full['macro_f1_ci95'][1]:.4f}]")
    print(f"unique-scan accuracy {metrics_json['unique_scans']['accuracy']:.4f} "
          f"on {metrics_json['unique_scans']['n']} images")
    return rows


def evaluate(specs: list[str], out_dir: Path = EVAL_DIR) -> pd.DataFrame:
    out_dir = Path(out_dir)
    parsed = [parse_model_spec(spec) for spec in specs]
    names = [name for name, _, _ in parsed]
    if len(set(names)) != len(names):
        raise ValueError(f"Model file names must be unique, got {names}")

    rows, predictions = [], {}
    for name, path, normalize in parsed:
        print(f"Evaluating {path.name} (normalize={normalize}) ...")
        frame = predict_test_set(path, normalize)
        predictions[name] = frame
        rows.extend(evaluate_predictions(name, frame, out_dir / name))

    comparison = pd.DataFrame(rows)
    comparison.to_csv(out_dir / "comparison.csv", index=False)
    plot_comparison(comparison, out_dir.parent / "accuracy_comparison.png")

    if len(predictions) >= 2:
        tests = []
        for a, b in combinations(predictions, 2):
            # align on file path so the test is truly paired
            merged = predictions[a][["output_path", "correct"]].merge(
                predictions[b][["output_path", "correct"]], on="output_path", suffixes=("_a", "_b")
            )
            result = mcnemar_exact(merged["correct_a"].to_numpy(), merged["correct_b"].to_numpy())
            tests.append({"model_a": a, "model_b": b, "n": len(merged), **result})
            print(f"\nMcNemar {a} vs {b}: {result['a_right_b_wrong']} vs {result['a_wrong_b_right']} "
                  f"discordant images, p = {result['p_value']:.4g}")
        pd.DataFrame(tests).to_csv(out_dir / "mcnemar.csv", index=False)

    print("\n" + comparison.round(4).to_string(index=False))
    print(f"\nSaved results to {out_dir}")
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved .keras models on the shared test set.")
    parser.add_argument("--model", action="append", required=True, metavar="PATH[=NORMALIZE]",
                        help="model file, optionally '=zero_one' / '=mobilenet' / '=none'. Repeat per model.")
    parser.add_argument("--out", type=Path, default=EVAL_DIR)
    args = parser.parse_args()
    evaluate(args.model, args.out)


if __name__ == "__main__":
    main()
