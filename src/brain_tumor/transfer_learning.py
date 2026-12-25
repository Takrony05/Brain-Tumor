"""MobileNetV2 transfer learning (Ashraf).

Two-phase recipe:

1. **Feature extraction** - the ImageNet backbone is frozen; only the new
   classification head is trained (higher learning rate, 1e-3).
2. **Fine-tuning** - the top part of the backbone (from layer ``FINE_TUNE_AT``)
   is unfrozen and trained together with the head at a much lower learning rate
   (1e-4), so the pretrained features are adapted, not destroyed.

The data comes from the shared loader with ``normalize="mobilenet"``
(pixels already in [-1, 1]), so the model does NOT contain a rescaling layer.

Run (from the repo root)::

    python -m src.brain_tumor.transfer_learning
    python -m src.brain_tumor.transfer_learning --head-epochs 2 --fine-tune-epochs 2   # quick check

Outputs:

    models/mobilenetv2.keras             best model (lowest validation loss)
    models/mobilenetv2.json              metadata: normalization, classes, settings
    results/mobilenetv2_history.csv      per-epoch loss/accuracy for both phases
    results/training_history.png         learning curves (phase boundary marked)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from .config import (
    BATCH_SIZE,
    IMG_CHANNELS,
    IMG_SIZE,
    MANIFEST_PATH,
    NORMALIZE_MOBILENET,
    NUM_CLASSES,
    ROOT_DIR,
    SEED,
)
from .data import make_datasets

MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
MODEL_NAME = "mobilenetv2"

# MobileNetV2 has 154 layers. Unfreezing from layer 100 trains roughly the
# last five inverted-residual blocks (block_11 ... block_16 + Conv_1): the
# high-level, task-specific features. Early layers (edges, textures) transfer
# well from ImageNet and stay frozen.
FINE_TUNE_AT = 100

HEAD_LR = 1e-3
# Chosen on validation: 1e-4 reached val_loss 0.090, 1e-5 stalled at 0.207
# (ReduceLROnPlateau shrank it to almost zero before the model converged).
FINE_TUNE_LR = 1e-4
DROPOUT = 0.3


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model(weights: str | None = "imagenet", dropout: float = DROPOUT):
    """Return ``(model, base)`` with the backbone frozen."""
    input_shape = (*IMG_SIZE, IMG_CHANNELS)
    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape, include_top=False, weights=weights
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=input_shape, name="image")  # already in [-1, 1]
    # training=False keeps BatchNorm in inference mode, even after unfreezing.
    # Otherwise the small MRI batches would overwrite ImageNet's BN statistics
    # and wreck the pretrained features in the first fine-tuning epoch.
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)
    model = tf.keras.Model(inputs, outputs, name=MODEL_NAME)
    return model, base


def unfreeze_top(base, fine_tune_at: int = FINE_TUNE_AT) -> int:
    """Unfreeze ``base.layers[fine_tune_at:]`` except BatchNorm. Returns #trainable layers."""
    base.trainable = True
    for index, layer in enumerate(base.layers):
        if index < fine_tune_at or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    return sum(layer.trainable for layer in base.layers)


def compile_model(model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------
def class_weights(class_names: list[str]) -> dict[int, float]:
    """Balanced weights from the frozen manifest: total / (k * n_c)."""
    manifest = pd.read_csv(MANIFEST_PATH)
    counts = manifest[manifest["split"] == "train"]["class_name"].value_counts()
    counts = [int(counts.get(name, 0)) for name in class_names]
    total = sum(counts)
    return {i: total / (len(counts) * n) for i, n in enumerate(counts) if n}


def _callbacks(checkpoint: Path, patience: int, reduce_lr: bool, best_so_far: float | None = None):
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(checkpoint),
            monitor="val_loss",
            save_best_only=True,
            # carry phase 1's best into phase 2, so fine-tuning only overwrites
            # the saved model if it actually beats the frozen-backbone model
            initial_value_threshold=best_so_far,
            verbose=1,
        ),
    ]
    if reduce_lr:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7, verbose=1
            )
        )
    return callbacks


def _history_frame(history, phase: str, start_epoch: int) -> pd.DataFrame:
    frame = pd.DataFrame(history.history)
    frame.insert(0, "phase", phase)
    frame.insert(0, "epoch", np.arange(start_epoch + 1, start_epoch + len(frame) + 1))
    return frame


def plot_history(history: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fine_start = history.loc[history["phase"] == "fine_tune", "epoch"].min()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, title in [
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "loss", "Loss (categorical cross-entropy)"),
    ]:
        ax.plot(history["epoch"], history[metric], marker="o", ms=3, label="train")
        ax.plot(history["epoch"], history[f"val_{metric}"], marker="o", ms=3, label="validation")
        if pd.notna(fine_start):
            ax.axvline(fine_start - 0.5, color="grey", ls="--", lw=1)
            ax.text(fine_start - 0.4, ax.get_ylim()[1], " fine-tuning", va="top", color="grey")
        ax.set_title(f"MobileNetV2 - {title}")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------
def train(
    head_epochs: int = 15,
    fine_tune_epochs: int = 20,
    fine_tune_at: int = FINE_TUNE_AT,
    head_lr: float = HEAD_LR,
    fine_tune_lr: float = FINE_TUNE_LR,
    batch_size: int = BATCH_SIZE,
    augment: bool = True,
    use_class_weights: bool = True,
    weights: str | None = "imagenet",
    cache: bool = False,
    output: Path = MODELS_DIR / f"{MODEL_NAME}.keras",
):
    tf.keras.utils.set_random_seed(SEED)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Test set is deliberately NOT used here: model selection uses validation only.
    train_ds, val_ds, _test_ds, names = make_datasets(
        normalize=NORMALIZE_MOBILENET, batch_size=batch_size, augment=augment, cache=cache
    )
    weights_by_class = class_weights(names) if use_class_weights else None
    if weights_by_class:
        print("Class weights:", {names[i]: round(w, 3) for i, w in weights_by_class.items()})

    model, base = build_model(weights=weights)

    # ---- phase 1: train the head only ----
    compile_model(model, head_lr)
    print(f"\nPhase 1 - frozen backbone, trainable params: "
          f"{sum(int(np.prod(w.shape)) for w in model.trainable_weights):,}")
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=head_epochs,
        class_weight=weights_by_class,
        callbacks=_callbacks(output, patience=4, reduce_lr=False),
        verbose=2,
    )
    history = _history_frame(h1, "head", 0)

    # ---- phase 2: fine-tune the top of the backbone ----
    if fine_tune_epochs > 0:
        n_trainable = unfreeze_top(base, fine_tune_at)
        compile_model(model, fine_tune_lr)  # recompile is required after changing .trainable
        print(f"\nPhase 2 - fine-tuning {n_trainable} backbone layers from index {fine_tune_at}, "
              f"trainable params: {sum(int(np.prod(w.shape)) for w in model.trainable_weights):,}")
        h2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            class_weight=weights_by_class,
            callbacks=_callbacks(
                output, patience=5, reduce_lr=True, best_so_far=float(history["val_loss"].min())
            ),
            verbose=2,
        )
        history = pd.concat([history, _history_frame(h2, "fine_tune", len(history))], ignore_index=True)

    # The checkpoint holds the model with the lowest validation loss over BOTH
    # phases; reload it so the returned model is exactly the saved one.
    model = tf.keras.models.load_model(output)

    history.to_csv(RESULTS_DIR / f"{MODEL_NAME}_history.csv", index=False)
    plot_history(history, RESULTS_DIR / "training_history.png")

    metadata = {
        "model": MODEL_NAME,
        "normalize": NORMALIZE_MOBILENET,
        "class_names": names,
        "image_size": list(IMG_SIZE),
        "backbone_weights": weights,
        "fine_tune_at": fine_tune_at,
        "head_lr": head_lr,
        "fine_tune_lr": fine_tune_lr,
        "batch_size": batch_size,
        "augment": augment,
        "class_weights": use_class_weights,
        "epochs_run": {
            "head": int((history["phase"] == "head").sum()),
            "fine_tune": int((history["phase"] == "fine_tune").sum()),
        },
        "best_val_loss": float(history["val_loss"].min()),
        "best_val_accuracy": float(history["val_accuracy"].iloc[int(np.argmin(history["val_loss"].to_numpy()))]),
        "seed": SEED,
        "tensorflow": tf.__version__,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved {output.relative_to(ROOT_DIR) if output.is_relative_to(ROOT_DIR) else output}")
    return model, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MobileNetV2 (transfer learning).")
    parser.add_argument("--head-epochs", type=int, default=15)
    parser.add_argument("--fine-tune-epochs", type=int, default=20)
    parser.add_argument("--fine-tune-at", type=int, default=FINE_TUNE_AT)
    parser.add_argument("--head-lr", type=float, default=HEAD_LR)
    parser.add_argument("--fine-tune-lr", type=float, default=FINE_TUNE_LR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--cache", action="store_true", help="cache decoded images in RAM")
    parser.add_argument("--output", type=Path, default=MODELS_DIR / f"{MODEL_NAME}.keras")
    args = parser.parse_args()
    train(
        head_epochs=args.head_epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        fine_tune_at=args.fine_tune_at,
        head_lr=args.head_lr,
        fine_tune_lr=args.fine_tune_lr,
        batch_size=args.batch_size,
        augment=not args.no_augment,
        use_class_weights=not args.no_class_weights,
        cache=args.cache,
        output=args.output,
    )


if __name__ == "__main__":
    main()
