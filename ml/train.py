"""Training pipeline for the Facial Emotion Recognition CNN model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

from ml.config import (
    DEFAULT_MODEL_PATH,
    EMOTION_LABELS,
    GRAPHS_DIR,
    MOBILENET_MODEL_PATH,
    RANDOM_SEED,
    TRAINING_HISTORY_PATH,
    ensure_project_directories,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from ml.model import build_custom_cnn, build_mobilenetv2_model, compile_emotion_model
from ml.preprocessing import prepare_datasets


def _set_reproducibility(seed: int = RANDOM_SEED) -> None:
    """Set Python, NumPy, and TensorFlow random seeds for reproducible runs."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _build_data_augmenter() -> keras.Sequential:
    """Create mild, realistic facial image augmentations applied only during training."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08, fill_mode="nearest"),
            layers.RandomTranslation(0.08, 0.08, fill_mode="nearest"),
            layers.RandomZoom(0.08, fill_mode="nearest"),
        ],
        name="training_augmentation",
    )


def _make_tf_datasets(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int,
) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    """Wrap NumPy arrays in optimized tf.data pipelines with training-only augmentation."""
    augmenter = _build_data_augmenter()

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train))
        .shuffle(buffer_size=len(X_train), seed=RANDOM_SEED, reshuffle_each_iteration=True)
        .batch(batch_size)
        .map(
            lambda imgs, lbls: (augmenter(imgs, training=True), lbls),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((X_val, y_val))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_ds, val_ds


def _temper_class_weights(
    raw_weights: dict[int, float],
    power: float = 0.5,
) -> dict[int, float]:
    """Soften extreme inverse-frequency class weights (w^power, mean-normalized).

    On FER-2013, disgust (~1.5%) vs happy (~25.1%) yields a 16.5x ratio. Raising
    balanced weights to power=0.5 boosts minority recall without destabilizing gradients.
    """
    if power == 0.0:
        return {k: 1.0 for k in raw_weights}
    powered = {k: (v ** power) for k, v in raw_weights.items()}
    mean_val = sum(powered.values()) / max(len(powered), 1)
    return {k: round(float(v / mean_val), 4) for k, v in powered.items()}


def plot_training_history(
    history_dict: dict[str, list[float]],
    graphs_dir: Path = GRAPHS_DIR,
) -> dict[str, str]:
    """Generate and save accuracy, loss, and combined epoch performance plots."""
    ensure_project_directories()
    epochs = list(range(1, len(history_dict["accuracy"]) + 1))

    # 1. Accuracy plot
    acc_path = graphs_dir / "accuracy_curve.png"
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.plot(epochs, history_dict["accuracy"], label="Training Accuracy", linewidth=2, color="#2563eb")
    ax.plot(epochs, history_dict["val_accuracy"], label="Validation Accuracy", linewidth=2, color="#10b981")
    ax.set_title("Training Accuracy vs Validation Accuracy", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(acc_path, bbox_inches="tight")
    plt.close(fig)

    # 2. Loss plot
    loss_path = graphs_dir / "loss_curve.png"
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.plot(epochs, history_dict["loss"], label="Training Loss", linewidth=2, color="#ef4444")
    ax.plot(epochs, history_dict["val_loss"], label="Validation Loss", linewidth=2, color="#f59e0b")
    ax.set_title("Training Loss vs Validation Loss", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Categorical Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(loss_path, bbox_inches="tight")
    plt.close(fig)

    # 3. Combined performance + learning rate plot
    perf_path = graphs_dir / "performance_over_epochs.png"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)
    axes[0].plot(epochs, history_dict["accuracy"], label="Train Acc", linewidth=2, color="#2563eb")
    axes[0].plot(epochs, history_dict["val_accuracy"], label="Val Acc", linewidth=2, color="#10b981")
    axes[0].set_title("Accuracy Over Epochs", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    axes[1].plot(epochs, history_dict["loss"], label="Train Loss", linewidth=2, color="#ef4444")
    axes[1].plot(epochs, history_dict["val_loss"], label="Val Loss", linewidth=2, color="#f59e0b")
    axes[1].set_title("Loss Over Epochs", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend()

    fig.suptitle("Model Training & Validation Performance Over Epochs", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(perf_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "accuracy_curve": str(acc_path.relative_to(graphs_dir.parent.parent)).replace("\\", "/"),
        "loss_curve": str(loss_path.relative_to(graphs_dir.parent.parent)).replace("\\", "/"),
        "performance_over_epochs": str(perf_path.relative_to(graphs_dir.parent.parent)).replace("\\", "/"),
    }


def train_model(
    arch: str = "custom",
    epochs: int = 25,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_power: float = 0.5,
    use_cache: bool = True,
    model_output_path: Path | None = None,
    history_output_path: Path = TRAINING_HISTORY_PATH,
) -> dict[str, Any]:
    """Train the CNN on FER-2013 train split, validate per epoch, and save artifacts."""
    ensure_project_directories()
    _set_reproducibility(RANDOM_SEED)

    if model_output_path is None:
        model_output_path = DEFAULT_MODEL_PATH if arch == "custom" else MOBILENET_MODEL_PATH

    bundle = prepare_datasets(use_cache=use_cache, save_cache=True)
    train_ds, val_ds = _make_tf_datasets(
        bundle.X_train,
        bundle.y_train,
        bundle.X_val,
        bundle.y_val,
        batch_size=batch_size,
    )

    if arch == "custom":
        model = build_custom_cnn()
    elif arch == "mobilenetv2":
        model = build_mobilenetv2_model()
    else:
        raise ValueError(f"Unsupported architecture '{arch}'. Choose 'custom' or 'mobilenetv2'.")

    compile_emotion_model(model, learning_rate=learning_rate)
    model.summary()

    effective_class_weights = _temper_class_weights(bundle.class_weights, power=weight_power)
    print("Effective class weights:", {EMOTION_LABELS[k]: v for k, v in effective_class_weights.items()})

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_output_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    start_time = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=effective_class_weights if weight_power > 0.0 else None,
        callbacks=callbacks,
        verbose=2,
    )
    elapsed_seconds = round(time.perf_counter() - start_time, 2)

    # Load the exact checkpointed best model saved on disk to record true checkpoint metrics.
    best_model = keras.models.load_model(model_output_path)
    val_loss_best, val_acc_best = best_model.evaluate(val_ds, verbose=0)

    raw_history = history.history
    serializable_history: dict[str, list[float]] = {
        key: [round(float(val), 6) for val in values]
        for key, values in raw_history.items()
    }

    graph_paths = plot_training_history(serializable_history)

    best_epoch = int(np.argmax(serializable_history["val_accuracy"])) + 1
    result_payload = {
        "architecture": arch,
        "model_name": model.name,
        "model_path": str(model_output_path.relative_to(model_output_path.parent.parent)).replace("\\", "/"),
        "emotions": EMOTION_LABELS,
        "total_params": int(model.count_params()),
        "epochs_configured": epochs,
        "epochs_completed": len(serializable_history["accuracy"]),
        "best_epoch_by_val_accuracy": best_epoch,
        "batch_size": batch_size,
        "initial_learning_rate": learning_rate,
        "class_weight_power": weight_power,
        "effective_class_weights": {
            EMOTION_LABELS[k]: v for k, v in effective_class_weights.items()
        },
        "split_sizes": {
            "train": bundle.metadata["split_sizes"]["train"],
            "validation": bundle.metadata["split_sizes"]["validation"],
        },
        "best_checkpoint_validation_metrics": {
            "val_loss": round(float(val_loss_best), 6),
            "val_accuracy": round(float(val_acc_best), 6),
        },
        "training_duration_seconds": elapsed_seconds,
        "history": serializable_history,
        "graphs": graph_paths,
    }

    if arch == "custom":
        history_output_path.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    else:
        exp_path = history_output_path.with_name("mobilenetv2_training_history.json")
        exp_path.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")

    return result_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Facial Emotion Recognition CNN.")
    parser.add_argument("--arch", choices=["custom", "mobilenetv2"], default="custom")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-power", type=float, default=0.5)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    result = train_model(
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_power=args.weight_power,
        use_cache=not args.no_cache,
    )
    print("\nTraining completed successfully.")
    print("Model saved to:", result["model_path"])
    print("Best checkpoint validation metrics:", result["best_checkpoint_validation_metrics"])
    print("Training duration (s):", result["training_duration_seconds"])


if __name__ == "__main__":
    main()
