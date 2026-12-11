"""Model evaluation on the held-out FER-2013 test dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ml.config import (
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    DEFAULT_MODEL_PATH,
    EMOTION_LABELS,
    PER_CLASS_METRICS_PATH,
    TRAINING_HISTORY_PATH,
    ensure_project_directories,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tensorflow import keras

from ml.preprocessing import prepare_datasets


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    save_path: Path = CONFUSION_MATRIX_PATH,
) -> Path:
    """Save an annotated confusion matrix heatmap with counts and row-normalized percentages."""
    ensure_project_directories()
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float32), np.maximum(row_sums, 1)) * 100.0

    fig, ax = plt.subplots(figsize=(9, 7.5), dpi=150)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Percentage (%)", fontsize=10)

    ax.set_title("Test Dataset Confusion Matrix (Counts & Recall %)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Emotion", fontsize=11)
    ax.set_ylabel("True Emotion", fontsize=11)

    ticks = np.arange(len(labels))
    display_labels = [lbl.capitalize() for lbl in labels]
    ax.set_xticks(ticks)
    ax.set_xticklabels(display_labels, rotation=30, ha="right")
    ax.set_yticks(ticks)
    ax.set_yticklabels(display_labels)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm_norm[i, j]
            text_color = "white" if pct > 52.0 else "#0f172a"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_per_class_metrics(
    per_class: dict[str, dict[str, float]],
    labels: list[str],
    save_path: Path = PER_CLASS_METRICS_PATH,
) -> Path:
    """Plot Precision, Recall, and F1-score for each of the seven emotion categories."""
    ensure_project_directories()
    x = np.arange(len(labels))
    width = 0.26

    precisions = [per_class[lbl]["precision"] for lbl in labels]
    recalls = [per_class[lbl]["recall"] for lbl in labels]
    f1s = [per_class[lbl]["f1_score"] for lbl in labels]

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=150)
    ax.bar(x - width, precisions, width, label="Precision", color="#3b82f6")
    ax.bar(x, recalls, width, label="Recall", color="#10b981")
    ax.bar(x + width, f1s, width, label="F1-Score", color="#8b5cf6")

    ax.set_title("Per-Class Test Performance (Precision, Recall, F1-Score)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Emotion Category")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl.capitalize() for lbl in labels])
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def _analyze_difficult_classes(
    cm: np.ndarray,
    per_class: dict[str, dict[str, float]],
    labels: list[str],
) -> list[dict[str, Any]]:
    """Identify lowest-F1 classes and their most frequent misclassifications."""
    sorted_by_f1 = sorted(labels, key=lambda lbl: per_class[lbl]["f1_score"])
    findings: list[dict[str, Any]] = []

    for lbl in sorted_by_f1[:3]:
        idx = labels.index(lbl)
        row = cm[idx].copy()
        row[idx] = 0
        top_confused_idx = int(np.argmax(row))
        findings.append(
            {
                "emotion": lbl,
                "f1_score": per_class[lbl]["f1_score"],
                "precision": per_class[lbl]["precision"],
                "recall": per_class[lbl]["recall"],
                "support": per_class[lbl]["support"],
                "most_often_confused_with": labels[top_confused_idx],
                "confused_count": int(row[top_confused_idx]),
            }
        )
    return findings


def evaluate_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    report_output_path: Path = CLASSIFICATION_REPORT_PATH,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Evaluate the saved Keras model strictly on the separate Data/test split."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run training first (python -m ml.train)."
        )

    ensure_project_directories()
    bundle = prepare_datasets(use_cache=use_cache, save_cache=True)

    model = keras.models.load_model(model_path)
    test_loss, test_keras_acc = model.evaluate(bundle.X_test, bundle.y_test, batch_size=64, verbose=0)

    probabilities = model.predict(bundle.X_test, batch_size=64, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)
    y_true = bundle.y_test_indices

    overall_accuracy = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    sklearn_report = classification_report(
        y_true,
        y_pred,
        target_names=EMOTION_LABELS,
        output_dict=True,
        zero_division=0,
    )
    sklearn_report_text = classification_report(
        y_true,
        y_pred,
        target_names=EMOTION_LABELS,
        digits=4,
        zero_division=0,
    )

    per_class_metrics: dict[str, dict[str, Any]] = {}
    for lbl in EMOTION_LABELS:
        stats = sklearn_report[lbl]
        per_class_metrics[lbl] = {
            "precision": round(float(stats["precision"]), 4),
            "recall": round(float(stats["recall"]), 4),
            "f1_score": round(float(stats["f1-score"]), 4),
            "support": int(stats["support"]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(EMOTION_LABELS))))
    cm_path = plot_confusion_matrix(cm, EMOTION_LABELS, save_path=CONFUSION_MATRIX_PATH)
    per_class_path = plot_per_class_metrics(
        per_class_metrics, EMOTION_LABELS, save_path=PER_CLASS_METRICS_PATH
    )

    # Include saved validation metrics separately so validation and test are never conflated.
    validation_reference = None
    if TRAINING_HISTORY_PATH.is_file():
        history_json = json.loads(TRAINING_HISTORY_PATH.read_text(encoding="utf-8"))
        validation_reference = history_json.get("best_checkpoint_validation_metrics")

    difficult_classes = _analyze_difficult_classes(cm, per_class_metrics, EMOTION_LABELS)

    evaluation_payload = {
        "evaluation_split": "test",
        "test_samples": int(len(y_true)),
        "model_path": str(model_path.relative_to(model_path.parent.parent)).replace("\\", "/"),
        "emotions": EMOTION_LABELS,
        "test_metrics": {
            "loss": round(float(test_loss), 6),
            "accuracy": round(overall_accuracy, 6),
            "keras_accuracy": round(float(test_keras_acc), 6),
            "precision_macro": round(float(macro_p), 6),
            "recall_macro": round(float(macro_r), 6),
            "f1_macro": round(float(macro_f1), 6),
            "precision_weighted": round(float(weighted_p), 6),
            "recall_weighted": round(float(weighted_r), 6),
            "f1_weighted": round(float(weighted_f1), 6),
        },
        "validation_metrics_reference": validation_reference,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "difficult_classes_analysis": difficult_classes,
        "classification_report_text": sklearn_report_text,
        "graphs": {
            "confusion_matrix": str(cm_path.relative_to(cm_path.parent.parent)).replace("\\", "/"),
            "per_class_metrics": str(per_class_path.relative_to(per_class_path.parent.parent.parent)).replace("\\", "/"),
        },
    }

    report_output_path.write_text(json.dumps(evaluation_payload, indent=2), encoding="utf-8")
    return evaluation_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained CNN on the FER-2013 test set.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    results = evaluate_model(model_path=args.model_path, use_cache=not args.no_cache)
    print("\n=== TEST SET CLASSIFICATION REPORT ===")
    print(results["classification_report_text"])
    print("Test Metrics:", results["test_metrics"])
    print("Validation Reference (separate from test):", results["validation_metrics_reference"])
    print("Difficult Classes:", results["difficult_classes_analysis"])


if __name__ == "__main__":
    main()
