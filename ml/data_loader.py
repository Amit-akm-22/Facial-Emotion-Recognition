"""Dataset inspection, safe grayscale image loading, and visualization utilities."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ml.config import (
    DATA_DIR,
    EMOTION_LABELS,
    GRAPHS_DIR,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    LABEL_TO_INDEX,
    SUPPORTED_IMAGE_EXTENSIONS,
    ensure_project_directories,
)

import cv2
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend so plotting works cleanly in scripts/Windows.
import matplotlib.pyplot as plt
import numpy as np


def count_dataset_images(
    data_dir: Path = DATA_DIR,
    emotions: list[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Count valid image filenames per split ('train', 'test') and emotion category.

    Args:
        data_dir: Root directory containing 'train' and 'test' folders.
        emotions: Ordered list of emotion category folder names.

    Returns:
        Nested mapping: {"train": {emotion: count, ...}, "test": {emotion: count, ...}}.
    """
    emotions = emotions or EMOTION_LABELS
    summary: dict[str, dict[str, int]] = {}

    for split in ("train", "test"):
        split_counts: dict[str, int] = {}
        split_dir = data_dir / split
        for emotion in emotions:
            emotion_dir = split_dir / emotion
            if not emotion_dir.is_dir():
                split_counts[emotion] = 0
                continue
            count = sum(
                1
                for entry in emotion_dir.iterdir()
                if entry.is_file() and entry.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            )
            split_counts[emotion] = count
        summary[split] = split_counts

    return summary


def load_single_grayscale_image(
    image_path: Path,
    target_size: tuple[int, int] = (IMAGE_WIDTH, IMAGE_HEIGHT),
) -> np.ndarray | None:
    """Safely load a single image as a 48x48 uint8 grayscale NumPy array.

    Uses np.fromfile + cv2.imdecode to handle Windows paths safely and avoid crashes
    on corrupted or unreadable files.

    Args:
        image_path: Path to the image file.
        target_size: Expected (width, height) tuple.

    Returns:
        2D uint8 grayscale array (H, W) or None if the file cannot be decoded.
    """
    try:
        if not image_path.is_file() or image_path.stat().st_size == 0:
            return None
        raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
        if raw_bytes.size == 0:
            return None
        image = cv2.imdecode(raw_bytes, cv2.IMREAD_GRAYSCALE)
        if image is None or image.size == 0:
            return None
        expected_w, expected_h = target_size
        if image.shape[1] != expected_w or image.shape[0] != expected_h:
            image = cv2.resize(image, (expected_w, expected_h), interpolation=cv2.INTER_AREA)
        return image
    except Exception:
        return None


def _load_file_record(task: tuple[Path, int]) -> tuple[np.ndarray | None, int, str]:
    """Helper for threaded image loading."""
    file_path, label_idx = task
    img = load_single_grayscale_image(file_path)
    return img, label_idx, str(file_path)


def load_split_images(
    split: str,
    data_dir: Path = DATA_DIR,
    emotions: list[str] | None = None,
    max_workers: int = 8,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load all valid images for a dataset split ('train' or 'test') into NumPy arrays.

    Args:
        split: Either 'train' or 'test'.
        data_dir: Root Data directory.
        emotions: Ordered list of emotion labels.
        max_workers: Thread pool worker count for faster Windows file I/O.

    Returns:
        Tuple of:
            - images: uint8 array with shape (N, 48, 48, 1)
            - labels: int32 array with shape (N,)
            - stats: dictionary with loaded counts, missing folders, and skipped files.
    """
    if split not in ("train", "test"):
        raise ValueError(f"Split must be 'train' or 'test', got '{split}'.")

    emotions = emotions or EMOTION_LABELS
    split_dir = data_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Dataset split directory not found: {split_dir}")

    tasks: list[tuple[Path, int]] = []
    missing_folders: list[str] = []

    for emotion in emotions:
        emotion_dir = split_dir / emotion
        if not emotion_dir.is_dir():
            missing_folders.append(str(emotion_dir))
            continue

        label_idx = LABEL_TO_INDEX[emotion]
        files = sorted(
            entry
            for entry in emotion_dir.iterdir()
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        for file_path in files:
            tasks.append((file_path, label_idx))

    if not tasks:
        raise RuntimeError(f"No valid image files found under {split_dir}")

    images_list: list[np.ndarray] = []
    labels_list: list[int] = []
    skipped_files: list[str] = []
    loaded_counts: dict[str, int] = {emotion: 0 for emotion in emotions}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for img, label_idx, file_str in executor.map(_load_file_record, tasks, chunksize=64):
            if img is None:
                skipped_files.append(file_str)
                continue
            images_list.append(img)
            labels_list.append(label_idx)
            loaded_counts[emotions[label_idx]] += 1

    images_array = np.asarray(images_list, dtype=np.uint8)[..., np.newaxis]
    labels_array = np.asarray(labels_list, dtype=np.int32)

    stats: dict[str, Any] = {
        "split": split,
        "total_loaded": int(len(labels_array)),
        "skipped_count": len(skipped_files),
        "skipped_files": skipped_files[:50],
        "missing_folders": missing_folders,
        "counts_by_emotion": loaded_counts,
    }
    return images_array, labels_array, stats


def plot_class_distribution(
    counts: dict[str, dict[str, int]],
    save_path: Path | None = None,
    show: bool = False,
) -> Path:
    """Create and save a grouped bar chart showing train vs test counts per emotion."""
    ensure_project_directories()
    save_path = save_path or (GRAPHS_DIR / "dataset_distribution.png")

    emotions = EMOTION_LABELS
    train_counts = [counts.get("train", {}).get(e, 0) for e in emotions]
    test_counts = [counts.get("test", {}).get(e, 0) for e in emotions]

    x = np.arange(len(emotions))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 6), dpi=150)
    bars_train = ax.bar(x - width / 2, train_counts, width, label="Train", color="#2563eb")
    bars_test = ax.bar(x + width / 2, test_counts, width, label="Test", color="#10b981")

    ax.set_title("FER-2013 Dataset Class Distribution (Train vs Test)", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Facial Expression Category", fontsize=11)
    ax.set_ylabel("Number of Images", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([e.capitalize() for e in emotions], fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True)

    for bar in list(bars_train) + list(bars_test):
        height = bar.get_height()
        ax.annotate(
            f"{int(height):,}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return save_path


def plot_sample_images(
    images: np.ndarray,
    labels: np.ndarray,
    save_path: Path | None = None,
    samples_per_class: int = 5,
    random_seed: int = 42,
    show: bool = False,
) -> Path:
    """Plot a grid of sample grayscale images from each emotion category."""
    ensure_project_directories()
    save_path = save_path or (GRAPHS_DIR / "sample_images.png")

    rng = np.random.default_rng(random_seed)
    num_classes = len(EMOTION_LABELS)

    fig, axes = plt.subplots(
        num_classes,
        samples_per_class,
        figsize=(samples_per_class * 2.1, num_classes * 2.1),
        dpi=140,
    )

    for row_idx, emotion in enumerate(EMOTION_LABELS):
        matching_indices = np.where(labels == row_idx)[0]
        if len(matching_indices) > 0:
            chosen = rng.choice(
                matching_indices,
                size=min(samples_per_class, len(matching_indices)),
                replace=False,
            )
        else:
            chosen = np.array([], dtype=int)

        for col_idx in range(samples_per_class):
            ax = axes[row_idx, col_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx < len(chosen):
                img = images[chosen[col_idx]].squeeze()
                ax.imshow(img, cmap="gray", vmin=0, vmax=255 if img.max() > 1.0 else 1.0)
            else:
                ax.axis("off")

            if col_idx == 0:
                ax.set_ylabel(
                    emotion.capitalize(),
                    fontsize=11,
                    fontweight="bold",
                    rotation=0,
                    labelpad=38,
                    va="center",
                )

    fig.suptitle(
        "Sample Facial Images Across All Seven Expression Categories (48x48 Grayscale)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return save_path
