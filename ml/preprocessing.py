"""Dataset preprocessing, stratified validation splitting, class weighting, and EDA runner."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from ml.config import (
    DATA_DIR,
    DATASET_SUMMARY_PATH,
    DEFAULT_CACHE_PATH,
    EMOTION_LABELS,
    GRAPHS_DIR,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CLASSES,
    PROJECT_ROOT,
    RANDOM_SEED,
    VALIDATION_SPLIT,
    ensure_project_directories,
)
from ml.data_loader import (
    count_dataset_images,
    load_split_images,
    plot_class_distribution,
    plot_sample_images,
)


@dataclass
class DatasetBundle:
    """Container holding split image arrays, labels, class weights, and metadata."""

    X_train: np.ndarray
    y_train: np.ndarray
    y_train_indices: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    y_val_indices: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    y_test_indices: np.ndarray
    class_weights: dict[int, float]
    metadata: dict[str, Any]


def normalize_images(images: np.ndarray) -> np.ndarray:
    """Normalize uint8 pixel values [0, 255] to float32 [0.0, 1.0] and verify shape."""
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., np.newaxis]
    if arr.shape[1:] != (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS):
        raise ValueError(
            f"Expected image shape (*, {IMAGE_HEIGHT}, {IMAGE_WIDTH}, {IMAGE_CHANNELS}), "
            f"got {arr.shape}"
        )
    if arr.max(initial=0.0) > 1.0:
        arr = arr / 255.0
    return arr


def encode_labels(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """One-hot encode integer emotion labels into shape (N, num_classes)."""
    indices = np.asarray(labels, dtype=np.int32).ravel()
    return np.eye(num_classes, dtype=np.float32)[indices]


def split_train_validation(
    X_train_full: np.ndarray,
    y_train_full: np.ndarray,
    val_split: float = VALIDATION_SPLIT,
    random_state: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a stratified train/validation split solely from the training dataset.

    The separate test dataset is never touched here.
    """
    if not 0.0 < val_split < 0.5:
        raise ValueError(f"val_split must be between 0 and 0.5, got {val_split}")

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_split,
        stratify=y_train_full,
        random_state=random_state,
    )
    return X_train, X_val, y_train, y_val


def compute_balanced_class_weights(y_train_indices: np.ndarray) -> dict[int, float]:
    """Compute balanced class weights from training labels to mitigate class imbalance."""
    classes = np.arange(NUM_CLASSES, dtype=np.int32)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train_indices,
    )
    return {int(cls_idx): round(float(weight), 4) for cls_idx, weight in zip(classes, weights)}


def _cache_matches_disk(cache_path: Path, disk_counts: dict[str, dict[str, int]]) -> bool:
    """Validate that a saved uint8 .npz cache matches current counts in Data/."""
    if not cache_path.is_file():
        return False
    try:
        with np.load(cache_path, allow_pickle=False) as cached:
            expected_train = sum(disk_counts["train"].values())
            expected_test = sum(disk_counts["test"].values())
            return (
                int(cached["X_train_full"].shape[0]) == expected_train
                and int(cached["X_test"].shape[0]) == expected_test
            )
    except Exception:
        return False


def load_raw_arrays(
    data_dir: Path = DATA_DIR,
    use_cache: bool = True,
    save_cache: bool = True,
    cache_path: Path = DEFAULT_CACHE_PATH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load uint8 train and test arrays from Data/ with optional single-file npz caching."""
    disk_counts = count_dataset_images(data_dir)

    if use_cache and _cache_matches_disk(cache_path, disk_counts):
        with np.load(cache_path, allow_pickle=False) as cached:
            X_train_full = cached["X_train_full"]
            y_train_full = cached["y_train_full"]
            X_test = cached["X_test"]
            y_test = cached["y_test"]
        try:
            rel_cache = str(cache_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        except ValueError:
            rel_cache = cache_path.name
        stats = {
            "source": "cache",
            "cache_path": rel_cache,
            "disk_counts": disk_counts,
            "train_skipped": 0,
            "test_skipped": 0,
        }
        return X_train_full, y_train_full, X_test, y_test, stats

    X_train_full, y_train_full, train_stats = load_split_images("train", data_dir=data_dir)
    X_test, y_test, test_stats = load_split_images("test", data_dir=data_dir)

    if save_cache:
        ensure_project_directories()
        np.savez_compressed(
            cache_path,
            X_train_full=X_train_full,
            y_train_full=y_train_full,
            X_test=X_test,
            y_test=y_test,
        )

    try:
        rel_cache = str(cache_path.relative_to(PROJECT_ROOT)).replace("\\", "/") if save_cache else None
    except ValueError:
        rel_cache = cache_path.name if save_cache else None

    stats = {
        "source": "disk",
        "cache_path": rel_cache,
        "disk_counts": disk_counts,
        "train_skipped": train_stats["skipped_count"],
        "test_skipped": test_stats["skipped_count"],
    }
    return X_train_full, y_train_full, X_test, y_test, stats


def prepare_datasets(
    data_dir: Path = DATA_DIR,
    val_split: float = VALIDATION_SPLIT,
    random_state: int = RANDOM_SEED,
    use_cache: bool = True,
    save_cache: bool = True,
    normalize: bool = True,
    one_hot: bool = True,
) -> DatasetBundle:
    """Load, split, normalize, and encode FER-2013 data cleanly for training & evaluation."""
    X_train_full, y_train_full, X_test_raw, y_test_indices, load_stats = load_raw_arrays(
        data_dir=data_dir,
        use_cache=use_cache,
        save_cache=save_cache,
    )

    X_train_raw, X_val_raw, y_train_indices, y_val_indices = split_train_validation(
        X_train_full,
        y_train_full,
        val_split=val_split,
        random_state=random_state,
    )

    if normalize:
        X_train = normalize_images(X_train_raw)
        X_val = normalize_images(X_val_raw)
        X_test = normalize_images(X_test_raw)
    else:
        X_train, X_val, X_test = X_train_raw, X_val_raw, X_test_raw

    if one_hot:
        y_train = encode_labels(y_train_indices)
        y_val = encode_labels(y_val_indices)
        y_test = encode_labels(y_test_indices)
    else:
        y_train, y_val, y_test = y_train_indices, y_val_indices, y_test_indices

    class_weights = compute_balanced_class_weights(y_train_indices)

    def _counts_for(indices: np.ndarray) -> dict[str, int]:
        return {
            emotion: int(np.sum(indices == idx))
            for idx, emotion in enumerate(EMOTION_LABELS)
        }

    metadata = {
        "emotions": EMOTION_LABELS,
        "image_shape": [IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS],
        "validation_split": val_split,
        "random_seed": random_state,
        "normalized_range": [0.0, 1.0] if normalize else [0, 255],
        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "counts_per_split": {
            "train": _counts_for(y_train_indices),
            "validation": _counts_for(y_val_indices),
            "test": _counts_for(y_test_indices),
        },
        "class_weights": class_weights,
        "load_stats": load_stats,
    }

    return DatasetBundle(
        X_train=X_train,
        y_train=y_train,
        y_train_indices=y_train_indices,
        X_val=X_val,
        y_val=y_val,
        y_val_indices=y_val_indices,
        X_test=X_test,
        y_test=y_test,
        y_test_indices=y_test_indices,
        class_weights=class_weights,
        metadata=metadata,
    )


def run_preprocessing_and_eda(
    use_cache: bool = True,
    save_cache: bool = True,
) -> dict[str, Any]:
    """Execute full dataset loading, preprocessing, visualization, and summary saving."""
    ensure_project_directories()
    bundle = prepare_datasets(use_cache=use_cache, save_cache=save_cache)

    disk_counts = count_dataset_images(DATA_DIR)
    dist_plot = plot_class_distribution(
        disk_counts,
        save_path=GRAPHS_DIR / "dataset_distribution.png",
    )
    sample_plot = plot_sample_images(
        bundle.X_train,
        bundle.y_train_indices,
        save_path=GRAPHS_DIR / "sample_images.png",
    )

    summary = {
        **bundle.metadata,
        "generated_graphs": {
            "dataset_distribution": str(dist_plot.relative_to(DATA_DIR.parent)).replace("\\", "/"),
            "sample_images": str(sample_plot.relative_to(DATA_DIR.parent)).replace("\\", "/"),
        },
    }
    DATASET_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze, preprocess, and visualize the FER-2013 dataset."
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Read directly from Data/ instead of reusing results/cache/fer2013_uint8.npz.",
    )
    parser.add_argument(
        "--skip-save-cache",
        action="store_true",
        help="Do not write a compressed uint8 cache file after loading.",
    )
    args = parser.parse_args()

    summary = run_preprocessing_and_eda(
        use_cache=not args.no_cache,
        save_cache=not args.skip_save_cache,
    )
    print("Dataset preprocessing & visualization completed.")
    print("Split sizes:", summary["split_sizes"])
    print("Class weights:", summary["class_weights"])
    print("Saved graphs:", summary["generated_graphs"])


if __name__ == "__main__":
    main()
