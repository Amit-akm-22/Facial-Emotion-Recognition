"""Unit and integration tests for the ML preprocessing, CNN, prediction, and Grad-CAM modules."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ml.config import DATA_DIR, DEFAULT_MODEL_PATH, EMOTION_LABELS, NUM_CLASSES
from ml.data_loader import count_dataset_images, load_single_grayscale_image
from ml.gradcam import compute_gradcam_heatmap, find_last_conv_layer_name, generate_gradcam_visuals
from ml.model import build_custom_cnn, compile_emotion_model
from ml.predict import (
    load_emotion_model,
    load_face_detector,
    load_image_from_path,
    predict_emotions_from_array,
)
from ml.preprocessing import encode_labels, normalize_images, split_train_validation


def test_dataset_counts_match_fer2013() -> None:
    counts = count_dataset_images(DATA_DIR)
    assert set(counts.keys()) == {"train", "test"}
    for split in ("train", "test"):
        assert list(counts[split].keys()) == EMOTION_LABELS
        assert all(val > 0 for val in counts[split].values())
    assert sum(counts["train"].values()) == 28709
    assert sum(counts["test"].values()) == 7178


def test_safe_single_image_loading(tmp_path: Path) -> None:
    sample_file = next((DATA_DIR / "test" / "happy").glob("*.jpg"))
    arr = load_single_grayscale_image(sample_file)
    assert arr is not None
    assert arr.shape == (48, 48)
    assert arr.dtype == np.uint8

    missing = load_single_grayscale_image(tmp_path / "does_not_exist.jpg")
    assert missing is None

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not-a-valid-jpeg")
    assert load_single_grayscale_image(corrupt) is None


def test_preprocessing_normalization_encoding_and_stratified_split() -> None:
    rng = np.random.default_rng(42)
    X = rng.integers(0, 256, size=(70, 48, 48, 1), dtype=np.uint8)
    y = np.repeat(np.arange(NUM_CLASSES, dtype=np.int32), 10)

    X_tr, X_val, y_tr, y_val = split_train_validation(X, y, val_split=0.2, random_state=42)
    assert len(X_tr) == 56
    assert len(X_val) == 14
    # Stratified split keeps exact class balance (2 per class in val)
    for cls_idx in range(NUM_CLASSES):
        assert int(np.sum(y_val == cls_idx)) == 2

    X_norm = normalize_images(X_tr)
    assert X_norm.dtype == np.float32
    assert float(X_norm.min()) >= 0.0 and float(X_norm.max()) <= 1.0

    y_ohe = encode_labels(y_tr)
    assert y_ohe.shape == (56, NUM_CLASSES)
    assert np.allclose(y_ohe.sum(axis=1), 1.0)


def test_custom_cnn_architecture_and_gradcam_compatibility() -> None:
    model = compile_emotion_model(build_custom_cnn())
    assert tuple(model.input_shape) == (None, 48, 48, 1)
    assert tuple(model.output_shape) == (None, NUM_CLASSES)
    assert find_last_conv_layer_name(model) == "last_conv_relu"

    dummy_face = np.random.randint(0, 255, size=(48, 48), dtype=np.uint8)
    heatmap, cls_idx, prob = compute_gradcam_heatmap(
        model=model,
        preprocessed_face=(dummy_face.astype(np.float32) / 255.0)[np.newaxis, ..., np.newaxis],
    )
    assert heatmap.shape == (6, 6)
    assert 0 <= cls_idx < NUM_CLASSES
    assert 0.0 <= prob <= 1.0
    assert float(heatmap.min()) >= 0.0 and float(heatmap.max()) <= 1.0

    visuals = generate_gradcam_visuals(model=model, raw_face_uint8=dummy_face)
    assert visuals["target_emotion"] in EMOTION_LABELS
    assert len(visuals["original_face_base64"]) > 20
    assert len(visuals["heatmap_overlay_base64"]) > 20


def test_prediction_handles_no_face_and_trained_model() -> None:
    detector = load_face_detector()
    model = load_emotion_model(DEFAULT_MODEL_PATH) if DEFAULT_MODEL_PATH.is_file() else build_custom_cnn()

    blank_image = np.zeros((200, 200, 3), dtype=np.uint8)
    no_face_result = predict_emotions_from_array(
        image=blank_image,
        model=model,
        detector=detector,
        assume_cropped_face=False,
    )
    assert no_face_result["face_count"] == 0
    assert no_face_result["faces"] == []

    sample_file = next((DATA_DIR / "test" / "happy").glob("*.jpg"))
    sample_img = load_image_from_path(sample_file)
    cropped_result = predict_emotions_from_array(
        image=sample_img,
        model=model,
        detector=detector,
        assume_cropped_face=True,
    )
    assert cropped_result["face_count"] == 1
    face = cropped_result["faces"][0]
    assert face["predicted_emotion"] in EMOTION_LABELS
    assert pytest.approx(sum(face["probabilities"].values()), abs=1e-3) == 1.0

    # Multi-face Haar Cascade detection test using two real FER-2013 faces placed on a canvas
    face_a_path = DATA_DIR / "test" / "happy" / "PrivateTest_10077120.jpg"
    face_b_path = DATA_DIR / "test" / "happy" / "PrivateTest_10613684.jpg"
    face_a = cv2.resize(load_single_grayscale_image(face_a_path), (160, 160), interpolation=cv2.INTER_CUBIC)
    face_b = cv2.resize(load_single_grayscale_image(face_b_path), (160, 160), interpolation=cv2.INTER_CUBIC)
    group_canvas = np.full((260, 460), 180, dtype=np.uint8)
    group_canvas[50:210, 40:200] = face_a
    group_canvas[50:210, 260:420] = face_b

    multi_result = predict_emotions_from_array(
        image=group_canvas,
        model=model,
        detector=detector,
        assume_cropped_face=False,
    )
    assert multi_result["face_count"] == 2
    assert len(multi_result["faces"]) == 2
    assert multi_result["faces"][0]["bounding_box"]["x"] < multi_result["faces"][1]["bounding_box"]["x"]
