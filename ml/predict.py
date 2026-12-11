"""Image face detection and facial expression prediction module."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tensorflow import keras

from ml.config import (
    DEFAULT_MODEL_PATH,
    EMOTION_LABELS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
)

EXPRESSION_DISCLAIMER = (
    "Model predictions estimate visible facial expression pattern probabilities only "
    "and do not measure or prove a person's actual internal emotional or psychological state."
)


def load_face_detector() -> cv2.CascadeClassifier:
    """Load OpenCV's built-in frontal face Haar Cascade classifier."""
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not cascade_path.is_file():
        raise FileNotFoundError(f"OpenCV Haar Cascade file not found: {cascade_path}")
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Failed to initialize Haar Cascade from: {cascade_path}")
    return detector


def load_emotion_model(model_path: Path = DEFAULT_MODEL_PATH) -> keras.Model:
    """Load the trained Keras emotion recognition model from disk."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Train the model first."
        )
    return keras.models.load_model(model_path)


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into an OpenCV BGR or grayscale NumPy array."""
    if not image_bytes:
        raise ValueError("Uploaded image data is empty.")
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("Unable to decode image. Please provide a valid PNG, JPG, or WEBP file.")
    return image


def load_image_from_path(image_path: Path) -> np.ndarray:
    """Safely load an image from disk (supporting Windows paths)."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    raw_bytes = image_path.read_bytes()
    return decode_image_bytes(raw_bytes)


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR/BGRA/grayscale image to single-channel uint8 grayscale."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[:, :, 0]
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def detect_faces(
    gray_image: np.ndarray,
    detector: cv2.CascadeClassifier,
    assume_cropped_face: bool = False,
) -> list[tuple[int, int, int, int]]:
    """Detect faces in a grayscale image and return sorted (x, y, w, h) bounding boxes."""
    h_img, w_img = gray_image.shape[:2]

    if assume_cropped_face:
        return [(0, 0, int(w_img), int(h_img))]

    # Equalize lighting solely for Haar feature detection; keep raw intensities for CNN inference.
    equalized = cv2.equalizeHist(gray_image)
    min_dim = min(h_img, w_img)
    min_face_size = max(24, min(40, min_dim // 6)) if min_dim >= 48 else max(16, min_dim // 2)

    detected = detector.detectMultiScale(
        equalized,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_face_size, min_face_size),
    )

    if len(detected) == 0:
        return []

    boxes = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in detected]
    boxes.sort(key=lambda b: (b[0], b[1]))
    return boxes


def preprocess_face_crop(
    gray_image: np.ndarray,
    box: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Crop a face box, resize to 48x48, and normalize to [0, 1] for CNN input.

    Returns:
        (normalized_48x48x1, uint8_48x48_crop)
    """
    x, y, w, h = box
    img_h, img_w = gray_image.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_w, x + w)
    y2 = min(img_h, y + h)

    crop = gray_image[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("Detected face crop has zero area.")

    interp = cv2.INTER_AREA if (crop.shape[0] >= IMAGE_HEIGHT and crop.shape[1] >= IMAGE_WIDTH) else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=interp)
    normalized = resized.astype(np.float32) / 255.0
    return normalized[..., np.newaxis], resized


def _encode_png_base64(image_gray_or_bgr: np.ndarray, upscale_to: int | None = None) -> str:
    """Encode an OpenCV image array as a PNG base64 string for API/frontend display."""
    img = image_gray_or_bgr
    if upscale_to is not None:
        img = cv2.resize(img, (upscale_to, upscale_to), interpolation=cv2.INTER_NEAREST)
    success, buffer = cv2.imencode(".png", img)
    if not success:
        raise RuntimeError("Failed to encode image as PNG.")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def predict_emotions_from_array(
    image: np.ndarray,
    model: keras.Model,
    detector: cv2.CascadeClassifier,
    assume_cropped_face: bool = False,
    include_visuals: bool = True,
) -> dict[str, Any]:
    """Detect zero, one, or multiple faces in an image and predict expression probabilities."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    gray = _to_grayscale(image)
    img_h, img_w = gray.shape[:2]
    boxes = detect_faces(gray, detector, assume_cropped_face=assume_cropped_face)

    if not boxes:
        return {
            "face_count": 0,
            "image_size": {"width": int(img_w), "height": int(img_h)},
            "faces": [],
            "message": (
                "No face detected in the image. Ensure the face is front-facing, unobstructed, "
                "and clearly visible—or enable cropped-face mode for pre-aligned 48x48 images."
            ),
            "disclaimer": EXPRESSION_DISCLAIMER,
        }

    preprocessed_batch: list[np.ndarray] = []
    uint8_crops: list[np.ndarray] = []
    for box in boxes:
        norm_face, raw_crop = preprocess_face_crop(gray, box)
        preprocessed_batch.append(norm_face)
        uint8_crops.append(raw_crop)

    batch_array = np.asarray(preprocessed_batch, dtype=np.float32)
    predictions = model.predict(batch_array, verbose=0)

    annotated = image.copy() if image.ndim == 3 else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    faces_output: list[dict[str, Any]] = []

    for idx, (box, probs, raw_crop) in enumerate(zip(boxes, predictions, uint8_crops)):
        x, y, w, h = box
        prob_list = [float(p) for p in probs]
        top_idx = int(np.argmax(probs))
        top_emotion = EMOTION_LABELS[top_idx]
        confidence = float(probs[top_idx])

        scores_map = {
            emotion: round(prob, 6)
            for emotion, prob in zip(EMOTION_LABELS, prob_list)
        }

        if include_visuals:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (16, 185, 129), 2)
            label_text = f"#{idx + 1} {top_emotion.capitalize()} ({confidence * 100:.1f}%)"
            text_y = max(18, y - 8)
            cv2.putText(
                annotated,
                label_text,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (16, 185, 129),
                2,
                cv2.LINE_AA,
            )

        faces_output.append(
            {
                "face_index": idx,
                "bounding_box": {"x": x, "y": y, "width": w, "height": h},
                "predicted_emotion": top_emotion,
                "confidence": round(confidence, 6),
                "probabilities": scores_map,
                "face_crop_base64": _encode_png_base64(raw_crop, upscale_to=144) if include_visuals else None,
            }
        )

    return {
        "face_count": len(faces_output),
        "image_size": {"width": int(img_w), "height": int(img_h)},
        "faces": faces_output,
        "annotated_image_base64": _encode_png_base64(annotated) if include_visuals else None,
        "message": f"Detected {len(faces_output)} face(s) and computed expression probabilities.",
        "disclaimer": EXPRESSION_DISCLAIMER,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run facial expression prediction on an image.")
    parser.add_argument("image_path", type=Path, help="Path to an input image.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--assume-cropped-face",
        action="store_true",
        help="Treat the entire image as a pre-cropped face (useful for 48x48 FER images).",
    )
    args = parser.parse_args()

    model = load_emotion_model(args.model_path)
    detector = load_face_detector()
    image = load_image_from_path(args.image_path)

    result = predict_emotions_from_array(
        image=image,
        model=model,
        detector=detector,
        assume_cropped_face=args.assume_cropped_face,
        include_visuals=False,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
