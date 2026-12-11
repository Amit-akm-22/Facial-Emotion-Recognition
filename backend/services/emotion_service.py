"""Singleton inference, Grad-CAM, and analytics service for FastAPI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.config import (
    ALLOWED_IMAGE_CONTENT_TYPES,
    CLASSIFICATION_REPORT_PATH,
    DATASET_SUMMARY_PATH,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    MODEL_PATH,
    PROJECT_ROOT,
    RESULTS_DIR,
    TRAINING_HISTORY_PATH,
)
from ml.config import EMOTION_LABELS, IMAGE_CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH, NUM_CLASSES

import cv2
from fastapi import HTTPException, status
import numpy as np
from tensorflow import keras

from ml.gradcam import (
    GRADCAM_EXPLANATION,
    find_last_conv_layer_name,
    generate_gradcam_visuals,
)
from ml.predict import (
    EXPRESSION_DISCLAIMER,
    _to_grayscale,
    decode_image_bytes,
    detect_faces,
    load_emotion_model,
    load_face_detector,
    predict_emotions_from_array,
    preprocess_face_crop,
)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


class EmotionRecognitionService:
    """Holds the loaded Keras model and OpenCV face detector once for the app lifetime."""

    def __init__(self) -> None:
        self.model: keras.Model | None = None
        self.detector: cv2.CascadeClassifier | None = None
        self.model_load_error: str | None = None
        self.detector_load_error: str | None = None

    def startup(self) -> None:
        """Load the trained CNN model and Haar Cascade detector on backend startup."""
        try:
            self.detector = load_face_detector()
            self.detector_load_error = None
        except Exception as exc:
            self.detector = None
            self.detector_load_error = str(exc)

        try:
            self.model = load_emotion_model(MODEL_PATH)
            self.model_load_error = None
        except Exception as exc:
            self.model = None
            self.model_load_error = str(exc)

    def shutdown(self) -> None:
        """Release model references on shutdown."""
        self.model = None
        self.detector = None

    def get_health(self) -> dict[str, Any]:
        model_loaded = self.model is not None
        detector_loaded = self.detector is not None
        status_str = "ok" if (model_loaded and detector_loaded) else "degraded"

        try:
            rel_model = str(MODEL_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/")
        except ValueError:
            rel_model = MODEL_PATH.name

        if model_loaded and detector_loaded:
            message = "Backend is running with model and face detector loaded."
        elif not detector_loaded:
            message = f"Face detector failed to load: {self.detector_load_error}"
        else:
            message = f"Backend is running, but model is not loaded: {self.model_load_error}"

        return {
            "status": status_str,
            "model_loaded": model_loaded,
            "face_detector_loaded": detector_loaded,
            "model_path": rel_model,
            "message": message,
        }

    def get_emotions(self) -> dict[str, Any]:
        return {
            "count": len(EMOTION_LABELS),
            "emotions": [
                {"index": idx, "name": label, "display_name": label.capitalize()}
                for idx, label in enumerate(EMOTION_LABELS)
            ],
            "disclaimer": EXPRESSION_DISCLAIMER,
        }

    def get_model_info(self) -> dict[str, Any]:
        training_history = _read_json_if_exists(TRAINING_HISTORY_PATH)
        classification_report = _read_json_if_exists(CLASSIFICATION_REPORT_PATH)

        last_conv = None
        total_params = None
        model_name = None
        if self.model is not None:
            model_name = self.model.name
            total_params = int(self.model.count_params())
            try:
                last_conv = find_last_conv_layer_name(self.model)
            except Exception:
                last_conv = None

        val_acc = None
        epochs_done = None
        arch = None
        if training_history:
            arch = training_history.get("architecture")
            epochs_done = training_history.get("epochs_completed")
            val_acc = (training_history.get("best_checkpoint_validation_metrics") or {}).get(
                "val_accuracy"
            )

        test_acc = None
        if classification_report:
            test_acc = (classification_report.get("test_metrics") or {}).get("accuracy")

        return {
            "model_loaded": self.model is not None,
            "model_name": model_name,
            "architecture": arch or ("custom_cnn" if self.model is not None else None),
            "input_shape": [IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS],
            "num_classes": NUM_CLASSES,
            "emotions": EMOTION_LABELS,
            "total_params": total_params,
            "last_conv_layer": last_conv,
            "training_epochs_completed": epochs_done,
            "best_validation_accuracy": val_acc,
            "test_accuracy": test_acc,
            "disclaimer": EXPRESSION_DISCLAIMER,
        }

    def _ensure_ready(self) -> tuple[keras.Model, cv2.CascadeClassifier]:
        if self.model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Emotion model is not loaded ({self.model_load_error or 'missing model file'}).",
            )
        if self.detector is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Face detector is not loaded ({self.detector_load_error or 'init error'}).",
            )
        return self.model, self.detector

    def validate_and_decode(self, content_type: str | None, image_bytes: bytes) -> np.ndarray:
        if content_type and content_type.lower() not in ALLOWED_IMAGE_CONTENT_TYPES:
            # Allow octet-stream only if actual bytes decode cleanly as a valid image.
            if content_type.lower() != "application/octet-stream":
                raise HTTPException(
                    status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    detail=f"Unsupported image format '{content_type}'. Use JPG, PNG, WEBP, or BMP.",
                )

        if not image_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded image file is empty.",
            )

        if len(image_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Image exceeds maximum allowed size of {MAX_UPLOAD_MB} MB.",
            )

        try:
            return decode_image_bytes(image_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    def predict(
        self,
        image: np.ndarray,
        assume_cropped_face: bool = False,
        include_visuals: bool = True,
        include_gradcam: bool = False,
    ) -> dict[str, Any]:
        model, detector = self._ensure_ready()
        result = predict_emotions_from_array(
            image=image,
            model=model,
            detector=detector,
            assume_cropped_face=assume_cropped_face,
            include_visuals=include_visuals,
        )

        if include_gradcam and result["face_count"] > 0:
            gray = _to_grayscale(image)
            for face_item in result["faces"]:
                box = face_item["bounding_box"]
                _, raw_crop = preprocess_face_crop(
                    gray,
                    (box["x"], box["y"], box["width"], box["height"]),
                )
                target_idx = EMOTION_LABELS.index(face_item["predicted_emotion"])
                face_item["gradcam"] = generate_gradcam_visuals(
                    model=model,
                    raw_face_uint8=raw_crop,
                    target_class_index=target_idx,
                )

        return result

    def explain_gradcam(
        self,
        image: np.ndarray,
        assume_cropped_face: bool = False,
        target_emotion: str | None = None,
    ) -> dict[str, Any]:
        model, detector = self._ensure_ready()
        target_idx: int | None = None
        if target_emotion:
            normalized = target_emotion.strip().lower()
            if normalized not in EMOTION_LABELS:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unknown emotion '{target_emotion}'. Supported: {EMOTION_LABELS}",
                )
            target_idx = EMOTION_LABELS.index(normalized)

        gray = _to_grayscale(image)
        img_h, img_w = gray.shape[:2]
        boxes = detect_faces(gray, detector, assume_cropped_face=assume_cropped_face)

        if not boxes:
            return {
                "face_count": 0,
                "image_size": {"width": int(img_w), "height": int(img_h)},
                "faces": [],
                "message": "No face detected for Grad-CAM explanation.",
                "explanation": GRADCAM_EXPLANATION,
                "disclaimer": EXPRESSION_DISCLAIMER,
            }

        batch = []
        raw_crops = []
        for box in boxes:
            norm_face, raw_crop = preprocess_face_crop(gray, box)
            batch.append(norm_face)
            raw_crops.append(raw_crop)

        predictions = model.predict(np.asarray(batch, dtype=np.float32), verbose=0)
        faces_out = []

        for idx, (box, probs, raw_crop) in enumerate(zip(boxes, predictions, raw_crops)):
            pred_idx = int(np.argmax(probs))
            chosen_idx = target_idx if target_idx is not None else pred_idx
            gradcam_info = generate_gradcam_visuals(
                model=model,
                raw_face_uint8=raw_crop,
                target_class_index=chosen_idx,
            )
            x, y, w, h = box
            faces_out.append(
                {
                    "face_index": idx,
                    "bounding_box": {"x": x, "y": y, "width": w, "height": h},
                    "predicted_emotion": EMOTION_LABELS[pred_idx],
                    "confidence": round(float(probs[pred_idx]), 6),
                    **gradcam_info,
                }
            )

        return {
            "face_count": len(faces_out),
            "image_size": {"width": int(img_w), "height": int(img_h)},
            "faces": faces_out,
            "message": f"Generated Grad-CAM attention visualization for {len(faces_out)} face(s).",
            "explanation": GRADCAM_EXPLANATION,
            "disclaimer": EXPRESSION_DISCLAIMER,
        }

    def get_analytics(self) -> dict[str, Any]:
        dataset_summary = _read_json_if_exists(DATASET_SUMMARY_PATH)
        training_history = _read_json_if_exists(TRAINING_HISTORY_PATH)
        classification_report = _read_json_if_exists(CLASSIFICATION_REPORT_PATH)

        candidate_artifacts = {
            "dataset_distribution": "graphs/dataset_distribution.png",
            "sample_images": "graphs/sample_images.png",
            "accuracy_curve": "graphs/accuracy_curve.png",
            "loss_curve": "graphs/loss_curve.png",
            "performance_over_epochs": "graphs/performance_over_epochs.png",
            "confusion_matrix": "confusion_matrix.png",
            "per_class_metrics": "graphs/per_class_metrics.png",
        }
        artifact_urls = {
            key: f"/api/artifacts/{rel_path}"
            for key, rel_path in candidate_artifacts.items()
            if (RESULTS_DIR / rel_path).is_file()
        }

        return {
            "dataset_summary_available": dataset_summary is not None,
            "training_history_available": training_history is not None,
            "classification_report_available": classification_report is not None,
            "dataset_summary": dataset_summary,
            "training_history": training_history,
            "classification_report": classification_report,
            "artifact_urls": artifact_urls,
        }


emotion_service = EmotionRecognitionService()
