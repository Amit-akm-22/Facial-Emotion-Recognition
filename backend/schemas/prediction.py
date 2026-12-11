"""Pydantic response schemas for the Facial Emotion Recognition API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., description="API service status ('ok' or 'degraded').")
    model_loaded: bool
    face_detector_loaded: bool
    model_path: str
    message: str


class EmotionCategory(BaseModel):
    index: int
    name: str
    display_name: str


class EmotionsResponse(BaseModel):
    count: int
    emotions: list[EmotionCategory]
    disclaimer: str


class ModelInfoResponse(BaseModel):
    model_loaded: bool
    model_name: str | None = None
    architecture: str | None = None
    input_shape: list[int]
    num_classes: int
    emotions: list[str]
    total_params: int | None = None
    last_conv_layer: str | None = None
    training_epochs_completed: int | None = None
    best_validation_accuracy: float | None = None
    test_accuracy: float | None = None
    disclaimer: str


class ImageSize(BaseModel):
    width: int
    height: int


class BoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class GradCAMSummary(BaseModel):
    target_emotion: str
    target_probability: float
    target_layer: str
    original_face_base64: str
    heatmap_overlay_base64: str
    side_by_side_base64: str
    explanation: str


class FacePrediction(BaseModel):
    face_index: int
    bounding_box: BoundingBox
    predicted_emotion: str
    confidence: float
    probabilities: dict[str, float]
    face_crop_base64: str | None = None
    gradcam: GradCAMSummary | None = None


class PredictResponse(BaseModel):
    face_count: int
    image_size: ImageSize
    faces: list[FacePrediction]
    annotated_image_base64: str | None = None
    message: str
    disclaimer: str


class GradCAMFaceResult(BaseModel):
    face_index: int
    bounding_box: BoundingBox
    predicted_emotion: str
    confidence: float
    target_emotion: str
    target_probability: float
    target_layer: str
    original_face_base64: str
    heatmap_overlay_base64: str
    side_by_side_base64: str
    explanation: str


class GradCAMResponse(BaseModel):
    face_count: int
    image_size: ImageSize
    faces: list[GradCAMFaceResult]
    message: str
    explanation: str
    disclaimer: str


class AnalyticsResponse(BaseModel):
    dataset_summary_available: bool
    training_history_available: bool
    classification_report_available: bool
    dataset_summary: dict[str, Any] | None = None
    training_history: dict[str, Any] | None = None
    classification_report: dict[str, Any] | None = None
    artifact_urls: dict[str, str]
