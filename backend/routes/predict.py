"""Prediction and Grad-CAM explanation routes."""

from fastapi import APIRouter, File, Form, UploadFile

from backend.schemas.prediction import GradCAMResponse, PredictResponse
from backend.services.emotion_service import emotion_service

router = APIRouter(prefix="/api", tags=["Prediction"])


@router.post("/predict", response_model=PredictResponse)
async def predict_emotion(
    file: UploadFile = File(..., description="Facial image file (JPG, PNG, WEBP, BMP)."),
    assume_cropped_face: bool = Form(False),
    include_visuals: bool = Form(True),
    include_gradcam: bool = Form(False),
) -> PredictResponse:
    """Detect face(s) in an uploaded image and return predicted expression probabilities."""
    image_bytes = await file.read()
    image = emotion_service.validate_and_decode(file.content_type, image_bytes)
    result = emotion_service.predict(
        image=image,
        assume_cropped_face=assume_cropped_face,
        include_visuals=include_visuals,
        include_gradcam=include_gradcam,
    )
    return PredictResponse(**result)


@router.post("/gradcam", response_model=GradCAMResponse)
async def gradcam_explain(
    file: UploadFile = File(..., description="Facial image file for Grad-CAM visualization."),
    assume_cropped_face: bool = Form(False),
    target_emotion: str | None = Form(None),
) -> GradCAMResponse:
    """Generate Grad-CAM spatial attention heatmaps for detected face(s)."""
    image_bytes = await file.read()
    image = emotion_service.validate_and_decode(file.content_type, image_bytes)
    result = emotion_service.explain_gradcam(
        image=image,
        assume_cropped_face=assume_cropped_face,
        target_emotion=target_emotion,
    )
    return GradCAMResponse(**result)
