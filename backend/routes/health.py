"""Health, emotions metadata, and model info routes."""

from fastapi import APIRouter

from backend.schemas.prediction import EmotionsResponse, HealthResponse, ModelInfoResponse
from backend.services.emotion_service import emotion_service

router = APIRouter(prefix="/api", tags=["System"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Verify backend availability and whether the trained model and face detector are loaded."""
    return HealthResponse(**emotion_service.get_health())


@router.get("/emotions", response_model=EmotionsResponse)
async def list_emotions() -> EmotionsResponse:
    """Return the seven supported facial expression categories."""
    return EmotionsResponse(**emotion_service.get_emotions())


@router.get("/model-info", response_model=ModelInfoResponse)
async def model_info() -> ModelInfoResponse:
    """Return model architecture metadata, input shape, and evaluation summary if available."""
    return ModelInfoResponse(**emotion_service.get_model_info())
