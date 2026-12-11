"""Model training and test evaluation analytics routes."""

from fastapi import APIRouter

from backend.schemas.prediction import AnalyticsResponse
from backend.services.emotion_service import emotion_service

router = APIRouter(prefix="/api", tags=["Analytics"])


@router.get("/analytics", response_model=AnalyticsResponse)
async def get_analytics() -> AnalyticsResponse:
    """Return real saved dataset summary, training history, and test evaluation metrics."""
    return AnalyticsResponse(**emotion_service.get_analytics())
