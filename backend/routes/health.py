"""Health, emotions metadata, and model info routes."""

from fastapi import APIRouter, Response

from backend.schemas.prediction import EmotionsResponse, HealthResponse, ModelInfoResponse
from backend.services.emotion_service import emotion_service

router = APIRouter(prefix="/api", tags=["System"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Verify backend availability and whether the trained model and face detector are loaded."""
    return HealthResponse(**emotion_service.get_health())


@router.head("/health", include_in_schema=False)
async def health_check_head() -> Response:
    """Lightweight HEAD probe for uptime monitors (e.g. UptimeRobot / Render checks)."""
    health = emotion_service.get_health()
    status_code = 200 if health.get("model_loaded") and health.get("face_detector_loaded") else 503
    return Response(status_code=status_code)


@router.api_route("/ping", methods=["GET", "HEAD"])
async def ping() -> dict[str, str]:
    """Ultra-lightweight keep-alive endpoint to keep the backend responsive."""
    return {"status": "ok"}


@router.get("/emotions", response_model=EmotionsResponse)
async def list_emotions() -> EmotionsResponse:
    """Return the seven supported facial expression categories."""
    return EmotionsResponse(**emotion_service.get_emotions())


@router.get("/model-info", response_model=ModelInfoResponse)
async def model_info() -> ModelInfoResponse:
    """Return model architecture metadata, input shape, and evaluation summary if available."""
    return ModelInfoResponse(**emotion_service.get_model_info())
