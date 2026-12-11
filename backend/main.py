"""FastAPI application entry point for Facial Emotion Recognition."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.config import APP_HOST, APP_PORT, CORS_ORIGINS, RESULTS_DIR
from backend.routes import analytics, health, predict
from backend.services.emotion_service import emotion_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load model and face detector once at startup and clean up on shutdown."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    emotion_service.startup()
    yield
    emotion_service.shutdown()


app = FastAPI(
    title="Facial Emotion Recognition API",
    description=(
        "Deep Learning CNN + OpenCV backend for facial expression classification and "
        "Grad-CAM spatial attention visualization."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(predict.router)
app.include_router(analytics.router)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/api/artifacts", StaticFiles(directory=str(RESULTS_DIR)), name="artifacts")


@app.get("/")
async def root() -> dict[str, str]:
    """Basic root endpoint redirecting users to API health and docs."""
    return {
        "service": "Facial Emotion Recognition API",
        "health": "/api/health",
        "docs": "/docs",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host=APP_HOST, port=APP_PORT)
