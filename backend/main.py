"""FastAPI application entry point for Facial Emotion Recognition."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
import logging
import urllib.request

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.config import (
    APP_HOST,
    APP_PORT,
    CORS_ORIGINS,
    KEEP_ALIVE_INTERVAL_SECONDS,
    KEEP_ALIVE_URL,
    RESULTS_DIR,
)
from backend.routes import analytics, health, predict
from backend.services.emotion_service import emotion_service

logger = logging.getLogger(__name__)


def _ping_external_health(health_url: str) -> int:
    """Execute a synchronous HTTP GET to the public health URL."""
    req = urllib.request.Request(
        health_url,
        headers={"User-Agent": "FER-KeepAlive/1.0"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return int(resp.status)


async def _keep_alive_loop(base_url: str, interval_seconds: int) -> None:
    """Periodically call /api/health on the external URL while the server is running."""
    health_url = f"{base_url}/api/health"
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            status_code = await asyncio.to_thread(_ping_external_health, health_url)
            logger.info("Keep-alive ping to %s returned HTTP %s", health_url, status_code)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Keep-alive ping to %s failed: %s", health_url, exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load model and face detector once at startup and clean up on shutdown."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    emotion_service.startup()

    keep_alive_task: asyncio.Task[None] | None = None
    if KEEP_ALIVE_URL:
        keep_alive_task = asyncio.create_task(
            _keep_alive_loop(KEEP_ALIVE_URL, KEEP_ALIVE_INTERVAL_SECONDS)
        )

    try:
        yield
    finally:
        if keep_alive_task is not None:
            keep_alive_task.cancel()
            with suppress(asyncio.CancelledError):
                await keep_alive_task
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
