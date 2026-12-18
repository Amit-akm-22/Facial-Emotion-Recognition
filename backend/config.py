"""Backend configuration resolved dynamically from project root and environment."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from ml.config import (
    CLASSIFICATION_REPORT_PATH,
    DATASET_SUMMARY_PATH,
    DEFAULT_MODEL_PATH,
    GRAPHS_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    TRAINING_HISTORY_PATH,
)

load_dotenv(PROJECT_ROOT / ".env")

APP_HOST: str = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT: int = int(os.getenv("APP_PORT", "8001"))
KEEP_ALIVE_URL: str = (
    os.getenv("KEEP_ALIVE_URL") or os.getenv("RENDER_EXTERNAL_URL") or ""
).strip().rstrip("/")
KEEP_ALIVE_INTERVAL_SECONDS: int = max(
    60, int(os.getenv("KEEP_ALIVE_INTERVAL_SECONDS", "600"))
)
MODEL_PATH: Path = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
MAX_UPLOAD_MB: int = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES: int = MAX_UPLOAD_MB * 1024 * 1024

_DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
CORS_ORIGINS: list[str] = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", _DEFAULT_ORIGINS).split(",")
    if origin.strip()
]

ALLOWED_IMAGE_CONTENT_TYPES: set[str] = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
}

__all__ = [
    "APP_HOST",
    "APP_PORT",
    "KEEP_ALIVE_URL",
    "KEEP_ALIVE_INTERVAL_SECONDS",
    "PROJECT_ROOT",
    "MODEL_PATH",
    "RESULTS_DIR",
    "GRAPHS_DIR",
    "DATASET_SUMMARY_PATH",
    "TRAINING_HISTORY_PATH",
    "CLASSIFICATION_REPORT_PATH",
    "MAX_UPLOAD_MB",
    "MAX_UPLOAD_BYTES",
    "CORS_ORIGINS",
    "ALLOWED_IMAGE_CONTENT_TYPES",
]
