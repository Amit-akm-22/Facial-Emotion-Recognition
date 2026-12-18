"""FastAPI backend endpoint integration tests."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from backend.main import app
from ml.config import DATA_DIR, DEFAULT_MODEL_PATH, EMOTION_LABELS


def _make_blank_png_bytes(width: int = 160, height: int = 160) -> bytes:
    img = Image.fromarray(np.full((height, width, 3), 128, dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_health_emotions_model_info_and_analytics() -> None:
    with TestClient(app) as client:
        health_res = client.get("/api/health")
        assert health_res.status_code == 200
        health = health_res.json()
        assert health["face_detector_loaded"] is True
        assert health["model_loaded"] is DEFAULT_MODEL_PATH.is_file()

        head_res = client.head("/api/health")
        assert head_res.status_code == (200 if DEFAULT_MODEL_PATH.is_file() else 503)

        ping_get = client.get("/api/ping")
        assert ping_get.status_code == 200
        assert ping_get.json() == {"status": "ok"}

        ping_head = client.head("/api/ping")
        assert ping_head.status_code == 200

        emo_res = client.get("/api/emotions")
        assert emo_res.status_code == 200
        emo_data = emo_res.json()
        assert emo_data["count"] == 7
        assert [e["name"] for e in emo_data["emotions"]] == EMOTION_LABELS

        info_res = client.get("/api/model-info")
        assert info_res.status_code == 200
        info = info_res.json()
        assert info["input_shape"] == [48, 48, 1]
        assert info["num_classes"] == 7

        analytics_res = client.get("/api/analytics")
        assert analytics_res.status_code == 200
        assert "artifact_urls" in analytics_res.json()


def test_predict_and_gradcam_validation_and_inference() -> None:
    with TestClient(app) as client:
        # Empty file validation
        empty_res = client.post(
            "/api/predict",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert empty_res.status_code == 400

        # Unsupported content type
        bad_type_res = client.post(
            "/api/predict",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_type_res.status_code == 415

        if not DEFAULT_MODEL_PATH.is_file():
            return

        # No-face blank image handled gracefully
        blank_res = client.post(
            "/api/predict",
            files={"file": ("blank.png", _make_blank_png_bytes(), "image/png")},
        )
        assert blank_res.status_code == 200
        assert blank_res.json()["face_count"] == 0

        # Real FER-2013 test sample with pre-cropped face mode
        sample_path: Path = next((DATA_DIR / "test" / "happy").glob("*.jpg"))
        sample_bytes = sample_path.read_bytes()

        pred_res = client.post(
            "/api/predict",
            files={"file": (sample_path.name, sample_bytes, "image/jpeg")},
            data={
                "assume_cropped_face": "true",
                "include_visuals": "true",
                "include_gradcam": "true",
            },
        )
        assert pred_res.status_code == 200
        pred = pred_res.json()
        assert pred["face_count"] == 1
        face = pred["faces"][0]
        assert face["predicted_emotion"] in EMOTION_LABELS
        assert len(face["probabilities"]) == 7
        assert face["gradcam"] is not None
        assert len(face["gradcam"]["heatmap_overlay_base64"]) > 20

        # Explicit Grad-CAM endpoint & error on invalid target_emotion
        gcam_res = client.post(
            "/api/gradcam",
            files={"file": (sample_path.name, sample_bytes, "image/jpeg")},
            data={"assume_cropped_face": "true", "target_emotion": "happy"},
        )
        assert gcam_res.status_code == 200
        assert gcam_res.json()["faces"][0]["target_emotion"] == "happy"

        bad_gcam = client.post(
            "/api/gradcam",
            files={"file": (sample_path.name, sample_bytes, "image/jpeg")},
            data={"assume_cropped_face": "true", "target_emotion": "confused"},
        )
        assert bad_gcam.status_code == 400
