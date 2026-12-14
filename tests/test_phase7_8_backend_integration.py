"""Phase 7 & 8 integration tests: FastAPI health, valid/invalid uploads, probs, Grad-CAM."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import create_app
from ml.training.model import ModelConfig, build_model, save_model_checkpoint


def _make_fundus_png_bytes(blur: bool = False) -> bytes:
    img = np.zeros((320, 380, 3), dtype=np.uint8)
    cv2.circle(img, (190, 160), 130, (155, 92, 48), -1)
    cv2.circle(img, (150, 160), 22, (240, 222, 155), -1)
    for angle in (-40, -15, 15, 40):
        rad = np.deg2rad(angle)
        x2 = int(190 + np.cos(rad) * 110)
        y2 = int(160 + np.sin(rad) * 110)
        cv2.line(img, (150, 160), (x2, y2), (45, 15, 10), 2)
    if blur:
        img = cv2.GaussianBlur(img, (29, 29), 0)
    buf = io.BytesIO()
    Image.fromarray(img, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_fastapi_end_to_end_health_prediction_gradcam_and_invalid_rejections(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "final_efficientnet_b0.pt"
    model = build_model(ModelConfig(pretrained=False))
    save_model_checkpoint(model, ckpt_path, epoch=5, metrics={"macro_f1": 0.65})

    app = create_app(checkpoint_path=str(ckpt_path), allow_untrained_fallback=False)

    with TestClient(app) as client:
        # 1. Health check
        health = client.get("/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["model_architecture"] == "efficientnet_b0"
        assert h_data["trained_checkpoint_loaded"] is True
        assert "not a clinically validated" in h_data["disclaimer"].lower()

        # 2. Valid fundus image upload -> 5-class probabilities + Grad-CAM overlay
        valid_png = _make_fundus_png_bytes(blur=False)
        resp = client.post(
            "/predict",
            files={"file": ("fundus.png", valid_png, "image/png")},
        )
        assert resp.status_code == 200
        body = resp.json()

        assert 0 <= body["predicted_grade"] <= 4
        assert len(body["probabilities"]) == 5
        probs = [item["probability"] for item in body["probabilities"]]
        assert all(np.isfinite(p) and 0.0 <= p <= 1.0 for p in probs)
        assert np.isclose(sum(probs), 1.0, atol=1e-4)
        assert body["quality"]["allow_grading"] is True
        assert isinstance(body["uncertainty"]["is_uncertain"], bool)

        # Verify Grad-CAM overlay is a valid decodable PNG data URI
        uri = body["explainability"]["gradcam_overlay_data_uri"]
        assert isinstance(uri, str) and uri.startswith("data:image/png;base64,")
        decoded = base64.b64decode(uri.split(",", 1)[1])
        with Image.open(io.BytesIO(decoded)) as overlay_img:
            assert overlay_img.size == (224, 224)

        # 3. Blurry image -> non-blocking warning emitted, prediction still succeeds
        blurry_png = _make_fundus_png_bytes(blur=True)
        resp_blur = client.post(
            "/predict",
            files={"file": ("blurry.png", blurry_png, "image/png")},
        )
        assert resp_blur.status_code == 200
        blur_body = resp_blur.json()
        assert blur_body["quality"]["allow_grading"] is True
        assert "BLURRY_IMAGE" in {w["code"] for w in blur_body["quality"]["warnings"]}

        # 4. Invalid file type rejected with 400
        resp_txt = client.post(
            "/predict",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        assert resp_txt.status_code == 400

        # 5. Corrupted image bytes rejected with 400
        resp_corrupt = client.post(
            "/predict",
            files={"file": ("broken.png", b"not-a-valid-png", "image/png")},
        )
        assert resp_corrupt.status_code == 400

        # 6. Empty file rejected with 400
        resp_empty = client.post(
            "/predict",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert resp_empty.status_code == 400
