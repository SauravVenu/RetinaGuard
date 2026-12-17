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

    app = create_app(
        checkpoint_path=str(ckpt_path),
        allow_untrained_fallback=False,
        database_url=f"sqlite:///{(tmp_path / 'phase7_test.db').as_posix()}",
        env="test",
        require_auth=False,
    )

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


def test_predict_offloads_to_threadpool_preserves_singleton_and_handles_errors(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import threading

    import backend.main as backend_main

    ckpt_path = tmp_path / "final_efficientnet_b0.pt"
    model = build_model(ModelConfig(pretrained=False))
    save_model_checkpoint(model, ckpt_path, epoch=2, metrics={"macro_f1": 0.61})

    threadpool_calls: list[tuple[int, int]] = []
    orig_run_in_threadpool = backend_main.run_in_threadpool

    async def _spy_run_in_threadpool(func, *args, **kwargs):
        loop_thread_id = threading.get_ident()
        worker_thread_holder: list[int] = []

        def _wrapped(*w_args, **w_kwargs):
            worker_thread_holder.append(threading.get_ident())
            return func(*w_args, **w_kwargs)

        out = await orig_run_in_threadpool(_wrapped, *args, **kwargs)
        threadpool_calls.append((loop_thread_id, worker_thread_holder[0]))
        return out

    monkeypatch.setattr(backend_main, "run_in_threadpool", _spy_run_in_threadpool)

    app = create_app(
        checkpoint_path=str(ckpt_path),
        allow_untrained_fallback=False,
        database_url=f"sqlite:///{(tmp_path / 'phase7_test.db').as_posix()}",
        env="test",
        require_auth=False,
    )
    valid_png = _make_fundus_png_bytes(blur=False)

    expected_frontend_keys = {
        "predicted_grade",
        "predicted_label",
        "interpretation",
        "confidence",
        "probabilities",
        "uncertainty",
        "quality",
        "explainability",
        "model_info",
        "disclaimer",
    }

    with TestClient(app) as client:
        singleton_id = id(app.state.predictor)

        # 1. Prediction executes via run_in_threadpool off the event loop thread.
        r1 = client.post(
            "/predict",
            params={"include_gradcam": "true", "target_class": "2"},
            files={"file": ("fundus1.png", valid_png, "image/png")},
        )
        assert r1.status_code == 200
        b1 = r1.json()
        assert expected_frontend_keys.issubset(b1.keys())
        assert b1["explainability"]["target_class"] == 2
        assert b1["explainability"]["gradcam_overlay_data_uri"] is not None
        assert len(threadpool_calls) == 1
        assert threadpool_calls[0][0] != threadpool_calls[0][1]

        # 2. Second request with include_gradcam=false reuses the exact same singleton predictor.
        r2 = client.post(
            "/predict",
            params={"include_gradcam": "false"},
            files={"file": ("fundus2.png", valid_png, "image/png")},
        )
        assert r2.status_code == 200
        b2 = r2.json()
        assert expected_frontend_keys.issubset(b2.keys())
        assert b2["explainability"]["gradcam_overlay_data_uri"] is None
        assert id(app.state.predictor) == singleton_id
        assert len(threadpool_calls) == 2

        # 3. Validation guards: out-of-range target_class (422) and oversized upload (413).
        r_bad_cls = client.post(
            "/predict",
            params={"target_class": "5"},
            files={"file": ("fundus.png", valid_png, "image/png")},
        )
        assert r_bad_cls.status_code == 422

        oversized = b"\x00" * (backend_main.MAX_UPLOAD_BYTES + 1)
        r_big = client.post(
            "/predict",
            files={"file": ("huge.png", oversized, "image/png")},
        )
        assert r_big.status_code == 413

        # 4. Unexpected inference exception returns 500 and leaves singleton predictor usable.
        orig_predict_bytes = app.state.predictor.predict_bytes

        def _boom(*args, **kwargs):
            raise RuntimeError("Simulated inference crash")

        monkeypatch.setattr(app.state.predictor, "predict_bytes", _boom)
        r_err = client.post(
            "/predict",
            files={"file": ("fundus_err.png", valid_png, "image/png")},
        )
        assert r_err.status_code == 500
        assert "Inference failed unexpectedly" in r_err.json()["detail"]

        # Restore and confirm subsequent request succeeds cleanly on the same singleton.
        monkeypatch.setattr(app.state.predictor, "predict_bytes", orig_predict_bytes)
        r_recover = client.post(
            "/predict",
            files={"file": ("fundus_ok.png", valid_png, "image/png")},
        )
        assert r_recover.status_code == 200
        assert id(app.state.predictor) == singleton_id


def test_concurrent_http_requests_preserve_gradcam_isolation_and_class_ordering(
    tmp_path: Path,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    ckpt_path = tmp_path / "final_efficientnet_b0.pt"
    model = build_model(ModelConfig(pretrained=False))
    save_model_checkpoint(model, ckpt_path, epoch=4, metrics={"macro_f1": 0.64})

    app = create_app(
        checkpoint_path=str(ckpt_path),
        allow_untrained_fallback=False,
        database_url=f"sqlite:///{(tmp_path / 'phase7_test.db').as_posix()}",
        env="test",
        require_auth=False,
    )
    valid_png = _make_fundus_png_bytes(blur=False)
    blurry_png = _make_fundus_png_bytes(blur=True)

    expected_labels = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]

    with TestClient(app) as client:
        # Also verify negative target_class is rejected with 422.
        r_neg = client.post(
            "/predict",
            params={"target_class": "-1"},
            files={"file": ("fundus.png", valid_png, "image/png")},
        )
        assert r_neg.status_code == 422

        singleton_id = id(app.state.predictor)

        def _send_request(idx: int) -> tuple[int, dict]:
            if idx == 5:
                resp = client.get("/health")
                return resp.status_code, resp.json()
            use_cam = idx % 2 == 0
            payload = valid_png if idx % 2 == 0 else blurry_png
            params = {"include_gradcam": str(use_cam).lower()}
            if use_cam:
                params["target_class"] = str(idx % 5)
            resp = client.post(
                "/predict",
                params=params,
                files={"file": (f"fundus_{idx}.png", payload, "image/png")},
            )
            return resp.status_code, resp.json()

        with ThreadPoolExecutor(max_workers=4) as pool:
            outcomes = list(pool.map(_send_request, range(6)))

        for idx, (status_code, body) in enumerate(outcomes):
            assert status_code == 200
            if idx == 5:
                assert body["status"] == "ok"
                continue
            grades = [p["grade"] for p in body["probabilities"]]
            labels = [p["label"] for p in body["probabilities"]]
            probs = [p["probability"] for p in body["probabilities"]]
            assert grades == [0, 1, 2, 3, 4]
            assert labels == expected_labels
            assert np.isclose(sum(probs), 1.0, atol=1e-4)
            if idx % 2 == 0:
                uri = body["explainability"]["gradcam_overlay_data_uri"]
                assert isinstance(uri, str) and uri.startswith("data:image/png;base64,")
                assert body["explainability"]["target_class"] == idx % 5
            else:
                assert body["explainability"]["gradcam_overlay_data_uri"] is None

        assert id(app.state.predictor) == singleton_id
        target_layer = app.state.predictor.model.get_gradcam_target_layer()
        assert len(target_layer._forward_hooks) == 0
        assert len(target_layer._backward_hooks) == 0
