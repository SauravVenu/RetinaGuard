"""Phase 7 Step 3A: Focused unit tests for hardened RetinaGuardPredictor.

Covers:
1. Single-pass deterministic OpenCV preprocessing per prediction.
2. Exact numerical equivalence between single-pass and reference eval transform.
3. Thread-safe concurrent Grad-CAM and standard inference on a shared model.
4. Exception-safe lock and Grad-CAM hook release.
5. Configuration-driven uncertainty threshold precedence (explicit > env > checkpoint > YAML > default).
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

import ml.inference.predictor as predictor_mod
import ml.training.transforms as transforms_mod
from ml.inference.predictor import RetinaGuardPredictor
from ml.training.model import ModelConfig, build_model, save_model_checkpoint


def _make_synthetic_fundus(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((300, 360, 3), dtype=np.uint8)
    cv2.circle(img, (180, 150), 120, (150 + int(rng.integers(-10, 10)), 90, 50), -1)
    cv2.circle(img, (145, 150), 20, (240, 220, 155), -1)
    cv2.line(img, (145, 150), (240, 110), (45, 15, 10), 2)
    cv2.line(img, (145, 150), (240, 190), (45, 15, 10), 2)
    return img


def _make_checkpoint(
    tmp_path: Path,
    name: str = "test_efficientnet_b0.pt",
    extra_metadata: dict | None = None,
) -> Path:
    ckpt_path = tmp_path / name
    model = build_model(ModelConfig(pretrained=False))
    save_model_checkpoint(
        model,
        ckpt_path,
        epoch=3,
        metrics={"macro_f1": 0.62},
        extra_metadata=extra_metadata or {},
    )
    return ckpt_path


def test_single_pass_preprocessing_and_numerical_equivalence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_path = _make_checkpoint(tmp_path)
    predictor = RetinaGuardPredictor(checkpoint_path=ckpt_path, device="cpu")
    img = _make_synthetic_fundus(seed=1)

    # Verify exact numerical equivalence between single-pass tensor path and full eval_transform.
    preprocessed = predictor.eval_transform.preprocess_rgb(img)
    tensor_single_pass = predictor._tensor_transform(preprocessed)
    tensor_reference = predictor.eval_transform(img)
    assert torch.allclose(tensor_single_pass, tensor_reference, atol=1e-7, rtol=0.0)
    assert torch.equal(tensor_single_pass, tensor_reference)

    # Count actual calls to preprocess_fundus_image during predict_rgb().
    call_count = 0
    orig_fn = transforms_mod.preprocess_fundus_image

    def _counting_preprocess(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(transforms_mod, "preprocess_fundus_image", _counting_preprocess)

    res_cam = predictor.predict_rgb(img, include_gradcam=True)
    assert call_count == 1
    assert res_cam["explainability"]["gradcam_overlay_data_uri"] is not None

    call_count = 0
    res_no_cam = predictor.predict_rgb(img, include_gradcam=False)
    assert call_count == 1
    assert res_no_cam["explainability"]["gradcam_overlay_data_uri"] is None


def test_thread_safe_concurrent_gradcam_and_no_hook_leakage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_path = _make_checkpoint(tmp_path)
    predictor = RetinaGuardPredictor(checkpoint_path=ckpt_path, device="cpu")
    images = [_make_synthetic_fundus(seed=i) for i in range(6)]

    # Track concurrent occupancy inside EfficientNetGradCAM.generate to prove mutual exclusion.
    active = 0
    max_active = 0
    counter_lock = threading.Lock()
    orig_generate = predictor_mod.EfficientNetGradCAM.generate

    def _guarded_generate(self, *args, **kwargs):
        nonlocal active, max_active
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.02)
            return orig_generate(self, *args, **kwargs)
        finally:
            with counter_lock:
                active -= 1

    monkeypatch.setattr(predictor_mod.EfficientNetGradCAM, "generate", _guarded_generate)

    def _worker(idx: int) -> dict:
        return predictor.predict_rgb(
            images[idx],
            include_gradcam=(idx % 2 == 0),
            target_class=(idx % 5) if (idx % 2 == 0) else None,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, range(len(images))))

    assert len(results) == len(images)
    assert max_active == 1

    for idx, res in enumerate(results):
        probs = [item["probability"] for item in res["probabilities"]]
        assert len(probs) == 5
        assert np.isclose(sum(probs), 1.0, atol=1e-4)
        if idx % 2 == 0:
            uri = res["explainability"]["gradcam_overlay_data_uri"]
            assert isinstance(uri, str) and uri.startswith("data:image/png;base64,")
            raw = base64.b64decode(uri.split(",", 1)[1])
            with Image.open(io.BytesIO(raw)) as im:
                assert im.size == (224, 224)
            assert res["explainability"]["target_class"] == idx % 5
        else:
            assert res["explainability"]["gradcam_overlay_data_uri"] is None

    # Confirm no PyTorch forward/backward hooks leaked onto the target layer.
    target_layer = predictor.model.get_gradcam_target_layer()
    assert len(target_layer._forward_hooks) == 0
    assert len(target_layer._backward_hooks) == 0


def test_exception_safe_lock_and_hook_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_path = _make_checkpoint(tmp_path)
    predictor = RetinaGuardPredictor(checkpoint_path=ckpt_path, device="cpu")
    img = _make_synthetic_fundus(seed=7)

    orig_generate = predictor_mod.EfficientNetGradCAM.generate

    def _failing_generate(self, *args, **kwargs):
        raise RuntimeError("Simulated Grad-CAM failure")

    monkeypatch.setattr(predictor_mod.EfficientNetGradCAM, "generate", _failing_generate)

    with pytest.raises(RuntimeError, match="Simulated Grad-CAM failure"):
        predictor.predict_rgb(img, include_gradcam=True)

    # Lock must be released even after an exception.
    acquired = predictor._inference_lock.acquire(blocking=False)
    assert acquired is True
    predictor._inference_lock.release()

    # Hooks must also have been detached cleanly.
    target_layer = predictor.model.get_gradcam_target_layer()
    assert len(target_layer._forward_hooks) == 0
    assert len(target_layer._backward_hooks) == 0

    # Subsequent prediction must succeed normally after recovery.
    monkeypatch.setattr(predictor_mod.EfficientNetGradCAM, "generate", orig_generate)
    res = predictor.predict_rgb(img, include_gradcam=True)
    assert 0 <= res["predicted_grade"] <= 4
    assert res["explainability"]["gradcam_overlay_data_uri"] is not None


def test_configuration_driven_uncertainty_threshold_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RETINAGUARD_LOW_CONFIDENCE_THRESHOLD", raising=False)
    monkeypatch.delenv("RETINAGUARD_HIGH_ENTROPY_THRESHOLD", raising=False)

    # 1. Default project YAML (configs/model_training.yaml -> 0.60, 1.05).
    ckpt_plain = _make_checkpoint(tmp_path, name="plain.pt")
    p_default = RetinaGuardPredictor(checkpoint_path=ckpt_plain, device="cpu")
    assert p_default.low_confidence_threshold == pytest.approx(0.60)
    assert p_default.high_entropy_threshold == pytest.approx(1.05)

    # 2. Custom YAML config values are loaded as source of truth.
    custom_yaml = tmp_path / "custom_model_training.yaml"
    custom_yaml.write_text(
        "inference:\n  low_confidence_threshold: 0.72\n  high_entropy_threshold: 0.95\n",
        encoding="utf-8",
    )
    p_yaml = RetinaGuardPredictor(
        checkpoint_path=ckpt_plain,
        model_config_path=custom_yaml,
        device="cpu",
    )
    assert p_yaml.low_confidence_threshold == pytest.approx(0.72)
    assert p_yaml.high_entropy_threshold == pytest.approx(0.95)

    # 3. Checkpoint metadata overrides YAML config.
    ckpt_meta = _make_checkpoint(
        tmp_path,
        name="with_meta.pt",
        extra_metadata={
            "inference": {
                "low_confidence_threshold": 0.68,
                "high_entropy_threshold": 1.12,
            }
        },
    )
    p_ckpt = RetinaGuardPredictor(
        checkpoint_path=ckpt_meta,
        model_config_path=custom_yaml,
        device="cpu",
    )
    assert p_ckpt.low_confidence_threshold == pytest.approx(0.68)
    assert p_ckpt.high_entropy_threshold == pytest.approx(1.12)

    # 4. Environment variables override checkpoint metadata and YAML.
    monkeypatch.setenv("RETINAGUARD_LOW_CONFIDENCE_THRESHOLD", "0.55")
    monkeypatch.setenv("RETINAGUARD_HIGH_ENTROPY_THRESHOLD", "1.20")
    p_env = RetinaGuardPredictor(
        checkpoint_path=ckpt_meta,
        model_config_path=custom_yaml,
        device="cpu",
    )
    assert p_env.low_confidence_threshold == pytest.approx(0.55)
    assert p_env.high_entropy_threshold == pytest.approx(1.20)

    # 5. Explicit constructor arguments have highest precedence.
    p_explicit = RetinaGuardPredictor(
        checkpoint_path=ckpt_meta,
        model_config_path=custom_yaml,
        low_confidence_threshold=0.81,
        high_entropy_threshold=0.88,
        device="cpu",
    )
    assert p_explicit.low_confidence_threshold == pytest.approx(0.81)
    assert p_explicit.high_entropy_threshold == pytest.approx(0.88)

    # 6. Invalid thresholds raise ValueError.
    with pytest.raises(ValueError, match="low_confidence_threshold"):
        RetinaGuardPredictor(
            checkpoint_path=ckpt_plain,
            low_confidence_threshold=1.5,
            device="cpu",
        )
    with pytest.raises(ValueError, match="high_entropy_threshold"):
        RetinaGuardPredictor(
            checkpoint_path=ckpt_plain,
            high_entropy_threshold=0.0,
            device="cpu",
        )



def test_decode_rejects_oversized_raster_before_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject decompression-heavy rasters using header dimensions before img.load()."""
    monkeypatch.setenv("RETINAGUARD_MAX_IMAGE_PIXELS", "1000000")
    predictor = RetinaGuardPredictor(
        checkpoint_path=_make_checkpoint(tmp_path),
        device="cpu",
    )

    class HeaderOnlyImage:
        size = (1200, 1200)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def load(self):
            raise AssertionError("oversized image must be rejected before raster decoding")

        def convert(self, *_args):
            raise AssertionError("oversized image must be rejected before conversion")

    monkeypatch.setattr(predictor_mod.Image, "open", lambda *_args, **_kwargs: HeaderOnlyImage())

    with pytest.raises(ValueError, match="maximum supported size"):
        predictor.decode_image_bytes(b"synthetic-image-header")


def test_predict_bytes_serializes_decode_and_full_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only one full-resolution bytes-to-result pipeline may be active per predictor."""
    predictor = RetinaGuardPredictor(
        checkpoint_path=_make_checkpoint(tmp_path),
        device="cpu",
    )
    image = _make_synthetic_fundus()
    active = 0
    max_active = 0
    counter_lock = threading.Lock()

    def _decode(_payload: bytes) -> np.ndarray:
        nonlocal active, max_active
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.02)
        return image

    def _predict_rgb(
        _image: np.ndarray,
        *,
        include_gradcam: bool = True,
        target_class: int | None = None,
    ) -> dict:
        nonlocal active
        time.sleep(0.02)
        with counter_lock:
            active -= 1
        return {"include_gradcam": include_gradcam, "target_class": target_class}

    monkeypatch.setattr(predictor, "decode_image_bytes", _decode)
    monkeypatch.setattr(predictor, "predict_rgb", _predict_rgb)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _idx: predictor.predict_bytes(b"image"), range(6)))

    assert len(results) == 6
    assert max_active == 1
    assert active == 0


def test_repeated_gradcam_predictions_leave_no_parameter_gradients_or_hooks(
    tmp_path: Path,
) -> None:
    """Repeated Grad-CAM predictions must not retain .grad buffers, hooks, or locks."""
    predictor = RetinaGuardPredictor(
        checkpoint_path=_make_checkpoint(tmp_path),
        device="cpu",
    )
    img = _make_synthetic_fundus(seed=11)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    for _ in range(5):
        res = predictor.predict_bytes(png_bytes, include_gradcam=True)
        assert 0 <= res["predicted_grade"] <= 4
        assert len(res["probabilities"]) == 5
        assert res["explainability"]["gradcam_overlay_data_uri"] is not None

    # All model parameter gradients must be cleared (None) and zero hooks attached.
    assert all(p.grad is None for p in predictor.model.parameters())
    target_layer = predictor.model.get_gradcam_target_layer()
    assert len(target_layer._forward_hooks) == 0
    assert len(target_layer._backward_hooks) == 0
    assert predictor._request_lock.acquire(blocking=False)
    predictor._request_lock.release()
    assert predictor._inference_lock.acquire(blocking=False)
    predictor._inference_lock.release()


def test_predict_endpoint_returns_503_when_inference_semaphore_is_busy(
    tmp_path: Path,
) -> None:
    """Waiting /predict requests must receive 503 + Retry-After when the permit is held."""
    import asyncio
    from fastapi.testclient import TestClient
    from backend.main import create_app

    db_url = f"sqlite:///{(tmp_path / 'busy_test.db').as_posix()}"
    app = create_app(
        checkpoint_path=str(tmp_path / "missing.pt"),
        allow_untrained_fallback=True,
        database_url=db_url,
        env="test",
        require_auth=False,
        storage_dir=str(tmp_path / "storage"),
    )
    buf = io.BytesIO()
    Image.fromarray(_make_synthetic_fundus(seed=3)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    with TestClient(app) as client:
        # Simulate a full semaphore and short wait timeout by replacing wait_for
        orig_wait_for = asyncio.wait_for

        async def _immediate_timeout(coro, timeout=None):
            coro.close()
            raise asyncio.TimeoutError()

        import backend.main as main_mod

        main_mod.asyncio.wait_for = _immediate_timeout
        try:
            busy = client.post(
                "/predict",
                files={"file": ("fundus.png", png_bytes, "image/png")},
            )
            assert busy.status_code == 503
            assert busy.headers.get("retry-after") == "5"
            assert "busy" in busy.json()["detail"].lower()
        finally:
            main_mod.asyncio.wait_for = orig_wait_for

        # After busy condition clears, /predict succeeds normally and releases the permit
        ok = client.post(
            "/predict",
            files={"file": ("fundus.png", png_bytes, "image/png")},
        )
        assert ok.status_code == 200
        assert not app.state.inference_semaphore.locked()

