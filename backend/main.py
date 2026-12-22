"""Phase 7: RetinaGuard FastAPI backend service.

Loads the frozen EfficientNet-B0 checkpoint once during application lifespan
(never re-loading per request), validates uploaded retinal fundus images,
executes consistent OpenCV preprocessing + non-blocking quality checks +
5-class prediction + uncertainty flagging + Grad-CAM overlay generation, and
returns a clean JSON payload with an educational research disclaimer.
"""

from __future__ import annotations

import asyncio

import base64
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
import uuid

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from sqlalchemy import select, text

from backend.auth import (
    get_app_env,
    get_cookie_samesite,
    get_current_doctor,
    is_cookie_secure,
    parse_bool_env,
    validate_runtime_security_config,
)
from backend.db import (
    create_db_engine,
    create_session_factory,
    ensure_default_hospital,
    get_db,
    init_db_schema,
)
from backend.model_bootstrap import ensure_verified_checkpoint
from backend.models import Doctor, Patient
from backend.routes.auth import router as auth_router
from backend.routes.patients import router as patients_router
from backend.routes.screenings import (
    create_screening_from_prediction,
    router as screenings_router,
    validate_eye_value,
)
from backend.schemas import HealthResponse, PredictionResponse, ReadinessResponse
from backend.security_middleware import (
    InMemoryRateLimiter,
    ProductionHardeningMiddleware,
    RateLimitRule,
    emit_json_log,
    resolve_rate_limit_enabled,
    resolve_rate_limit_rules,
    resolve_trust_proxy_headers,
)
from backend.storage import (
    DEFAULT_STORAGE_BUCKET,
    LocalPrivateStorageBackend,
    PrivateStorageBackend,
    StorageError,
    StorageObjectNotFoundError,
    StoragePathError,
    SupabaseStorageBackend,
    build_screening_object_path,
    create_storage_backend,
    extension_for_content_type,
)
from ml.inference.predictor import EDUCATIONAL_DISCLAIMER, RetinaGuardPredictor

ALLOWED_CONTENT_TYPES = frozenset(
    {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/bmp", "image/tiff"}
)
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB upload guard

DEFAULT_CHECKPOINT_CANDIDATES = (
    Path("artifacts/selected_model/final_efficientnet_b0.pt"),
    Path("artifacts/checkpoints/efficientnet_b0/best_checkpoint.pt"),
)


def _resolve_checkpoint_path(explicit: Optional[str] = None) -> Optional[Path]:
    raw = explicit or os.environ.get("RETINAGUARD_CHECKPOINT_PATH")
    if raw:
        return Path(raw)
    for cand in DEFAULT_CHECKPOINT_CANDIDATES:
        if cand.is_file():
            return cand
    return DEFAULT_CHECKPOINT_CANDIDATES[0]


def configure_cpu_runtime_threads() -> dict[str, Optional[int]]:
    """Apply optional PyTorch and OpenCV CPU thread caps from environment variables.

    Configured in Python in addition to OMP/MKL/OPENBLAS env vars because PyTorch
    and OpenCV may spawn internal thread pools unless explicitly bounded in-process.
    """
    applied: dict[str, Optional[int]] = {"torch_threads": None, "opencv_threads": None}

    raw_torch = (os.environ.get("RETINAGUARD_TORCH_NUM_THREADS") or "").strip()
    if raw_torch:
        try:
            torch_threads = int(raw_torch)
        except ValueError as exc:
            raise RuntimeError(
                f"Invalid integer for RETINAGUARD_TORCH_NUM_THREADS='{raw_torch}'."
            ) from exc
        if torch_threads < 1:
            raise RuntimeError("RETINAGUARD_TORCH_NUM_THREADS must be >= 1.")
        import torch

        torch.set_num_threads(torch_threads)
        applied["torch_threads"] = torch_threads

    raw_cv = (os.environ.get("RETINAGUARD_OPENCV_NUM_THREADS") or "").strip()
    if raw_cv:
        try:
            cv_threads = int(raw_cv)
        except ValueError as exc:
            raise RuntimeError(
                f"Invalid integer for RETINAGUARD_OPENCV_NUM_THREADS='{raw_cv}'."
            ) from exc
        if cv_threads < 0:
            raise RuntimeError("RETINAGUARD_OPENCV_NUM_THREADS must be >= 0.")
        import cv2

        cv2.setNumThreads(cv_threads)
        applied["opencv_threads"] = cv_threads

    return applied


def create_app(
    *,
    checkpoint_path: Optional[str] = None,
    checkpoint_sha256: Optional[str] = None,
    checkpoint_storage_client: Optional[PrivateStorageBackend] = None,
    allow_untrained_fallback: Optional[bool] = None,
    database_url: Optional[str] = None,
    jwt_secret: Optional[str] = None,
    require_auth: Optional[bool] = None,
    require_patient_for_predict: Optional[bool] = None,
    env: Optional[str] = None,
    cookie_secure: Optional[bool] = None,
    cookie_samesite: Optional[str] = None,
    rate_limit_enabled: Optional[bool] = None,
    rate_limit_overrides: Optional[dict[tuple[str, str], RateLimitRule]] = None,
    trust_proxy_headers: Optional[bool] = None,
    storage_backend: Optional[PrivateStorageBackend] = None,
    storage_dir: Optional[str] = None,
) -> FastAPI:
    """Construct the RetinaGuard FastAPI app with singleton model and database lifecycle."""
    fallback_flag = (
        allow_untrained_fallback
        if allow_untrained_fallback is not None
        else parse_bool_env("RETINAGUARD_ALLOW_DEMO_FALLBACK", default=False)
    )
    resolved_ckpt = _resolve_checkpoint_path(checkpoint_path)

    cors_origins_raw = os.environ.get(
        "RETINAGUARD_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    )
    cors_origins = [o.strip() for o in cors_origins_raw.split(",") if o.strip()]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resolved_env = get_app_env(env)
        resolved_require_auth = (
            require_auth
            if require_auth is not None
            else parse_bool_env("RETINAGUARD_REQUIRE_AUTH", default=True)
        )
        resolved_cookie_secure = (
            cookie_secure
            if cookie_secure is not None
            else is_cookie_secure(resolved_env)
        )
        resolved_cookie_samesite = get_cookie_samesite(cookie_samesite)
        resolved_rate_limit_enabled = resolve_rate_limit_enabled(
            resolved_env, explicit=rate_limit_enabled
        )
        resolved_trust_proxy = resolve_trust_proxy_headers(trust_proxy_headers)
        resolved_rate_limits = resolve_rate_limit_rules(rate_limit_overrides)
        validated_jwt_secret = validate_runtime_security_config(
            env=resolved_env,
            require_auth=resolved_require_auth,
            jwt_secret=jwt_secret,
            cookie_secure=resolved_cookie_secure,
            cors_origins=cors_origins,
            cookie_samesite=resolved_cookie_samesite,
        )

        db_engine = create_db_engine(database_url)
        session_factory = create_session_factory(db_engine)
        if resolved_env != "production":
            init_db_schema(db_engine)
            with session_factory() as init_session:
                ensure_default_hospital(init_session)

        app.state.env = resolved_env
        app.state.require_auth = resolved_require_auth
        app.state.require_patient_for_predict = (
            bool(require_patient_for_predict)
            if require_patient_for_predict is not None
            else (resolved_env == "production")
        )
        app.state.cookie_secure = resolved_cookie_secure
        app.state.cookie_samesite = resolved_cookie_samesite
        app.state.rate_limit_enabled = resolved_rate_limit_enabled
        app.state.rate_limiter = InMemoryRateLimiter(resolved_rate_limits)
        app.state.trust_proxy_headers = resolved_trust_proxy
        app.state.db_engine = db_engine
        app.state.db_session_factory = session_factory
        app.state.jwt_secret = validated_jwt_secret
        app.state.storage = (
            storage_backend
            if storage_backend is not None
            else create_storage_backend(
                env=resolved_env,
                signing_secret=validated_jwt_secret,
                local_root_dir=(Path(storage_dir) if storage_dir else None),
            )
        )
        effective_ckpt_path = resolved_ckpt
        should_bootstrap_checkpoint = (not fallback_flag) and (
            resolved_env == "production"
            or checkpoint_sha256 is not None
            or bool((os.environ.get("RETINAGUARD_CHECKPOINT_SHA256") or "").strip())
            or checkpoint_storage_client is not None
            or (resolved_ckpt is not None and not resolved_ckpt.is_file())
        )
        if should_bootstrap_checkpoint:
            configured_ckpt_bucket = (
                os.environ.get("RETINAGUARD_CHECKPOINT_STORAGE_BUCKET")
                or os.environ.get("SUPABASE_STORAGE_BUCKET")
                or DEFAULT_STORAGE_BUCKET
            ).strip()
            effective_ckpt_client = checkpoint_storage_client
            if (
                effective_ckpt_client is None
                and isinstance(app.state.storage, SupabaseStorageBackend)
                and app.state.storage.bucket == configured_ckpt_bucket
            ):
                effective_ckpt_client = app.state.storage
            effective_ckpt_path = ensure_verified_checkpoint(
                checkpoint_path=resolved_ckpt,
                expected_sha256=checkpoint_sha256,
                storage_client=effective_ckpt_client,
            )

        configure_cpu_runtime_threads()
        app.state.predictor = RetinaGuardPredictor(
            checkpoint_path=effective_ckpt_path,
            preprocessing_config_path=os.environ.get(
                "RETINAGUARD_PREPROCESSING_CONFIG", "configs/preprocessing.yaml"
            ),
            allow_untrained_fallback=fallback_flag,
        )
        # Keep the single-process CPU service to one in-flight screening request.
        # The permit is acquired before UploadFile.read() to avoid concurrent copies
        # of large image payloads and is held through artifact persistence.
        app.state.inference_semaphore = asyncio.Semaphore(1)
        try:
            yield
        finally:
            db_engine.dispose()

    app = FastAPI(
        title="RetinaGuard API",
        description=(
            "Explainable five-class Diabetic Retinopathy educational screening prototype. "
            "Not a clinically validated diagnostic system."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(ProductionHardeningMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Requested-With"],
    )

    @app.exception_handler(Exception)
    async def _sanitized_unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        emit_json_log(
            logging.ERROR,
            "unhandled_exception",
            method=request.method,
            path=request.url.path,
            status_code=500,
            error_type=type(exc).__name__,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred."},
        )

    app.include_router(auth_router)
    app.include_router(patients_router)
    app.include_router(screenings_router)

    @app.get("/health", response_model=HealthResponse)
    def health_check() -> HealthResponse:
        predictor: RetinaGuardPredictor = app.state.predictor
        is_prod = getattr(app.state, "env", "production") == "production"
        exposed_checkpoint_path = (
            None
            if is_prod
            else (str(predictor.checkpoint_path) if predictor.model_loaded_from_checkpoint else None)
        )
        return HealthResponse(
            status="ok",
            model_architecture=predictor.model.config.architecture,
            trained_checkpoint_loaded=predictor.model_loaded_from_checkpoint,
            device=str(predictor.device),
            checkpoint_path=exposed_checkpoint_path,
            disclaimer=EDUCATIONAL_DISCLAIMER,
        )

    def _ping_database() -> None:
        with app.state.db_engine.connect() as conn:
            conn.execute(text("SELECT 1"))

    @app.get("/health/ready", response_model=ReadinessResponse)
    async def readiness_check() -> Response:
        try:
            await run_in_threadpool(_ping_database)
        except Exception as exc:
            emit_json_log(
                logging.ERROR,
                "readiness_check_failed",
                path="/health/ready",
                status_code=503,
                error_type=type(exc).__name__,
            )
            return JSONResponse(
                status_code=503,
                content=ReadinessResponse(
                    status="unavailable",
                    database="unavailable",
                ).model_dump(),
            )
        return JSONResponse(
            status_code=200,
            content=ReadinessResponse(
                status="ready",
                database="connected",
            ).model_dump(),
        )

    @app.post("/predict", response_model=PredictionResponse)
    async def predict_fundus(
        request: Request,
        file: UploadFile = File(...),
        include_gradcam: bool = Query(default=True),
        target_class: Optional[int] = Query(default=None, ge=0, le=4),
        patient_id: Optional[str] = Query(default=None, max_length=36),
        eye: Optional[str] = Query(default=None, max_length=32),
        db=Depends(get_db),
    ) -> PredictionResponse:
        authenticated_doctor: Optional[Doctor] = None
        require_auth_enabled = bool(getattr(request.app.state, "require_auth", True))
        strict_patient_required = bool(getattr(request.app.state, "require_patient_for_predict", False))
        if require_auth_enabled or patient_id is not None:
            authenticated_doctor = get_current_doctor(request=request, db=db)

        if strict_patient_required and (patient_id is None or not patient_id.strip()):
            raise HTTPException(
                status_code=422,
                detail="A valid saved patient_id is required to perform a screening.",
            )

        if strict_patient_required:
            if eye is None or not eye.strip():
                raise HTTPException(
                    status_code=422,
                    detail="Eye must be explicitly selected (Right Eye (OD), Left Eye (OS), or Both / Unspecified).",
                )
            validated_eye = validate_eye_value(eye)
        else:
            effective_eye = eye if (eye is not None and eye.strip()) else "Right Eye (OD)"
            validated_eye = validate_eye_value(effective_eye) if patient_id is not None else effective_eye

        linked_patient: Optional[Patient] = None
        if patient_id is not None:
            assert authenticated_doctor is not None
            cleaned_patient_id = patient_id.strip()
            linked_patient = db.execute(
                select(Patient).where(
                    Patient.id == cleaned_patient_id,
                    Patient.hospital_id == authenticated_doctor.hospital_id,
                )
            ).scalar_one_or_none()
            if linked_patient is None:
                raise HTTPException(
                    status_code=404,
                    detail="Patient not found in your hospital.",
                )
            if strict_patient_required and (
                not (linked_patient.full_name or "").strip()
                or not (linked_patient.hospital_patient_id or "").strip()
                or linked_patient.age is None
                or not (1 <= int(linked_patient.age) <= 120)
                or not (linked_patient.sex or "").strip()
            ):
                raise HTTPException(
                    status_code=422,
                    detail="Patient record is missing mandatory details (name, hospital ID, age 1-120, and sex).",
                )

        if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file type '{file.content_type}'. "
                    "Upload a PNG, JPEG, WebP, BMP, or TIFF retinal fundus image."
                ),
            )

        inference_semaphore: asyncio.Semaphore = request.app.state.inference_semaphore
        try:
            await asyncio.wait_for(inference_semaphore.acquire(), timeout=30.0)
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=503,
                detail="The screening service is busy. Please retry shortly.",
                headers={"Retry-After": "5"},
            ) from exc

        try:
            payload = await file.read()
            if not payload:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
            if len(payload) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded file exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
                )

            predictor: RetinaGuardPredictor = app.state.predictor
            try:
                result = await run_in_threadpool(
                    predictor.predict_bytes,
                    payload,
                    include_gradcam=include_gradcam,
                    target_class=target_class,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(
                    status_code=500, detail="Inference failed unexpectedly."
                ) from exc

            if linked_patient is not None and authenticated_doctor is not None:
                storage: PrivateStorageBackend = app.state.storage
                screening_id = str(uuid.uuid4())
                uploaded_paths: list[str] = []
                original_ref: Optional[str] = None
                gradcam_ref: Optional[str] = None

                try:
                    orig_ext = extension_for_content_type(file.content_type)
                    original_ref = build_screening_object_path(
                        hospital_id=authenticated_doctor.hospital_id,
                        patient_id=linked_patient.id,
                        screening_id=screening_id,
                        artifact_kind="original",
                        extension=orig_ext,
                    )
                    storage.upload_bytes(
                        original_ref,
                        payload,
                        (file.content_type or "image/png"),
                    )
                    uploaded_paths.append(original_ref)

                    explainability = result.get("explainability") or {}
                    gradcam_uri = explainability.get("gradcam_overlay_data_uri")
                    if isinstance(gradcam_uri, str) and "," in gradcam_uri:
                        gradcam_bytes = base64.b64decode(gradcam_uri.split(",", 1)[1])
                        gradcam_ref = build_screening_object_path(
                            hospital_id=authenticated_doctor.hospital_id,
                            patient_id=linked_patient.id,
                            screening_id=screening_id,
                            artifact_kind="gradcam",
                            extension="png",
                        )
                        storage.upload_bytes(gradcam_ref, gradcam_bytes, "image/png")
                        uploaded_paths.append(gradcam_ref)
                except Exception as exc:
                    storage.cleanup_uploaded_objects(uploaded_paths)
                    raise HTTPException(
                        status_code=500,
                        detail="Failed to store screening artifacts.",
                    ) from exc

                try:
                    saved_record = create_screening_from_prediction(
                        db,
                        doctor=authenticated_doctor,
                        patient=linked_patient,
                        prediction_result=result,
                        eye=validated_eye,
                        original_filename=file.filename,
                        screening_id=screening_id,
                        original_image_storage_ref=original_ref,
                        gradcam_storage_ref=gradcam_ref,
                    )
                except Exception as exc:
                    db.rollback()
                    storage.cleanup_uploaded_objects(uploaded_paths)
                    raise HTTPException(
                        status_code=500,
                        detail="Failed to persist screening record.",
                    ) from exc
                result = {
                    **result,
                    "screening_record_id": saved_record.id,
                    "screening_reference_id": saved_record.reference_id,
                }

            return PredictionResponse(**result)
        finally:
            inference_semaphore.release()

    @app.get("/storage/signed")
    def serve_local_signed_artifact(
        token: str = Query(..., min_length=10, max_length=2048),
    ) -> Response:
        """Serve short-lived HMAC-signed private objects when using local storage backend."""
        storage = getattr(app.state, "storage", None)
        if not isinstance(storage, LocalPrivateStorageBackend):
            raise HTTPException(status_code=404, detail="Signed endpoint unavailable.")
        try:
            object_path = storage.verify_signed_token(token)
            data, content_type = storage.download_bytes(object_path)
        except StoragePathError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except StorageObjectNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Stored artifact not found.") from exc
        except StorageError as exc:
            raise HTTPException(status_code=500, detail="Failed to read stored artifact.") from exc
        return Response(
            content=data,
            media_type=content_type,
            headers={"Cache-Control": "private, no-store"},
        )

    return app


app = create_app()
