"""Phase 7: RetinaGuard FastAPI backend service.

Loads the frozen EfficientNet-B0 checkpoint once during application lifespan
(never re-loading per request), validates uploaded retinal fundus images,
executes consistent OpenCV preprocessing + non-blocking quality checks +
5-class prediction + uncertainty flagging + Grad-CAM overlay generation, and
returns a clean JSON payload with an educational research disclaimer.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from sqlalchemy import select

from backend.auth import (
    get_app_env,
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
from backend.models import Doctor, Patient
from backend.routes.auth import router as auth_router
from backend.routes.patients import router as patients_router
from backend.routes.screenings import (
    create_screening_from_prediction,
    router as screenings_router,
    validate_eye_value,
)
from backend.schemas import HealthResponse, PredictionResponse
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


def create_app(
    *,
    checkpoint_path: Optional[str] = None,
    allow_untrained_fallback: Optional[bool] = None,
    database_url: Optional[str] = None,
    jwt_secret: Optional[str] = None,
    require_auth: Optional[bool] = None,
    env: Optional[str] = None,
    cookie_secure: Optional[bool] = None,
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
        validated_jwt_secret = validate_runtime_security_config(
            env=resolved_env,
            require_auth=resolved_require_auth,
            jwt_secret=jwt_secret,
            cookie_secure=resolved_cookie_secure,
            cors_origins=cors_origins,
        )

        db_engine = create_db_engine(database_url)
        init_db_schema(db_engine)
        session_factory = create_session_factory(db_engine)
        with session_factory() as init_session:
            ensure_default_hospital(init_session)

        app.state.env = resolved_env
        app.state.require_auth = resolved_require_auth
        app.state.cookie_secure = resolved_cookie_secure
        app.state.db_engine = db_engine
        app.state.db_session_factory = session_factory
        app.state.jwt_secret = validated_jwt_secret
        app.state.predictor = RetinaGuardPredictor(
            checkpoint_path=resolved_ckpt,
            preprocessing_config_path=os.environ.get(
                "RETINAGUARD_PREPROCESSING_CONFIG", "configs/preprocessing.yaml"
            ),
            allow_untrained_fallback=fallback_flag,
        )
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

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Requested-With"],
    )

    app.include_router(auth_router)
    app.include_router(patients_router)
    app.include_router(screenings_router)

    @app.get("/health", response_model=HealthResponse)
    def health_check() -> HealthResponse:
        predictor: RetinaGuardPredictor = app.state.predictor
        return HealthResponse(
            status="ok",
            model_architecture=predictor.model.config.architecture,
            trained_checkpoint_loaded=predictor.model_loaded_from_checkpoint,
            device=str(predictor.device),
            checkpoint_path=(
                str(predictor.checkpoint_path) if predictor.model_loaded_from_checkpoint else None
            ),
            disclaimer=EDUCATIONAL_DISCLAIMER,
        )

    @app.post("/predict", response_model=PredictionResponse)
    async def predict_fundus(
        request: Request,
        file: UploadFile = File(...),
        include_gradcam: bool = Query(default=True),
        target_class: Optional[int] = Query(default=None, ge=0, le=4),
        patient_id: Optional[str] = Query(default=None, max_length=36),
        eye: str = Query(default="Right Eye (OD)", max_length=32),
        db=Depends(get_db),
    ) -> PredictionResponse:
        authenticated_doctor: Optional[Doctor] = None
        if getattr(request.app.state, "require_auth", True) or patient_id is not None:
            authenticated_doctor = get_current_doctor(request=request, db=db)

        linked_patient: Optional[Patient] = None
        validated_eye = validate_eye_value(eye) if patient_id is not None else eye
        if patient_id is not None:
            assert authenticated_doctor is not None
            linked_patient = db.execute(
                select(Patient).where(
                    Patient.id == patient_id,
                    Patient.hospital_id == authenticated_doctor.hospital_id,
                )
            ).scalar_one_or_none()
            if linked_patient is None:
                raise HTTPException(
                    status_code=404,
                    detail="Patient not found in your hospital.",
                )

        if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file type '{file.content_type}'. "
                    "Upload a PNG, JPEG, WebP, BMP, or TIFF retinal fundus image."
                ),
            )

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
            try:
                saved_record = create_screening_from_prediction(
                    db,
                    doctor=authenticated_doctor,
                    patient=linked_patient,
                    prediction_result=result,
                    eye=validated_eye,
                    original_filename=file.filename,
                )
            except Exception as exc:
                db.rollback()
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

    return app


app = create_app()
