# RetinaGuard Backend — CPU-only production container for Render
# Reproducible Python 3.11 slim image, non-root user, single Uvicorn worker.
# The Baseline V1 EfficientNet-B0 checkpoint is intentionally excluded from the
# image and bootstrapped + SHA-256 verified at startup via backend/model_bootstrap.py.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    RETINAGUARD_TORCH_NUM_THREADS=1 \
    RETINAGUARD_OPENCV_NUM_THREADS=1 \
    PORT=8000

WORKDIR /app

# Minimal OS libraries required by opencv-python-headless and CPU PyTorch OpenMP
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch wheels first (no CUDA packages), then project requirements
COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.2.0,<3.0.0" "torchvision>=0.17.0,<1.0.0" \
    && pip install --no-cache-dir -r requirements.txt

# Create unprivileged runtime user and writable directory for runtime checkpoint bootstrap
RUN groupadd --gid 10001 retinaguard \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin retinaguard \
    && mkdir -p /app/artifacts/selected_model \
    && chown -R retinaguard:retinaguard /app

# Copy only required backend, ML inference, Alembic migrations, and configs
COPY --chown=retinaguard:retinaguard alembic.ini ./
COPY --chown=retinaguard:retinaguard configs/ ./configs/
COPY --chown=retinaguard:retinaguard backend/ ./backend/
COPY --chown=retinaguard:retinaguard ml/ ./ml/

USER retinaguard

EXPOSE 8000

# Preserve FastAPI lifespan (checkpoint SHA-256 verification runs before model load)
# Single worker (--workers 1) avoids duplicating PyTorch model memory in constrained containers.
CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
