# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS builder

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project

# ── Final Runtime Stage ───────────────────────────────────────────────────────
FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

# libgomp1 for Paddle; libgl1 and libglib2.0-0 for the OpenCV PaddleX pulls in
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Environment variables for PaddleOCR model caching and CPU stability
ENV PADDLE_PDX_CACHE_HOME="/home/ocr/.paddlex"
ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True"
ENV FLAGS_use_mkldnn="0"
ENV PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT="0"

RUN useradd -m -u 1000 ocr

COPY --from=builder /app/.venv /app/.venv

# Bake the models (French + English Latin recognition) into the image. Only
# engine.py is copied first, so editing server.py doesn't re-download them.
COPY engine.py /app/engine.py
USER ocr
RUN python -c "import engine; engine.get_engine()"

COPY server.py /app/server.py

EXPOSE 8000

CMD ["python", "/app/server.py"]
