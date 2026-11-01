# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS builder

WORKDIR /app

# Enable bytecode compilation and file copying
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

# Install project dependencies with uv caching
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# Copy source code and install the bananabot package
COPY src ./src
COPY README.md ./
RUN uv sync --frozen --no-dev

# ── Final Runtime Stage ───────────────────────────────────────────────────────
FROM python:3.11-slim-bookworm

WORKDIR /app

# Copy virtualenv and application code
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY README.md /app/

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

# Install system dependencies (libgomp1 for PaddleOCR, playwright OS dependencies for headless chromium, gosu for privileges, fonts for table rendering)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    ca-certificates \
    gosu \
    fonts-dejavu-core \
    fonts-noto-color-emoji \
    && python -m playwright install-deps chromium \
    && rm -rf /var/lib/apt/lists/*

# Environment variables for PaddleOCR model caching and CPU stability
ENV PADDLE_PDX_CACHE_HOME="/home/bananabot/.paddlex"
ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True"
ENV FLAGS_use_mkldnn="0"
ENV PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT="0"

# Setup unprivileged user and persistence directories
RUN useradd -m -u 1000 bananabot && \
    mkdir -p /data/rag /data/reminders /app/data/rag /app/data/reminders /app/data/playwright /app/data/music /app/config /home/bananabot/.paddlex && \
    chown -R bananabot:bananabot /app /data /home/bananabot

# Bake PaddleOCR models (French + English Latin recognition) and Playwright Chromium into the image
RUN gosu bananabot python -c "from paddleocr import PaddleOCR; PaddleOCR(use_textline_orientation=True, use_doc_orientation_classify=False, use_doc_unwarping=False, lang='fr')" && \
    PLAYWRIGHT_BROWSERS_PATH=/app/data/playwright gosu bananabot python -m playwright install chromium

COPY docker/bananabot/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

VOLUME ["/data"]

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["bananabot"]
