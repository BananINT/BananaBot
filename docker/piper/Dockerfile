# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS builder

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

# pyworld ships no Linux wheels, so it compiles here; only this stage needs g++
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project

# ── Final Runtime Stage ───────────────────────────────────────────────────────
FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

# Voices download on first use into /voices, a volume, so they survive a rebuild
RUN useradd -m -u 1000 piper && mkdir -p /voices && chown piper:piper /voices

COPY --from=builder /app/.venv /app/.venv
COPY server.py /app/server.py

USER piper
EXPOSE 8000

CMD ["python", "/app/server.py"]
