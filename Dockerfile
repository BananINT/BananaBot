# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS builder

WORKDIR /app

# Enable bytecode compilation and file copying
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

# Install the dependencies only. The bananabot package itself isn't installed:
# the runtime stage puts /app/src on PYTHONPATH instead, so the venv depends
# on pyproject.toml and uv.lock alone and its COPY stays cached across code
# changes. (Installing it, even editable, rewrites files in the venv.)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# ── Final Runtime Stage ───────────────────────────────────────────────────────
# The heavy parts (PaddleOCR, Chromium, Piper) are workers of their own under
# docker/, so this image is the bot alone. Ordered slowest-changing first:
# Docker rebuilds every layer after the first one that changed, so the
# source goes last and a code change rebuilds in seconds.
FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app/src"
ENV PYTHONUNBUFFERED=1

# Install system dependencies (gosu for privileges, fonts for table rendering)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    gosu \
    fonts-dejavu-core \
    fonts-noto-color-emoji \
    && rm -rf /var/lib/apt/lists/*

# JavaScript runtime yt-dlp needs to solve YouTube's player challenges
# (watch_video); without one most YouTube formats come back unavailable.
COPY --from=denoland/deno:bin /deno /usr/local/bin/deno

# uvx, which starts the MCP servers published as Python packages.
COPY --from=builder /usr/local/bin/uv /usr/local/bin/uvx /usr/local/bin/

# Setup unprivileged user and persistence directories
RUN useradd -m -u 1000 bananabot && \
    mkdir -p /app/data/rag /app/data/reminders /app/data/music /app/data/personas /app/config /home/bananabot/.cache/uv && \
    chown -R bananabot:bananabot /app /home/bananabot/.cache

# Changes only when pyproject.toml or uv.lock do
COPY --from=builder /app/.venv /app/.venv

COPY docker/bananabot/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

COPY src /app/src
COPY README.md /app/

# Shown on the Overview page. Runs again only when the code above changed, so
# it is the date of the code rather than of the last `docker compose build`.
RUN date -u +%Y-%m-%dT%H:%MZ > /app/build-date

# Web admin page.
EXPOSE 8090

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["python", "-m", "bananabot.main"]
