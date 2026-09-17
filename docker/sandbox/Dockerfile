FROM python:3.11-slim-bookworm

# Avoid interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install runtime utilities, compilers, network tools, and language runtimes
RUN apt-get update && apt-get install -y --no-install-recommends \
    iptables \
    iproute2 \
    gosu \
    curl \
    git \
    bash \
    build-essential \
    nodejs \
    npm \
    jq \
    zip \
    unzip \
    ca-certificates \
    procps \
    && rm -rf /var/lib/apt/lists/*

# Install server dependency
RUN pip install --no-cache-dir aiohttp

# Create unprivileged runtime user
RUN groupadd -g 1000 sandboxuser && \
    useradd -m -u 1000 -g sandboxuser -s /bin/bash sandboxuser

# Workspaces directory
RUN mkdir -p /workspaces /app && \
    chown -R sandboxuser:sandboxuser /workspaces /app

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
COPY server.py /app/server.py

RUN chmod +x /usr/local/bin/entrypoint.sh /app/server.py

WORKDIR /workspaces
EXPOSE 8000

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
