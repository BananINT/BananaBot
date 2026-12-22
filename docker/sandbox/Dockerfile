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
    ffmpeg \
    imagemagick \
    sqlite3 \
    wget \
    less \
    file \
    poppler-utils \
    ripgrep \
    && rm -rf /var/lib/apt/lists/*

# Server dependency, plus the libraries models reach for most, so a quick
# script doesn't start with a pip install. Commands run unprivileged: pip and
# npm install into the workspace, and system packages go through the root
# control plane's validated apt install (server.py, apt_packages).
RUN pip install --no-cache-dir aiohttp \
    numpy pandas matplotlib seaborn scipy sympy pillow requests httpx \
    beautifulsoup4 lxml pyyaml openpyxl tabulate rich yt-dlp

# Create unprivileged runtime user
RUN groupadd -g 1000 sandboxuser && \
    useradd -m -u 1000 -g sandboxuser -s /bin/bash sandboxuser

# Workspaces directory
RUN mkdir -p /workspaces /app && \
    chown -R sandboxuser:sandboxuser /workspaces /app

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
COPY server.py /app/server.py
COPY matplotlibrc /app/matplotlibrc

RUN chmod +x /usr/local/bin/entrypoint.sh /app/server.py

WORKDIR /workspaces
EXPOSE 8000

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
