# Where MCP servers started by a command run: third-party code, kept away from
# the bot's tokens, the other services and the local network.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1

# git for servers installed from a repository; iptables for the firewall.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git iptables \
    && rm -rf /var/lib/apt/lists/*

# uvx and npx, which most published servers start with.
COPY --from=ghcr.io/astral-sh/uv:python3.11-bookworm-slim /usr/local/bin/uv /usr/local/bin/uvx /usr/local/bin/
COPY --from=node:22-bookworm-slim /usr/local/bin/node /usr/local/bin/node
COPY --from=node:22-bookworm-slim /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx

RUN pip install --no-cache-dir aiohttp==3.14.0 && mkdir -m 711 /servers

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh
COPY server.py /app/server.py

EXPOSE 8000

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["python", "/app/server.py"]
