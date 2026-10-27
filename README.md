<p align="center">
  <img src="docs/banana.svg" alt="BananaBot Logo" width="140" height="140" />
</p>

<h1 align="center">BananaBot</h1>

<p align="center">
  <a href="https://github.com/BananINT/BananaBot"><img src="https://img.shields.io/badge/python-3.11+-blue.svg" alt="Python 3.11+" /></a>
  <a href="https://discord.com"><img src="https://img.shields.io/badge/discord-bot-5865F2.svg?logo=discord&logoColor=white" alt="Discord" /></a>
  <a href="https://docs.docker.com/compose/"><img src="https://img.shields.io/badge/docker_compose-ready-2496ED.svg?logo=docker&logoColor=white" alt="Docker Compose" /></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff" /></a>
</p>

<p align="center">
  Self-hosted Discord AI bot powered by local AI gateways, tool-calling, and live streaming replies.
</p>

---

## Quickstart (Docker Compose)

### 1. Configure Credentials

Create a `.env` file from the template:

```bash
cp .env.example .env
```

Only three environment variables are required:

| Variable | Description |
|---|---|
| `DISCORD_TOKEN` | Bot token from the [Discord Developer Portal](https://discord.com/developers/applications) |
| `ADMIN_USER_ID` | Your numeric Discord user ID (grants access to `/admin` commands) |
| `LOG_LEVEL` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

### 2. Start the Stack

```bash
docker compose up -d
```

This starts:
- **BananaBot** — The Discord bot service
- **OmniRoute Gateway** — Multi-provider inference proxy (dashboard at `http://localhost:20129`)
- **Llama.cpp** — Embeddings service for RAG memory
- **SearXNG** — Privacy-first metasearch engine
- **Sandbox** — Isolated workspace and code execution environment

### 3. In-Discord Administration

All runtime configuration (switching inference engines, loading models, adding custom providers, toggling tool families, configuring personas, and adding MCP servers) is managed directly inside Discord:

```
/admin panel
```

To stop the stack:

```bash
docker compose down
```
