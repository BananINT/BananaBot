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

Only one environment variable is required:

| Variable | Description |
|---|---|
| `LOG_LEVEL` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

The chat platform token and the admins are not environment settings. Start the
stack, then run `python -m bananabot.admin` (in Docker: `docker compose exec
-u bananabot bananabot python -m bananabot.admin`) to get the web admin address and login
token. On the admin page, set the Discord bot token (from the
[Discord Developer Portal](https://discord.com/developers/applications)) on the
**Social** page and add yourself as an admin (`discord:<your numeric user ID>`) on
the **Settings** page; both apply after a restart. A deployment that already has
`DISCORD_TOKEN` and `ADMIN_USER_ID` in `.env` keeps working: they are still read
as legacy values.

### 2. Start the Stack

```bash
docker compose up -d
```

This starts:
- **BananaBot** — The Discord bot service
- **OmniRoute Gateway** — Multi-provider inference proxy (dashboard at `http://localhost:20128`)
- **Llama.cpp** — Embeddings service for RAG memory
- **SearXNG** — Privacy-first metasearch engine
- **Sandbox** — Isolated workspace and code execution environment
- **Workers** — the heavy parts, each in its own image so the bot rebuilds in seconds without them:
  - **OCR** — PaddleOCR, for images (when the chat model can't see them) and scanned PDFs; no internet access
  - **Browser** — Chromium behind a Playwright server, for charts, diagrams, LaTeX, memes and JS-heavy pages; it can reach the bot but none of the other services
  - **Piper** — local text-to-speech; voices download on first use into a volume

None of the workers publishes a port. Their addresses are set under Diagnostics → 🔌 Workers in `/admin panel`.

### Instagram direct messages (optional)

BananaBot can also answer the direct messages of an Instagram professional
account, through Meta's official API. On the admin page, open **Social →
Instagram → Set up**: it walks through preparing the account, connecting it with
an access token, choosing which connected account to use, and listing who gets
an answer (nobody by default). No public address is needed. Replies are text
only, and Instagram only lets the bot write to someone within 24 hours of their
last message.

### 3. In-Discord Administration

All runtime configuration (switching inference engines, loading models, adding custom providers, toggling tool families, configuring personas, and adding MCP servers) is managed directly inside Discord:

```
/admin panel
```

### Audio

Audio is set up in `/admin panel`: the 🎧 Transcription and 🗣️ Speech provider targets (Piper is listed for Speech) under Providers, switches, music library and limits under Features, the voice persona under Personas, and voice sessions under Diagnostics.

- **Live voice** (`/voice live [language]`): talk with the bot in your voice channel. Each turn is transcribed when you pause and goes into the conversation; the model decides whether to speak and answers sentence by sentence as the reply streams in. Talk over it and it stops, like a person would. Giving the language stops the speech model from mishearing hesitations as another language; fillers and stray noises are dropped either way. Each exchange is written into the voice channel's text chat, and every turn logs its timings.
- **Hearing**: voice messages, audio files and video soundtracks reach the model as transcripts, through the **🎧 Transcription** provider target (any OpenAI-compatible `/v1/audio/transcriptions`, e.g. Unsloth, speaches, whisper.cpp, OpenAI). It inherits Chat until you point it elsewhere. Reply to the bot with a voice message and it answers out loud as well.
- **Speaking**: local Piper voices by default, or the **🗣️ Speech** provider target (any OpenAI-compatible `/v1/audio/speech`). Effect voices work on both, and a failing provider falls back to Piper. The robot voices (`bonzi_tom`, `bonzi_gilles`) always use Piper.
- **Composing**: `generate_music` writes new tracks and songs through the **🎼 Music** provider target (`/v1/music/generations`, OmniRoute's shape, e.g. ElevenLabs Music or Suno behind OmniRoute) and attaches them to the reply. It inherits Chat until you point it elsewhere; its timeout is under Features → Timeouts.
- **Voice channels**: `/voice join | say | play | skip | stop | queue | leave`, one queue per server; the bot leaves when idle or when everyone else leaves. Voice is received and encrypted (DAVE) in-process, and Opus is handled by PyAV, so the host needs no ffmpeg or libopus.

To stop the stack:

```bash
docker compose down
```
