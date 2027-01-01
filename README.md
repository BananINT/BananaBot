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

### 1. Start the Stack

```bash
docker compose up -d
```

This starts:
- **BananaBot** — The Discord bot service
- **OmniRoute Gateway** — Multi-provider inference proxy (dashboard at `http://localhost:20128`, from this machine only)
- **Llama.cpp** — Embeddings service for RAG memory
- **SearXNG** — Privacy-first metasearch engine
- **Sandbox** — Isolated workspace and code execution environment
- **Workers** — the heavy parts, each in its own image so the bot rebuilds in seconds without them:
  - **OCR** — PaddleOCR, for images (when the chat model can't see them) and scanned PDFs; no internet access
  - **Browser** — Chromium behind a Playwright server, for charts, diagrams, LaTeX, memes and JS-heavy pages; it can reach the bot but none of the other services, nor your local network
  - **Piper** — local text-to-speech; voices download on first use into a volume
  - **MCP** — runs the MCP servers that are started by a command (`uvx`, `npx`…), each as its own user; they reach the internet but none of the other services, the bot's data, nor your local network

None of the workers publishes a port. Their addresses are set on the admin page, under Settings.

#### Deploy on every push (optional)

The systemd service in [`deploy/`](deploy) puts what is pushed to `main` online. The server asks GitHub for news every minute, so it needs no open port and no secret. On the server, in this folder, on `main`:

```bash
for f in deploy/bananabot-deploy.*; do sed "s|USER_NAME|$USER|; s|BOT_FOLDER|$PWD|" "$f" | sudo tee "/etc/systemd/system/$(basename "$f")" > /dev/null; done
sudo systemctl daemon-reload && sudo systemctl enable --now bananabot-deploy.timer
```

`journalctl -u bananabot-deploy -f` shows the deployments. A build that fails leaves the running version up; `docker compose up -d --build` tries it again. To stop deploying: `sudo systemctl disable --now bananabot-deploy.timer`.

### 2. Set It Up in the Dashboard

Everything is set up in the dashboard, starting with your admin account:

1. Run `docker compose exec -u bananabot bananabot python -m bananabot.admin`
   (outside Docker: `python -m bananabot.admin`). It prints the dashboard's address and a one-time setup code.
2. Open the address and create the admin account with that code.
3. Follow **Finish setting up** on the Overview: connect a platform (for Discord, the bot token from the
   [Developer Portal](https://discord.com/developers/applications)), choose a model, and link your chats.

The admin account belongs to no platform. To be recognised in chat, open **Account → Link a chat** and send the
bot the `!link` message it shows, in private, on each platform you use. Forgot the password? Run the command
again with `--reset`.

### Instagram direct messages (optional)

BananaBot can also answer the direct messages of an Instagram professional
account, through Meta's official API. On the admin page, open **Social →
Instagram → Set up**: it walks through preparing the account, connecting it with
an access token, choosing which connected account to use, and listing who gets
an answer (nobody by default). No public address is needed. Replies are text
only, and Instagram only lets the bot write to someone within 24 hours of their
last message.

### 3. Administration

Everything (engines, models, providers, tools, personas, MCP servers, limits) is configured on the web admin page. In Discord, `/admin panel` keeps the emergency controls (lockdown, abort all replies, leave voice) and `/admin load` and `/admin unload` switch models.

The admin is asked to approve only what is security sensitive (today, the sandbox contacting an uncommon host, once **Open network** is switched off in the settings) or posted publicly as the bot's account. Requests show up on the Overview and in the conversation, where a linked chat can answer them.

### Small models

**Settings → Short tool list** shows the model the everyday tools and lets it load the others itself, which helps small
models choose (LM Studio always gets all of them). To see what suits yours, run:

```bash
docker compose exec -u bananabot bananabot python -m bananabot.tool_eval --tools both
```

It sends about 30 everyday requests to the chat model and counts how often it picks the right tool. Nothing is run or posted.

### Skills

A skill is a name, a one-line description and instructions for one kind of request. Add them under **Tools → Skills**.
People call one by typing `!name` and the rest of their message, on any platform, without mentioning the bot; the bot
can also use one by itself. `!help` and `/help` list them. A skill is only text: it gives the bot no new access, and
approvals and limits apply as usual.

### MCP servers

Add them under **Tools → MCP servers**, as a command or a URL. One that can't be reached is tried again until it answers.
For one that asks for a sign-in (OAuth), press **Sign in**: the bot then acts there as the account you choose, for
everyone who may use its tools, and renews the sign-in by itself. If the dashboard is open over plain HTTP from another
machine, the last step is pasting an address back, because sign-in servers only return to https or to your own machine.

### Reply details and `!` commands

Under each reply is one line about it. **Apps → Reply details** on the message (right-click or long-press) shows the
rest: tokens, speed, timing, tools and settings. Only you see it.

Where there are no slash commands, menus or reactions (Instagram), type the command instead: `!info` (or just `ℹ️`),
`!tldr [count]`, `!translate <language> <text>`, `!reminders [id to cancel]`, `!roast [text]`, `!summary [text]`,
`!help`, `!ftg`. These and their answers are kept out of what the bot reads as conversation.

### Messages between platforms

Ask the bot to tell someone something ("tell carol on Instagram I'm late") and it sends it, headed with your name. No approval is needed. People can only reach whom they could reach themselves: on Discord, members and channels of servers they share with the bot; from another platform, channels open to everyone and server members. On Instagram, only people who already wrote to the bot, within 24 hours. Turn it off with "Send messages" under Tools.

### Audio

Audio is set up on the admin page: the voice, transcription, spoken replies and limits under Voice, the persona in calls under Personas, the speech models under Models, and the tools allowed in calls and the music library under Tools.

- **Live voice** (`/voice live [language]`): talk with the bot in your voice channel. Each turn is transcribed when you pause and goes into the conversation; the model decides whether to speak and answers sentence by sentence as the reply streams in. Talk over it and it stops, like a person would. Giving the language stops the speech model from mishearing hesitations as another language; fillers and stray noises are dropped either way. Each exchange is written into the voice channel's text chat, and every turn logs its timings.
- **Hearing**: voice messages, audio files and video soundtracks reach the model as transcripts, through the **🎧 Transcription** provider target (any OpenAI-compatible `/v1/audio/transcriptions`, e.g. Unsloth, speaches, whisper.cpp, OpenAI). It inherits Chat until you point it elsewhere. Reply to the bot with a voice message and it answers out loud as well.
- **Speaking**: local Piper voices by default, or the **🗣️ Speech** provider target (any OpenAI-compatible `/v1/audio/speech`). Effect voices work on both, and a failing provider falls back to Piper. The robot voices (`bonzi_tom`, `bonzi_gilles`) always use Piper.
- **Composing**: `generate_music` writes new tracks and songs through the **🎼 Music** provider target (`/v1/music/generations`, OmniRoute's shape, e.g. ElevenLabs Music or Suno behind OmniRoute) and attaches them to the reply. It inherits Chat until you point it elsewhere; its timeout is under Settings → Timeouts.
- **Voice channels**: `/voice join | say | play | skip | stop | queue | leave`, one queue per server; the bot leaves when idle or when everyone else leaves. Voice is received and encrypted (DAVE) in-process, and Opus is handled by PyAV, so the host needs no ffmpeg or libopus.

To stop the stack:

```bash
docker compose down
```

## Contributing

Read [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) before changing the code: how it is laid out, where the contracts are, and the rules for abstractions and comments.
