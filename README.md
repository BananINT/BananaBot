# 🍌 BananaBot

Discord AI bot powered by **LM Studio** — Python rewrite using the official `lmstudio-python` SDK.

## Features

| Feature | Detail |
|---|---|
| `/ask` | Ask anything. Streams partial responses live. Dynamic model choice from loaded models. |
| `/tldr` | Summarize last N channel messages. Streaming embed. |
| `/translate` | Translate text to any language. Streaming embed. |
| `/models` | List all models currently loaded in LM Studio. |
| `/ftg` | Forget This Garbage — cancel an in-progress generation. |
| `/help` | Show all commands. |
| `@mention` / DM | Chat publicly by mentioning BananaBot or sliding into its DMs. |
| 🍌 Reaction | Chaotic banana-themed roast of any message. |
| 📝 Reaction | Concise summary of any message. |

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) — `pip install uv`
- [LM Studio](https://lmstudio.ai) running locally with **Local Server** enabled (Settings → Local Server → Start)
- At least one model loaded in LM Studio

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/BananINT/BananaBot
cd BananaBot

# 2. Copy and fill in your config
cp .env.example .env

# 3. Install dependencies
uv sync

# 4. Run the bot
uv run bananabot
```

## Configuration (`.env`)

| Variable | Required | Default | Description |
|---|---|---|---|
| `DISCORD_TOKEN` | ✅ | — | Bot token from Discord Developer Portal |
| `LMS_HOST` | | `localhost:1234` | LM Studio local server URL |
| `FAST_MODEL` | | — | Model identifier for simple/fast queries |
| `SMART_MODEL` | | — | Model identifier for complex/vision queries |
| `FAST_CTX` | | `4096` | Context window for fast model |
| `SMART_CTX` | | `8192` | Context window for smart model |
| `SYSTEM_PROMPT` | | (built-in) | Main bot persona |
| `TLDR_PROMPT` | | (built-in) | Prompt for /tldr |
| `TRANSLATE_PROMPT` | | (built-in) | Prompt for /translate |
| `BANANA_REACTION_PROMPT` | | (built-in) | Prompt for 🍌 reactions |
| `SUMMARY_REACTION_PROMPT` | | (built-in) | Prompt for 📝 reactions |
| `LOAD_CHAT_CONTEXT` | | `true` | Load recent messages as context |
| `RESPONSE_TIMEOUT_MINUTES` | | `1` | Hard cut-off for streaming |

## Project Structure

```
src/bananabot/
├── main.py          # Entry point
├── config.py        # Typed .env loader
├── lms.py           # LM Studio async wrapper + model routing
├── helpers.py       # Shared utilities (split, markdown, footers)
└── cogs/
    ├── ask.py       # /ask + @mention + DM
    ├── tldr.py      # /tldr
    ├── translate.py # /translate
    ├── reactions.py # 🍌 📝
    ├── ftg.py       # /ftg cancel
    └── help.py      # /help + /models
```
