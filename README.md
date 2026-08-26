# 🍌 BananaBot

Discord AI bot backed by a local (or self-hosted) LLM. Talks to the native
**LM Studio** SDK, to **Unsloth Studio**, or to any **OpenAI-compatible** REST
endpoint (Ollama, vLLM, llama.cpp, OpenRouter, DeepSeek, real OpenAI, …) —
pick one via `INFERENCE_ENGINE`.

## Features

| Feature | Detail |
|---|---|
| `/ask` | Ask anything. Streams partial responses live, paginating into new messages as a reply grows. Large code blocks collapse to a one-line summary while streaming (and become a file attachment once the reply finishes) to avoid dumping walls of code into the channel — plain text is never touched. Dynamic model choice from loaded models. Tool-calling (built-in tools + MCP) when enabled. |
| `/tldr` | Summarize last N channel messages into a structured embed (summary / action items / key decisions). |
| `/translate` | Translate text to any language. Streaming embed. |
| `/knowledge add/search/forget/stats` | Long-term RAG knowledge base (sqlite-vec), searchable by the bot's tools and by admins directly. The bot can store, recall and delete entries itself (`remember` / `recall` / `forget`); every deletion snapshots what it removed and who asked into an audit log, so nothing is really destroyed. |
| `/status` | Model availability, loaded/available model lists, vision capability, and every model slot the backend has. |
| `/admin load/unload` | Admin-only: fill or empty a model slot at runtime. `slot:chat` (default) is the LLM, `slot:image` the text-to-image checkpoint. Nothing is loaded on startup; the first request that needs a slot fills it with whatever the backend lists first. |
| `/admin panel` | Admin-only: interactive settings panel — footer/banter/lockdown toggles, tool family and MCP server multi-selects, and modals for the numeric knobs (timeouts, rate limits, context length, banter odds, …). Replaces typing exact family/server names into commands. |
| `/models` | List all available models on the inference server. |
| `/reminders list/cancel` | See or drop the reminders you asked for. Setting one is the bot's job — ask it in plain words ("remind me in an hour to…", "every morning at 9…") and its `set_reminder` tool schedules it; when it comes due the bot prompts itself in the same channel and pings you with the reminder. A recurring one keeps its id for as long as it runs, and a cycle missed while the bot was down fires once rather than catching up. Survives a restart. |
| `/ftg` | Forget This Garbage — cancel an in-progress generation for the channel. |
| `/help` | Show all commands. |
| `@mention` / DM | Chat publicly by mentioning BananaBot or sliding into its DMs. |
| 🍌 Reaction | Chaotic banana-themed roast of any message. |
| 📝 Reaction | Concise summary of any message. |

While generating, the bot shows a live "thinking" indicator (animated spinner +
gerund, e.g. "✢ Pondering."), an "acting" placeholder during tool calls, and
streams the reply live — splitting into additional messages instead of
freezing if it grows past Discord's length limit. Reasoning traces and tool
call logs are posted to a thread on the reply when enabled.

A ```mermaid block in a reply is rendered to an image and attached: the source
collapses to a one-line summary and goes out as `diagram-N.mmd`, and the
picture lands beside it. Rendering is `mermaid-py`, which posts the diagram to
[mermaid.ink](https://mermaid.ink). A diagram that won't render costs the
picture and nothing else — the source is attached either way.

The one exception is the first message of a reply, which goes out reading
"🍌 BananaBot is working on your request…". A Discord notification quotes a
message as it was *created* and never re-reads it, so that single send is what
a mention or a reminder ping actually shows on someone's phone — an animation
frame makes a poor lock screen. The indicator takes over from the next edit
onwards, where it can animate.

Attachments come through as prompt material: images as pixels (plus a
tesseract transcription when the answering model can't see), PDFs and code
files as extracted text, and a video as five stills sampled across its length
and named with their timestamps — `<IMAGE clip.mp4 @ 0:07>` — since no local
backend takes video itself. Anything unreadable is still named, so the model
knows there was a file rather than inventing what was in it.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) — `pip install uv`
- A running inference backend — either [LM Studio](https://lmstudio.ai) with
  **Local Server** enabled, or any OpenAI-compatible server — with at least
  one model available
- Optional, for attachments: **tesseract**, for OCR of images the answering
  model can't see. Missing it is not an error — the file is named in the
  prompt and reported as unread. Video needs no system package: frames are
  decoded in-process by PyAV, which `uv sync` installs with everything else.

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

Nothing is loaded on startup, and the bot never picks between models. Requests
go to whatever the backend has loaded; an admin (`ADMIN_USER_ID`) decides what
that is with `/admin load` and `/admin unload`, and `/status` shows what's
available against what's live. The one exception is an empty slot: with nothing
loaded at all there is nothing to choose between, so the first model the backend
lists gets loaded rather than leaving the channel unanswered. The image slot
works the same way. (On a hosted API or a plain OpenAI-compatible server nothing
is ever really "resident", so everything served counts as loaded and nothing is
loaded on your behalf.)

## Configuration (`.env`)

See `.env.example` for the full annotated list with defaults. Highlights:

| Variable | Required | Default | Description |
|---|---|---|---|
| `DISCORD_TOKEN` | ✅ | — | Bot token from Discord Developer Portal |
| `ADMIN_USER_ID` | ✅ | — | Discord user ID allowed to `/admin load`/`unload` |
| `INFERENCE_ENGINE` | | `openai` | `lms` (native LM Studio SDK), `unsloth` (Unsloth Studio), `anthropic` (Claude Messages API), or `openai` (any other OpenAI-compatible REST endpoint) |
| `INFERENCE_HOST` | | `localhost:1234` (`api.anthropic.com` for `anthropic`) | `host[:port]` of the inference server |
| `INFERENCE_SCHEME` | | `http` (`https` for `anthropic`) | `http`/`https` |
| `INFERENCE_API_KEY` | | `lm-studio` (none for `anthropic`) | Bearer token / API key for the backend |
| `EMBEDDING_MODEL` | | `nomic-embed-text-v1.5` | Embedding model for `/knowledge` |
| `EMBEDDING_HOST` | | (inference host) | Where to fetch embeddings, when the chat backend serves none (Unsloth, Anthropic) |
| `EMBEDDING_SCHEME` / `EMBEDDING_API_KEY` / `EMBEDDING_ENGINE` | | (inference values) | Overrides for the embeddings endpoint |
| `RAG_DB_PATH` | | `data/rag/knowledge.db` | Local sqlite-vec knowledge store path |
| `CONTEXT_LENGTH` | | `32768` | Context length used when a model is loaded, and the budget `context.py` fits each request into. Must match what the backend actually serves — claiming more is how a request goes out oversized and the backend accepts it, generates nothing, and never answers |
| `IMAGE_HOST` / `IMAGE_SCHEME` / `IMAGE_API_KEY` / `IMAGE_ENGINE` | | (inference values) | Where `generate_image` draws, when it isn't the chat server |
| `STREAM_IDLE_TIMEOUT_SECONDS` | | `60` | Give up if a generation produces no output for this long (no cap on total time) |
| `TOOL_TIMEOUT_SECONDS` | | `30` | Per tool call — nothing else bounds tool execution |
| `MAX_PARALLEL_REQUESTS` | | `1` | Max parallel requests globally before queuing |
| `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS` | | `5` / `60` | Per-user sliding-window rate limit |
| `SQUEEZE_CODE_CHARS` | | `1500` | Anti-spam for `/ask`/`@mention`/DM replies — a code block over this many chars collapses to a one-line summary while streaming, and becomes a file attachment at finalize. Paragraphs are never squeezed |
| `SCROLLBACK_BLOB_MESSAGES` | | `0` | How many of the newest history messages get their attachments read in full. `0` names them and reads none, which is what keeps a ping from costing a download and an OCR pass per file in the window |
| `LOG_LEVEL` | | `INFO` | `DEBUG`/`INFO`/`WARNING`/`ERROR` |

Chat context, tool calling and the thinking trace are per-request rather than
configured here — see the `/ask` parameters (`context`, `tools`, `thinking`,
`show_thinking`, `show_tools`).

Prompts aren't configurable either. Each one lives beside the code that sends
it — the `/ask` persona in `cogs/ask.py` (with tool policy in `GUIDE.md`, and
the description of the `<M>` transcript format in `context.py`, next to the
renderer that produces it), the summariser in `cogs/tldr.py` next to the JSON
schema it has to agree with,
`cogs/translate.py`, and both reaction prompts in `cogs/reactions.py`. Editing
one is editing the bot rather than configuring it; for a one-off there is
`/ask system_prompt:`, which is per request and persists nothing.

MCP servers are configured in `mcp_servers.json` (see
`mcp_servers.json.example`) and controlled at two levels:

- `/admin panel`'s MCP servers multi-select sets which servers are live **by
  default**, and persists across restarts. @mentions and DMs get exactly this
  set, having no parameters to say otherwise.
- `/ask mcp:` lets any user pick a different set **for that one request** —
  comma-separated server names, or `all` / `none`. Nothing is stored; the next
  request starts from the admin's defaults again.

A server with `"adminOnly": true` in `mcp_servers.json` is exempt from the
second level: it follows the admin's toggle for everyone, and a non-admin can
neither add it to a request nor drop it from one (it isn't offered in the
`mcp:` autocomplete, and naming it is rejected). Use it for servers that spend
money, write to something, or reach somewhere users shouldn't be able to
point the bot at.

## Project Structure

```
src/bananabot/
├── main.py            # Entry point
├── config.py          # Typed .env loader
├── engines.py          # InferenceEngine base class + shared streaming bookkeeping
├── generation.py       # Request orchestration: queuing, live-message lifecycle, cancellation
├── live_view.py        # Live reply rendering: pagination, code-block squeezing, tool call summaries
├── openai_engine.py     # Generic OpenAI-compatible REST backend + tool schema conversion
├── unsloth_engine.py    # Unsloth Studio: OpenAIEngine + real load/unload and server-side cancel
├── lmstudio_engine.py   # Native LM Studio backend via the `lmstudio` async SDK
├── anthropic_engine.py  # Claude via the Anthropic Messages API
├── engine_payloads.py   # Shared tool-schema derivation and image preparation
├── model_state.py       # Runtime active-model / vision-capability tracking
├── mcp_client.py         # MCP server integration (SSE, auto-reconnect, tool wrapping)
├── diagrams.py           # ```mermaid blocks rendered to an image via mermaid-py
├── rag.py                # sqlite-vec knowledge base for /knowledge
├── reminders.py          # sqlite queue behind set_reminder, polled by cogs/reminders.py
├── rate_limiter.py       # Per-user sliding-window rate limiting
├── permissions.py        # Admin check
├── context.py            # What the model is shown: history assembly, <tag> markup, token budget
├── helpers.py            # Shared utilities (message splitting, markdown, footers, thinking indicator)
├── tools/                # Built-in tool-calling functions (math, time, web, knowledge, funny)
└── cogs/
    ├── ask.py            # /ask + @mention + DM
    ├── tldr.py           # /tldr
    ├── translate.py      # /translate
    ├── knowledge.py       # /knowledge add/search/forget/stats
    ├── reminders.py       # /reminders + the clock that delivers due reminders
    ├── status.py          # /status
    ├── admin.py           # /admin load/unload
    ├── reactions.py       # 🍌 📝
    ├── ftg.py             # /ftg cancel
    └── help.py            # /help + /models
```
