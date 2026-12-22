# 🔀 OmniRoute Integration Guide for BananaBot

[OmniRoute](https://github.com/diegosouzapw/OmniRoute) is an open-source, local AI gateway and proxy that connects AI tools to **100+ AI providers** through a unified OpenAI-compatible endpoint (`/v1`).

When paired with BananaBot, OmniRoute provides:
* **Smart Auto-Fallback & 17+ Routing Strategies**: Fallback across subscriptions, low-cost models (DeepSeek, GLM, MiniMax), and free tiers when quotas or rate limits hit.
* **RTK & Caveman Token Compression**: Compresses prompt and tool-calling outputs (git diffs, RAG search results, execution logs, code snippets) to reduce outbound token usage by **20–50%** or more.
* **Multi-Account Round-Robin & Combos**: Balance usage across multiple accounts and providers, or cascade local GPUs (Ollama/LM Studio) to cloud models automatically.
* **Unified Web Dashboard**: Real-time traffic monitoring, provider health, token metrics, and route management at `http://localhost:20128` (or `http://<your-ip>:20128`).
* **Complete Local Privacy**: Your keys, custom combos, and request payloads remain self-hosted on your machine or private Docker network.

---

## 🚀 Quick Start Options

### Option A: All-in-One Docker Compose (Recommended)

BananaBot's default `compose.yaml` starts BananaBot and OmniRoute together with full out-of-the-box defaults:

1. **Configure `.env`**:
   ```bash
   cp .env.example .env
   # Nothing else to set here: after the stack starts, open the web admin page
   # to create the admin account, then set the Discord bot token (Social page).
   # `docker compose exec -u bananabot bananabot python -m bananabot.admin` prints its address and setup code.
   ```
   *(An existing `DISCORD_TOKEN` in `.env` keeps working as a legacy value.)*
   *(No extra inference variables needed — BananaBot connects to OmniRoute inside Docker on `http://omniroute:20128` by default).*

2. **Start the stack**:
   ```bash
   docker compose up -d
   ```

3. **Open the OmniRoute Dashboard**:
   On the machine running it, open [http://localhost:20128](http://localhost:20128) and log in (initial password: `bananabot`). From another computer, run `ssh -L 20128:localhost:20128 <that machine>` first, then open the same address. Connect your cloud providers or enable free-tier providers.

---

### Option B: Standalone OmniRoute (Local Process or Native)

If you already run OmniRoute locally or on another machine:

1. **Install and run OmniRoute**:
   ```bash
   npm install -g omniroute
   omniroute
   ```
   *(or run via Docker: `docker run -d --name omniroute -p 20128:20128 -v "$HOME/.omniroute:/app/data" diegosouzapw/omniroute:latest`)*

2. **Configure BananaBot `.env`**:
   ```env
   INFERENCE_ENGINE=omniroute
   INFERENCE_HOST=http://localhost:20128
   INFERENCE_API_KEY=omniroute
   ```

3. **Run BananaBot**:
   ```bash
   uv run bananabot
   ```

---

## 🏠 Connecting Local Providers to OmniRoute (LM Studio / Ollama)

You can plug your local models into OmniRoute so BananaBot can use them alongside cloud models:

1. Open the OmniRoute dashboard at `http://localhost:20128`.
2. Ensure your local engine is listening:
   * **Ollama**: default port `11434`
     * If running BananaBot & OmniRoute in Docker: `http://host.docker.internal:11434`
     * If running locally: `http://localhost:11434`
   * **LM Studio**: start the local server on port `1234`
     * If running in Docker: `http://host.docker.internal:1234`
     * If running locally: `http://localhost:1234`
3. In the OmniRoute Dashboard, go to **Providers** → **Add Provider** (or Custom Provider).
4. Select OpenAI-compatible / Ollama, enter the base URL, and save.
5. All local models will automatically appear in BananaBot's dashboard and `/admin load`!

---

## ⚡ Fallback Combos

One of OmniRoute's best features is **Custom Combos**:

1. In OmniRoute Dashboard, navigate to **Combos** → **Create Combo**.
2. Name your combo (e.g. `smart-coder`).
3. Add targets in priority order:
   * Priority 1: `ollama/qwen2.5-coder:32b` (free local inference)
   * Priority 2: `deepseek/deepseek-coder` (cheap cloud fallback)
   * Priority 3: `anthropic/claude-3-7-sonnet` (top-tier fallback)
4. In Discord, tell BananaBot to use this combo:
   ```
   /admin load slot:chat model:smart-coder
   ```
BananaBot will now send requests to `smart-coder`, and OmniRoute handles automatic cascading behind the scenes!

---

## 🍌 Discord Bot Commands with OmniRoute

* **Web admin page**:
  View provider status and model routes, switch between OmniRoute and other backends, edit endpoints and API keys, and run connection tests, without a restart.
* **/admin load `model:<name>`**:
  Sets the active route in BananaBot. OmniRoute switches the upstream routing target instantly without wasting dummy completion tokens.
* **/admin unload `slot:chat`**:
  Clears the active route in BananaBot without affecting OmniRoute's background providers.

---

## 🔒 Security Best Practices

1. **Docker Network Isolation**:
   In `compose.yaml`, BananaBot communicates with OmniRoute over the private internal bridge network (`http://omniroute:20128`). The host port `20128` serves both the API and the management UI, and is open to that machine only: the API key is the same in every install.
2. **Dashboard Password**:
   Change the initial password in OmniRoute's own settings before opening the port to your network in `compose.yaml`.
