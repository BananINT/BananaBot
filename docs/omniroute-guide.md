# 🔀 OmniRoute Integration Guide for BananaBot

[OmniRoute](https://github.com/diegosouzapw/OmniRoute) is an open-source, local AI gateway and proxy that connects AI tools to **100+ AI providers** through a unified OpenAI-compatible endpoint (`/v1`).

When paired with BananaBot, OmniRoute provides:
* **Smart Auto-Fallback & 17+ Routing Strategies**: Fallback across subscriptions, low-cost models (DeepSeek, GLM, MiniMax), and free tiers when quotas or rate limits hit.
* **RTK & Caveman Token Compression**: Compresses prompt and tool-calling outputs (git diffs, RAG search results, execution logs, code snippets) to reduce outbound token usage by **20–50%** or more.
* **Multi-Account Round-Robin & Combos**: Balance usage across multiple accounts and providers, or cascade local GPUs (Ollama/LM Studio) to cloud models automatically.
* **Unified Web Dashboard**: Real-time traffic monitoring, provider health, token metrics, and route management at `http://localhost:20129` (or `http://<your-ip>:20129`).
* **Complete Local Privacy**: Your keys, custom combos, and request payloads remain self-hosted on your machine or private Docker network.

---

## 🚀 Quick Start Options

### Option A: All-in-One Docker Compose (Recommended)

BananaBot's default `compose.yaml` starts BananaBot and OmniRoute together with full out-of-the-box defaults:

1. **Configure `.env`**:
   ```bash
   cp .env.example .env
   # Set your DISCORD_TOKEN and ADMIN_USER_ID
   ```
   ```env
   DISCORD_TOKEN=your-bot-token-here
   ADMIN_USER_ID=your-discord-user-id-here
   ```
   *(No extra inference variables needed — BananaBot connects to OmniRoute inside Docker on `http://omniroute:20128` by default).*

2. **Start the stack**:
   ```bash
   docker compose up -d
   ```

3. **Open the OmniRoute Dashboard**:
   Open [http://localhost:20129](http://localhost:20129) (or from any machine on your network: `http://<machine-ip>:20129`) in your browser to log in (default initial password: `bananabot`, or whatever you set for `ROUTER_ADMIN_PASSWORD`). Connect your cloud providers or enable free-tier providers.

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

1. Open the OmniRoute dashboard at `http://localhost:20129`.
2. Ensure your local engine is listening:
   * **Ollama**: default port `11434`
     * If running BananaBot & OmniRoute in Docker: `http://host.docker.internal:11434`
     * If running locally: `http://localhost:11434`
   * **LM Studio**: start the local server on port `1234`
     * If running in Docker: `http://host.docker.internal:1234`
     * If running locally: `http://localhost:1234`
3. In the OmniRoute Dashboard, go to **Providers** → **Add Provider** (or Custom Provider).
4. Select OpenAI-compatible / Ollama, enter the base URL, and save.
5. All local models will automatically appear in BananaBot's `/models` list!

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

* **/status**:
  Displays model availability, active gateway route, and an instant clickable link to the **OmniRoute Dashboard**.
* **/models**:
  Lists all models exposed by OmniRoute across all connected providers (local + cloud), complete with vision badges (`👁️`).
* **/admin panel**:
  Open the interactive admin panel to **change the router on the fly** without modifying `.env` or restarting BananaBot. Switch between OmniRoute Gateway, 9Router, and other backends, edit endpoint host and API keys, run connection tests, or revert to `.env` defaults directly.
* **/admin load `model:<name>`**:
  Sets the active route in BananaBot. OmniRoute switches the upstream routing target instantly without wasting dummy completion tokens.
* **/admin unload `slot:chat`**:
  Clears the active route in BananaBot without affecting OmniRoute's background providers.

---

## 🔒 Security Best Practices

1. **Docker Network Isolation**:
   In `compose.yaml`, BananaBot communicates with OmniRoute over the private internal bridge network (`http://omniroute:20128`). The host port `20129` only exposes the management UI.
2. **Dashboard Password**:
   Set `ROUTER_ADMIN_PASSWORD` in your `.env` to secure the web UI from unauthorized changes on your network.
3. **9Router Legacy Access**:
   If you ever need to test against 9Router instead of OmniRoute, 9Router is preserved in `compose.yaml` under `docker compose --profile 9router up -d`.
