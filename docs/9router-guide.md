# 🔀 9Router Integration Guide for BananaBot

[9Router](https://github.com/decolua/9router) is an open-source AI routing gateway that connects AI tools to **40+ AI providers** through a unified OpenAI-compatible endpoint.

When paired with BananaBot, 9Router provides:
* **Smart 3-Tier Auto-Fallback**: Seamlessly falls back from Paid Subscriptions → Low-cost Models (DeepSeek, GLM, MiniMax) → Free Providers (Kiro, OpenCode Free) when quotas or rate limits hit.
* **RTK Token Saver**: Compresses tool-calling outputs (git diffs, RAG results, code blocks) to reduce prompt token usage by **20–40%**.
* **Multi-Account Round-Robin**: Balances loads across multiple accounts per provider to maximize quota utilization.
* **Unified Web Dashboard**: Live traffic, provider health, token savings, and routing configuration at `http://localhost:20128/dashboard`.
* **Hybrid Local + Cloud Combos**: Route requests to your local GPU (Ollama/LM Studio) first for free compute, falling back to cloud models if your local GPU is busy.

---

## 🚀 Quick Start Options

### Option A: All-in-One Docker Compose (Recommended)

BananaBot includes a `compose.yaml` that starts both BananaBot and 9Router together:

1. **Configure `.env`**:
   ```bash
   cp .env.example .env
   # Set your DISCORD_TOKEN and ADMIN_USER_ID
   ```
   ```env
   # No extra INFERENCE_ variables needed in Docker Compose —
   # BananaBot connects to 9Router locally without an API key by default.
   ROUTER_ADMIN_PASSWORD=your-dashboard-password
   ```

2. **Start the stack**:
   ```bash
   docker compose up -d
   ```

3. **Open the 9Router Dashboard**:
   Open [http://localhost:20128/dashboard](http://localhost:20128/dashboard) in your browser to connect your providers (or enable free providers like OpenCode Free / Kiro with one click).

---

### Option B: Standalone 9Router (Local Process or Native)

If you already run 9Router locally:

1. **Install and run 9Router**:
   ```bash
   npm install -g 9router
   9router
   ```
   *(or run via Docker: `docker run -d --name 9router -p 20128:20128 -v "$HOME/.9router:/app/data" decolua/9router:latest`)*

2. **Configure BananaBot `.env`**:
   ```env
   INFERENCE_ENGINE=9router
   INFERENCE_HOST=http://localhost:20128
   INFERENCE_API_KEY=9router
   ```

3. **Run BananaBot**:
   ```bash
   uv run bananabot
   ```

---

## 🏠 Connecting Local Providers to 9Router

You can plug your local models into 9Router so BananaBot can use them alongside cloud models.

### 1. Connecting Ollama
1. Open the 9Router dashboard at `http://localhost:20128/dashboard`.
2. Go to **Providers** → **Add Provider** → **Ollama**.
3. Set the endpoint address:
   * If running BananaBot & 9Router in Docker: `http://host.docker.internal:11434`
   * If running directly on the host: `http://localhost:11434`
4. Test connection and save. All your installed Ollama models will now appear in BananaBot's `/models` command.

### 2. Connecting LM Studio or vLLM
1. In 9Router Dashboard, go to **Providers** → **Add Custom Provider**.
2. Select **OpenAI-compatible**.
3. Set the base URL:
   * Docker: `http://host.docker.internal:1234/v1`
   * Host: `http://localhost:1234/v1`
4. Set API key to `lm-studio` (or your vLLM token).

---

## 🎨 Setting Up Hybrid Combos

One of 9Router's best features is **Custom Combos**:

1. In 9Router Dashboard, navigate to **Combos** → **Create Combo**.
2. Name your combo (e.g., `hybrid-coder` or `auto`).
3. Add models in priority order:
   * **Tier 1 (Local)**: `ollama/qwen2.5-coder:7b` (Zero cost, fast)
   * **Tier 2 (Cheap)**: `deepseek/deepseek-chat` (Low cost backup)
   * **Tier 3 (Free)**: `opencode/free-claude` (Emergency fallback)
4. In Discord, tell BananaBot to use this combo:
   ```
   /admin load model:hybrid-coder
   ```
BananaBot will now send all requests to `hybrid-coder`, and 9Router handles the automatic cascading behind the scenes!

---

## 🍌 Discord Bot Commands with 9Router

* **`/status`**:
  Displays model availability, active gateway route, and an instant clickable link to the **9Router Dashboard**.
* **`/models`**:
  Lists all models exposed by 9Router across all connected providers (local + cloud), complete with vision badges (`👁️`).
* **`/admin panel`**:
  Open the interactive admin panel to **change the router on the fly** without modifying `.env` or restarting BananaBot. Switch between 9Router Gateway and other backends, edit endpoint host and API keys, run connection tests, or revert to `.env` defaults directly.
* **`/admin load model:<model_id>`**:
  Sets the active route in BananaBot. Unlike local engines that reload heavy weights into VRAM, on 9Router this switches the upstream routing target instantly without wasting dummy completion tokens.
* **`/admin unload`**:
  Clears the active route in BananaBot without affecting 9Router's background providers.

---

## 🔒 Security Architecture & Token Protection

1. **Internal Docker Network Isolation**:
   In `compose.yaml`, BananaBot communicates with 9Router over the private internal bridge network (`http://9router:20128`). This connection is apikey-less, letting the bot communicate with 9Router without storing sensitive API keys in the bot environment.
2. **Protected Host UI Port**:
   Port `20128` on the host maps to an isolated internal UI port (`UI_PORT: 20129`). The web dashboard (`/dashboard`), login, and settings are fully accessible from your browser, but direct `/v1/*` inference endpoints are rejected with `403 Forbidden` unless authenticated by a valid session or authorized API key, preventing token theft from untrusted host processes or LAN requests.
3. **Keep 9Router Updated**: Ensure you run the latest release (`v0.5.35`+) to include all security patches.
