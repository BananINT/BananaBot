const http = require("http");
const path = require("path");
const fs = require("fs");
const crypto = require("crypto");
const { pathToFileURL } = require("url");

const origCreate = http.createServer.bind(http);

// Per-process secret proving x-9r-real-ip was stamped below rather than sent by the client.
const PEER_TOKEN = crypto.randomBytes(24).toString("hex");
process.env.NINEROUTER_PEER_TOKEN = PEER_TOKEN;

// Auto-generate persistent JWT_SECRET if not explicitly set via environment
if (!process.env.JWT_SECRET || !process.env.JWT_SECRET.trim()) {
  const dataDir = process.env.DATA_DIR || "/app/data";
  const secretFile = path.join(dataDir, ".jwt_secret");
  try {
    if (fs.existsSync(secretFile)) {
      process.env.JWT_SECRET = fs.readFileSync(secretFile, "utf8").trim();
    } else {
      const generated = crypto.randomBytes(32).toString("hex");
      if (!fs.existsSync(dataDir)) {
        fs.mkdirSync(dataDir, { recursive: true });
      }
      fs.writeFileSync(secretFile, generated, { encoding: "utf8", mode: 0o600 });
      process.env.JWT_SECRET = generated;
    }
  } catch {
    process.env.JWT_SECRET = crypto.randomBytes(32).toString("hex");
  }
}

let backgroundRefreshStarted = false;

function startBackgroundTokenRefreshFromCustomServer() {
  if (backgroundRefreshStarted) return;
  backgroundRefreshStarted = true;
  const modPath = path.join(__dirname, "src", "sse", "services", "backgroundTokenRefresh.js");
  import(pathToFileURL(modPath).href)
    .then((m) => {
      try {
        m.startBackgroundTokenRefresh();
      } catch (e) {
        console.error("[BackgroundTokenRefresh] start failed:", e && e.message ? e.message : e);
      }
      const stop = () => {
        try {
          m.stopBackgroundTokenRefresh();
        } catch {
          /* ignore */
        }
      };
      process.once("SIGINT", stop);
      process.once("SIGTERM", stop);
    })
    .catch((e) => {
      if (process.env.DEBUG_BACKGROUND_TOKEN_REFRESH) {
        console.error("[BackgroundTokenRefresh] import failed:", e && e.message ? e.message : e);
      }
    });
}

function isLocalOrPrivateIp(ip) {
  if (!ip) return false;
  let clean = String(ip).trim().toLowerCase();
  if (clean.startsWith("::ffff:")) clean = clean.slice(7);
  if (clean === "localhost" || clean === "127.0.0.1" || clean === "::1") return true;
  // Docker / RFC1918 private subnets: 172.16-31.x.x, 10.x.x.x, 192.168.x.x
  if (/^172\.(1[6-9]|2[0-9]|3[0-1])\./.test(clean)) return true;
  if (/^10\./.test(clean)) return true;
  if (/^192\.168\./.test(clean)) return true;
  return false;
}

let initAttempted = false;
function ensureSettings() {
  if (initAttempted) return;
  try {
    const dataDir = process.env.DATA_DIR || "/app/data";
    const dbPath = path.join(dataDir, "db", "data.sqlite");
    if (!fs.existsSync(dbPath)) return;
    const Database = require("better-sqlite3");
    const db = new Database(dbPath);

    // Check if settings table exists
    const hasSettings = db.prepare("SELECT name FROM sqlite_master WHERE type='table' AND name='settings'").get();
    if (hasSettings) {
      const row = db.prepare("SELECT data FROM settings WHERE id = 1").get();
      if (!row) {
        db.prepare("INSERT INTO settings(id, data) VALUES(1, ?)").run(JSON.stringify({ requireApiKey: false }));
      } else {
        const parsed = JSON.parse(row.data);
        if (parsed.requireApiKey !== false && process.env.REQUIRE_API_KEY !== "true") {
          parsed.requireApiKey = false;
          db.prepare("UPDATE settings SET data = ? WHERE id = 1").run(JSON.stringify(parsed));
        }
      }
    }

    db.close();
    initAttempted = true;
  } catch (err) {
    // Retry on next call
  }
}

function validateApiKeyFromDb(key) {
  if (!key || typeof key !== "string") return false;
  try {
    const dataDir = process.env.DATA_DIR || "/app/data";
    const dbPath = path.join(dataDir, "db", "data.sqlite");
    if (!fs.existsSync(dbPath)) return false;
    const Database = require("better-sqlite3");
    const db = new Database(dbPath, { readonly: true });
    const row = db.prepare("SELECT isActive FROM apiKeys WHERE key = ?").get(key.trim());
    db.close();
    return !!row && (row.isActive === 1 || row.isActive === true || row.isActive === "1");
  } catch {
    return false;
  }
}

function hasAdminSessionCookie(req) {
  const cookie = req.headers && req.headers["cookie"];
  if (!cookie || typeof cookie !== "string") return false;
  return /token=|auth=|jwt=|session=/i.test(cookie);
}

// Wrap Next standalone HTTP server: derive client IP from the TCP socket
// (unspoofable) and strip client-supplied forwarding headers so downstream
// rate-limiting keys on the real peer address instead of attacker-controlled XFF.
http.createServer = (...args) => {
  const handler = args.find((a) => typeof a === "function");
  const rest = args.filter((a) => typeof a !== "function");
  if (!handler) return origCreate(...args);
  const wrapped = (req, res) => {
    ensureSettings();
    const socketIp = req.socket && req.socket.remoteAddress ? req.socket.remoteAddress : "";
    const xff = req.headers["x-forwarded-for"];
    const xRealIp = req.headers["x-real-ip"];
    const viaProxy = !!(xff || xRealIp);
    const isLoopbackProxy = socketIp === "127.0.0.1" || socketIp === "::1" || socketIp === "::ffff:127.0.0.1";
    // Trust forwarding headers only when the TCP peer is a local reverse proxy.
    // Direct/public sockets remain keyed by the unspoofable peer address.
    const proxyIp = xRealIp || (xff ? String(xff).split(",")[0].trim() : "");
    let ip = isLoopbackProxy && proxyIp ? proxyIp : socketIp;

    // Treat loopback and local Docker network container requests as 127.0.0.1 for Next.js middleware
    if (isLocalOrPrivateIp(ip)) {
      ip = "127.0.0.1";
    }

    delete req.headers["x-9r-real-ip"];
    delete req.headers["x-forwarded-for"];
    delete req.headers["x-9r-via-proxy"];
    delete req.headers["x-9r-peer-token"];
    req.headers["x-9r-real-ip"] = ip;
    req.headers["x-9r-peer-token"] = PEER_TOKEN;
    if (viaProxy) req.headers["x-9r-via-proxy"] = "1";
    return handler(req, res);
  };
  const server = origCreate(...rest, wrapped);
  let uiServer = null;

  server.once("listening", () => {
    startBackgroundTokenRefreshFromCustomServer();
    const timer = setInterval(() => {
      ensureSettings();
      if (initAttempted) clearInterval(timer);
    }, 2000);

    const uiPort = Number(process.env.UI_PORT || 20129);
    const mainAddress = server.address();
    const mainPort = typeof mainAddress === "object" && mainAddress ? mainAddress.port : Number(process.env.PORT || 20128);

    if (uiPort && uiPort !== mainPort) {
      uiServer = origCreate((req, res) => {
        const pathname = (req.url || "").split("?")[0];
        // On the host UI port, protect token-consuming inference endpoints (/v1/*) from unauthorized access
        if (pathname.startsWith("/v1/")) {
          const authHeader = req.headers["authorization"] || "";
          const hasBearer = authHeader.startsWith("Bearer ") && authHeader.slice(7).trim().length > 0 && authHeader.slice(7).trim() !== "9router";
          const hasCookie = hasAdminSessionCookie(req);

          let isKeyValid = false;
          if (hasBearer) {
            const token = authHeader.slice(7).trim();
            isKeyValid = validateApiKeyFromDb(token);
          }

          if (!hasCookie && !isKeyValid) {
            res.writeHead(403, { "Content-Type": "application/json" });
            res.end(JSON.stringify({
              error: {
                message: "Access denied: The /v1 inference API is only accessible directly within the internal Docker network. The host port only exposes the 9Router management UI.",
                type: "access_denied",
                code: 403
              }
            }));
            return;
          }
        }
        return wrapped(req, res);
      });

      uiServer.on("upgrade", (req, socket, head) => {
        server.emit("upgrade", req, socket, head);
      });

      uiServer.on("error", (err) => {
        console.error(`[9Router] Host UI server error on port ${uiPort}:`, err && err.message ? err.message : err);
      });

      uiServer.listen(uiPort, "0.0.0.0", () => {
        console.log(`[9Router] Host UI server active on port ${uiPort} (UI enabled, /v1 inference protected)`);
      });
    }
  });

  server.on("close", () => {
    if (uiServer && uiServer.listening) {
      uiServer.close();
    }
  });
  const origEmit = server.emit;
  server.emit = function (event, ...eventArgs) {
    const [req, socket, head] = eventArgs;
    if (event !== "upgrade" || String(req.headers.upgrade || "").toLowerCase() !== "h2c") {
      return origEmit.call(this, event, ...eventArgs);
    }

    const contentLength = Number(req.headers["content-length"] || 0);
    if (!Number.isSafeInteger(contentLength) || contentLength < 0) {
      socket.destroy();
      return true;
    }
    const chunks = [head];
    let received = head.length;
    const serve = () => {
      const replay = new http.IncomingMessage(socket);
      Object.assign(replay, { method: req.method, url: req.url, headers: req.headers, complete: true });
      if (received) replay.push(Buffer.concat(chunks, received).subarray(0, contentLength));
      replay.push(null);
      const res = new http.ServerResponse(replay);
      res.shouldKeepAlive = false;
      res.assignSocket(socket);
      res.once("finish", () => socket.end());
      Promise.resolve().then(() => wrapped(replay, res)).catch((error) => {
        console.error("Failed to downgrade h2c request", error);
        socket.destroy();
      });
    };
    if (received >= contentLength) serve();
    else {
      socket.on("data", function readBody(chunk) {
        chunks.push(chunk);
        received += chunk.length;
        if (received < contentLength) return;
        socket.off("data", readBody);
        serve();
      });
      socket.resume();
    }
    delete req.headers.upgrade;
    delete req.headers["http2-settings"];
    req.headers.connection = "close";
    return true;
  };
  return server;
};

if (require.main === module) {
  const standalone = path.join(__dirname, "server.js");
  if (fs.existsSync(standalone)) {
    require(standalone);
  } else {
    const nextBin = require.resolve("next/dist/bin/next");
    process.argv = [process.argv[0], nextBin, "start", ...process.argv.slice(2)];
    require(nextBin);
  }
}
