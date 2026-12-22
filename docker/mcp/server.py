"""
server.py — runs MCP servers that are started by a command, for BananaBot.

Runs inside the mcp container. Provides:
  - GET /run (WebSocket): the first message says what to start, {"name",
    "command", "args", "env"}. After it, every text frame is one line of the
    server's stdin or stdout. When the server stops by itself, a binary frame
    says why, then the socket closes. Closing the socket stops the server.
  - DELETE /servers/{name}: removes what a server downloaded and stored.
  - GET /health.

The servers are third-party code. Each runs as a user of its own, in a home
only that user can read, with nothing in its environment but what its own
configuration gives it. entrypoint.sh keeps them off every network but the
internet. This process is root so that it can switch to those users, and it
never opens a file a server could have written.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import signal
from collections import deque
from pathlib import Path
from typing import Any

from aiohttp import WSMsgType, web

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("mcp_worker")

PORT = 8000
SERVERS_DIR = Path("/servers")
FIRST_UID = 20000
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,50}$")
PATH = "/usr/local/bin:/usr/bin:/bin"
MAX_MESSAGE_BYTES = 16 * 1024 * 1024
STDERR_TAIL_LINES = 15
# Per run, so a noisy server can't fill the host's disk through Docker's logs.
MAX_LOGGED_LINES = 200

_locks: dict[str, asyncio.Lock] = {}
_running: dict[str, web.WebSocketResponse] = {}


def home_for(name: str) -> tuple[Path, int]:
    """A server's home and its user id. The home's owner is the record of
    which id is whose, so ids stay put across restarts."""
    home = SERVERS_DIR / name
    if not home.exists():
        uid = max([FIRST_UID - 1, *(d.stat().st_uid for d in SERVERS_DIR.iterdir())]) + 1
        home.mkdir(mode=0o700)
        (home / "tmp").mkdir(mode=0o700)
        os.chown(home / "tmp", uid, uid)
        os.chown(home, uid, uid)
    return home, home.stat().st_uid


def _pids_of(uid: int) -> list[int]:
    pids = []
    for entry in os.listdir("/proc"):
        try:
            if entry.isdigit() and os.stat(f"/proc/{entry}").st_uid == uid:
                pids.append(int(entry))
        except OSError:
            pass
    return pids


async def kill_all(uid: int) -> None:
    """Everything the server started, including what left its process group."""
    if uid < FIRST_UID:
        raise ValueError(f"{uid} is not an MCP server's user")
    for _ in range(100):
        pids = _pids_of(uid)
        if not pids:
            return
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        await asyncio.sleep(0.05)
    logger.warning(f"Processes of user {uid} are still there after being killed.")


def _as_user(home: Path, uid: int, env: dict[str, str]) -> dict[str, Any]:
    base = {"PATH": PATH, "HOME": str(home), "TMPDIR": str(home / "tmp"), "LANG": "C.UTF-8"}
    return {
        "env": {**base, **env}, "user": uid, "group": uid, "extra_groups": [],
        "umask": 0o077, "start_new_session": True,
    }


def _parse_start(spec: Any) -> tuple[str, str, list[str], dict[str, str]]:
    if not isinstance(spec, dict):
        raise ValueError("The first message must be an object.")
    name, command, args, env = (spec.get(k) for k in ("name", "command", "args", "env"))
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ValueError("'name' is not a valid server name.")
    if not isinstance(command, str) or not command:
        raise ValueError("'command' must be a non-empty string.")
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ValueError("'args' must be a list of strings.")
    if not isinstance(env, dict) or not all(isinstance(v, str) for v in env.values()):
        raise ValueError("'env' must be an object of strings.")
    return name, command, args, env


async def _run(ws: web.WebSocketResponse, name: str, command: str, args: list[str], env: dict[str, str]) -> str:
    """Run one server until it or the bot stops; why it stopped by itself, or ""."""
    if "/" not in command and shutil.which(command, path=env.get("PATH", PATH)) is None:
        return f"The command {command!r} is not available. uvx, npx, python and node are."
    home, uid = home_for(name)
    await kill_all(uid)
    try:
        # Through env, because only the server's own user may enter its home.
        proc = await asyncio.create_subprocess_exec(
            "env", "-C", str(home), "--", command, *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, limit=MAX_MESSAGE_BYTES, **_as_user(home, uid, env),
        )
    except (OSError, ValueError) as exc:
        return f"The command could not be started: {exc}"
    logger.info(f"{name}: started as user {uid}")
    tail: deque[str] = deque(maxlen=STDERR_TAIL_LINES)

    async def to_server() -> None:
        async for msg in ws:
            if msg.type is WSMsgType.TEXT:
                proc.stdin.write(msg.data.replace("\n", " ").encode() + b"\n")
                await proc.stdin.drain()

    async def from_server() -> None:
        while line := await proc.stdout.readline():
            if text := line.decode(errors="replace").strip():
                await ws.send_str(text)

    async def errors() -> None:
        logged = 0
        while chunk := await proc.stderr.read(8192):
            for line in chunk.decode(errors="replace").splitlines():
                line = "".join(c for c in line if c.isprintable())[:500]
                if not line:
                    continue
                tail.append(line)
                logged += 1
                if logged <= MAX_LOGGED_LINES:
                    logger.info(f"{name}: {line}")

    incoming, outgoing = asyncio.create_task(to_server()), asyncio.create_task(from_server())
    stderr = asyncio.create_task(errors())
    reason = ""
    try:
        done, _ = await asyncio.wait({incoming, outgoing}, return_when=asyncio.FIRST_COMPLETED)
        if not ws.closed and (outgoing in done or incoming.exception() is not None):
            await asyncio.wait({asyncio.ensure_future(proc.wait()), stderr}, timeout=2)
            too_long = outgoing in done and isinstance(outgoing.exception(), ValueError)
            reason = "It sent a message that is too long." if too_long else f"It stopped (exit code {proc.returncode})."
            if tail:
                reason += " " + " | ".join(tail)
    finally:
        for task in (incoming, outgoing, stderr):
            task.cancel()
        await asyncio.gather(incoming, outgoing, stderr, return_exceptions=True)
        await kill_all(uid)
        await proc.wait()
        logger.info(f"{name}: stopped")
    return reason


async def handle_run(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=MAX_MESSAGE_BYTES, heartbeat=30)
    await ws.prepare(request)
    try:
        name, command, args, env = _parse_start(await ws.receive_json(timeout=10))
    except (TypeError, ValueError, asyncio.TimeoutError) as exc:
        await ws.send_bytes(f"Refused: {exc}".encode())
        await ws.close()
        return ws
    # One run per server: a new one replaces what a restarted bot left behind.
    if (old := _running.get(name)) is not None:
        await old.close()
    async with _locks.setdefault(name, asyncio.Lock()):
        _running[name] = ws
        try:
            reason = await _run(ws, name, command, args, env)
            if reason and not ws.closed:
                await ws.send_bytes(reason.encode())
        except ConnectionError:
            pass  # the bot went away first
        finally:
            if _running.get(name) is ws:
                del _running[name]
            await ws.close()
    return ws


async def handle_delete(request: web.Request) -> web.Response:
    name = request.match_info["name"]
    if not NAME_RE.match(name):
        return web.json_response({"error": "Not a valid server name."}, status=400)
    if (old := _running.get(name)) is not None:
        await old.close()
    async with _locks.setdefault(name, asyncio.Lock()):
        home = SERVERS_DIR / name
        if home.exists():
            uid = home.stat().st_uid
            await kill_all(uid)
            # Emptied as its own user, so a link inside it can't lead anywhere else.
            proc = await asyncio.create_subprocess_exec(
                "find", str(home), "-mindepth", "1", "-delete", **_as_user(home, uid, {}),
            )
            await proc.wait()
            try:
                home.rmdir()
            except OSError as exc:
                return web.json_response({"error": str(exc)}, status=500)
    return web.json_response({"status": "ok"})


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({"status": "ok", "running": sorted(_running)})


def create_app() -> web.Application:
    app = web.Application()
    app.router.add_get("/run", handle_run)
    app.router.add_delete("/servers/{name}", handle_delete)
    app.router.add_get("/health", handle_health)
    return app


if __name__ == "__main__":
    web.run_app(create_app(), host="0.0.0.0", port=PORT, access_log=None)
