"""
server.py — Lightweight, unprivileged Sandbox Execution Service for BananaBot.

Runs inside the bananabot_sandbox container.
Provides:
  - POST /execute: Run shell commands within a confined workspace directory with timeouts,
    process group cleanup, and real-time streaming authorization for uncommon hosts.
  - POST /files/read: Read file content with strict path traversal checks.
  - POST /files/write: Write/update files within a workspace.
  - POST /files/list: List directory trees within a workspace.
  - GET /workspaces: List all available persistent workspaces.
  - POST /workspaces/create: Create a new named workspace with optional description.
  - POST /workspaces/archive: Export a workspace as a zip archive for Discord attachment.
  - POST /network/resolve: Resolve an in-flight network authorization request.
  - GET /health: Health status and basic metrics.
"""
from __future__ import annotations

import asyncio
import base64
import fnmatch
import io
import ipaddress
import json
import logging
import os
import re
import signal
import socket
import pwd
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urlparse

from aiohttp import web

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("sandbox_server")

WORKSPACES_ROOT = Path(os.getenv("WORKSPACES_ROOT", "/workspaces")).resolve()
MAX_EXECUTION_TIMEOUT = int(os.getenv("MAX_EXECUTION_TIMEOUT", "120"))
DEFAULT_TIMEOUT = int(os.getenv("DEFAULT_TIMEOUT", "30"))
MAX_OUTPUT_BYTES = int(os.getenv("MAX_OUTPUT_BYTES", "51200"))  # 50 KB
MAX_FILE_RESULT_CHARS = 30_000
PROXY_PORT = int(os.getenv("PROXY_PORT", "8888"))

SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9_-][a-zA-Z0-9._-]*$")

# System packages. Commands run as sandboxuser and can't apt-get, and handing
# them root (sudo) would let them rewrite the iptables rules that force their
# traffic through the approval proxy. Instead the root control plane runs
# apt-get itself, from a command it builds out of validated package names
# only — no options, no shell — so what the model controls is *which* Debian
# packages, never how apt runs.
APT_PACKAGE_RE = re.compile(r"^[a-z0-9][a-z0-9+.-]+(:(amd64|arm64|i386|all))?$")
# Packages whose point is handing out root; installing one gives no root by
# itself, but there's no legitimate reason for code in here to want them.
APT_DENIED = frozenset({
    "sudo", "sudo-ldap", "doas", "opendoas", "pkexec", "policykit-1", "polkitd",
    "super", "calife", "really",
})
APT_TIMEOUT = 600  # a GUI/browser stack is a few hundred MB from a slow mirror
# On the workspaces volume, so a recreated container reinstalls them
# (_reinstall_system_packages) and "installs persist" holds for system
# packages too. Sandboxed code can write there, so every name read back goes
# through _validate_apt_packages again before root sees it.
SYSTEM_PACKAGES_FILE = ".system-packages"


def _validate_apt_packages(packages: Any) -> tuple[list[str], str]:
    """(names, "") for a usable list, or ([], why not)."""
    if not isinstance(packages, list) or not packages:
        return [], "'apt_packages' must be a non-empty list of package names"
    names: list[str] = []
    for raw in packages:
        name = str(raw).strip().lower() if isinstance(raw, str) else ""
        if not APT_PACKAGE_RE.match(name):
            return [], f"'{raw}' is not a Debian package name"
        if name.split(":")[0] in APT_DENIED:
            return [], f"'{name}' can't be installed in the sandbox"
        if name not in names:
            names.append(name)
    return names, ""


def _apt_command(packages: list[str]) -> str:
    """The one command the control plane runs as root for an install."""
    import shlex

    return (
        "apt-get update -qq && "
        "apt-get install -y -q --no-install-recommends -o DPkg::Lock::Timeout=120 "
        + " ".join(shlex.quote(p) for p in packages)
    )


def _record_system_packages(packages: list[str]) -> None:
    path = WORKSPACES_ROOT / SYSTEM_PACKAGES_FILE
    try:
        known = path.read_text().split() if path.exists() else []
        merged = known + [p for p in packages if p not in known]
        path.write_text("\n".join(merged) + "\n")
    except OSError as exc:
        logger.warning(f"Could not record installed system packages: {exc}")

DEFAULT_COMMON_HOSTS = {
    # GitHub & Git repos
    "github.com",
    "*.github.com",
    "raw.githubusercontent.com",
    "*.githubusercontent.com",
    "gist.github.com",
    "gist.githubusercontent.com",
    "gitlab.com",
    "*.gitlab.com",
    # PyPI / Python
    "pypi.org",
    "*.pypi.org",
    "pythonhosted.org",
    "*.pythonhosted.org",
    "files.pythonhosted.org",
    "pypi.python.org",
    # NPM / Node / JavaScript
    "npmjs.org",
    "*.npmjs.org",
    "npmjs.com",
    "*.npmjs.com",
    "registry.npmjs.org",
    "registry.yarnpkg.com",
    "yarnpkg.com",
    # Linux distros (apt-get packages)
    "deb.debian.org",
    "*.debian.org",
    "security.debian.org",
    "archive.ubuntu.com",
    "security.ubuntu.com",
    # Common web asset CDNs
    "cdnjs.cloudflare.com",
    "cdn.jsdelivr.net",
    "unpkg.com",
    # Rust / Cargo / Go
    "crates.io",
    "*.crates.io",
    "static.rust-lang.org",
    "sh.rustup.rs",
    "proxy.golang.org",
    "sum.golang.org",
    "go.dev",
    "dl.google.com",
    # Other package ecosystems and toolchains
    "nodejs.org",
    "*.nodejs.org",
    "rubygems.org",
    "*.rubygems.org",
    "repo.maven.apache.org",
    "repo1.maven.org",
    "conda.anaconda.org",
    "repo.anaconda.com",
    "download.pytorch.org",
    "huggingface.co",
    "*.huggingface.co",
    "*.hf.co",
    "astral.sh",
    "bun.sh",
    "deno.land",
    "dl.deno.land",
    "objects.githubusercontent.com",
    "codeload.github.com",
    # Common public data/reference sources
    "*.wikipedia.org",
    "*.wikimedia.org",
    "api.github.com",
    # DNS servers
    "1.1.1.1",
    "1.0.0.1",
    "8.8.8.8",
    "8.8.4.4",
    "9.9.9.9",
    # Nothing to approve: `public_addresses` turns these away.
    "localhost",
    "127.0.0.1",
}


async def public_addresses(host: str, port: int) -> list[str]:
    """The public addresses of `host`, empty when it only has private ones.

    The proxy runs as root, which the firewall lets use loopback, where the
    control API listens without a password. So whoever approved a name, what
    counts is where it leads, and the connection is made to the address
    checked here: a second lookup could answer something else.
    """
    found = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses = dict.fromkeys(str(entry[4][0]) for entry in found)
    return [a for a in addresses if (ip := ipaddress.ip_address(a.split("%")[0])).is_global and not ip.is_multicast]


def _sanitize_workspace_name(name: str) -> str:
    cleaned = name.strip().lstrip("./\\")
    if not cleaned or cleaned in (".", ".."):
        return "default"
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", cleaned)
    return cleaned or "default"


def _give_to_sandbox_user(path: Path) -> None:
    """Hand a path the root control plane created over to sandboxuser.

    Commands run as sandboxuser (see `_drop_to_sandbox_user`), so a workspace
    directory or file this process made as root would be readable but not
    writable by them: `curl -o` fails with exit 23 and `open(..., "w")` with
    EACCES. Every ancestor up to WORKSPACES_ROOT is handed over too, since
    `mkdir(parents=True)` may have created several at once. A no-op when not
    running as root (tests, local runs), where there is nothing to hand over.
    """
    if os.geteuid() != 0:
        return
    try:
        user = pwd.getpwnam("sandboxuser")
    except KeyError:
        return
    current = path
    while current != WORKSPACES_ROOT and WORKSPACES_ROOT in current.parents:
        try:
            os.chown(current, user.pw_uid, user.pw_gid)
        except OSError as exc:
            logging.getLogger(__name__).warning(f"Could not chown {current}: {exc}")
        current = current.parent


def _get_workspace_dir(name: str) -> Path:
    ws_name = _sanitize_workspace_name(name)
    target = (WORKSPACES_ROOT / ws_name).resolve()
    # Path traversal validation
    try:
        target.relative_to(WORKSPACES_ROOT)
    except ValueError:
        raise web.HTTPForbidden(reason="Invalid workspace path (traversal attempt detected).")
    target.mkdir(parents=True, exist_ok=True)
    _give_to_sandbox_user(target)
    return target


def _resolve_safe_file_path(ws_dir: Path, rel_path: str) -> Path:
    # Strip leading slashes to prevent root escapes
    clean_rel = rel_path.strip().lstrip("/")
    target = (ws_dir / clean_rel).resolve()
    try:
        target.relative_to(ws_dir)
    except ValueError:
        raise web.HTTPForbidden(reason="Invalid file path (traversal attempt detected).")
    return target


# ── Network Security Proxy ───────────────────────────────────────────────────

class NetworkSecurityProxy:
    """In-process asynchronous HTTP/CONNECT forward proxy.

    Intercepts outbound HTTP/HTTPS requests from commands in the sandbox.
    Only ever connects to public addresses, and permits common hosts without
    prompting.
    When an uncommon host is contacted:
      1. Holds the connection open in-flight.
      2. Dispatches an auth_request event to any registered listeners (e.g. streaming /execute).
      3. Awaits approval (via /network/resolve from BananaBot Discord reaction).
      4. If approved: connects upstream, completes handshake, and the packet goes through!
      5. If denied/timed out: rejects with 403 Forbidden.
    """

    def __init__(self, port: int = PROXY_PORT) -> None:
        self.port = port
        self.server: Optional[asyncio.Server] = None
        self.session_authorized_hosts: set[str] = set()
        self.pending_authorizations: dict[str, asyncio.Future[bool]] = {}
        self.auth_listeners: set[Callable[[dict[str, Any]], Awaitable[None]]] = set()

    def normalize_host(self, host_str: str) -> str:
        cleaned = host_str.strip().lower()
        if "://" in cleaned:
            parsed = urlparse(cleaned)
            cleaned = parsed.netloc or parsed.path
        if ":" in cleaned:
            cleaned = cleaned.split(":")[0]
        return cleaned.strip("/.")

    def is_host_allowed(self, host_str: str) -> bool:
        host = self.normalize_host(host_str)
        if not host:
            return True

        if host in self.session_authorized_hosts:
            return True

        for pattern in DEFAULT_COMMON_HOSTS:
            if pattern == host or fnmatch.fnmatch(host, pattern):
                return True

        return False

    def authorize_host(self, host_str: str) -> None:
        host = self.normalize_host(host_str)
        if host:
            self.session_authorized_hosts.add(host)
            logger.info(f"[SECURITY PROXY] Host authorized: '{host}'")

    def reset_session(self) -> None:
        if self.session_authorized_hosts:
            logger.info(f"[SECURITY PROXY] Resetting session authorized hosts: {self.session_authorized_hosts}")
            self.session_authorized_hosts.clear()
        for fut in list(self.pending_authorizations.values()):
            if not fut.done():
                fut.set_result(False)
        self.pending_authorizations.clear()

    def resolve_auth(self, auth_id: str, approved: bool) -> bool:
        fut = self.pending_authorizations.get(auth_id)
        if fut is not None:
            if not fut.done():
                fut.set_result(approved)
            return True
        return False

    async def start(self) -> None:
        if self.server is not None:
            return
        try:
            self.server = await asyncio.start_server(
                self._handle_client,
                host="127.0.0.1",
                port=self.port,
            )
            logger.info(f"[SECURITY PROXY] Running on 127.0.0.1:{self.port}")
        except Exception as exc:
            logger.warning(f"[SECURITY PROXY] Could not start proxy on port {self.port}: {exc}")

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
            self.server = None
        self.reset_session()

    @staticmethod
    async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                data = await reader.read(65536)
                if not data:
                    break
                writer.write(data)
                await writer.drain()
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            pass
        except Exception as exc:
            logger.debug(f"[SECURITY PROXY] Pipe exception: {exc}")
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    @staticmethod
    async def _refuse(writer: asyncio.StreamWriter, why: str) -> None:
        body = f"[SANDBOX SECURITY] {why}\r\n".encode()
        try:
            writer.write(
                b"HTTP/1.1 403 Forbidden\r\n"
                b"Content-Type: text/plain\r\n"
                b"Content-Length: " + str(len(body)).encode() + b"\r\n"
                b"Connection: close\r\n\r\n" + body
            )
            await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()

    @staticmethod
    async def _connect(addresses: list[str], port: int) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """The first of `addresses` that answers (IPv6 often has no route here)."""
        for address in addresses[:-1]:
            try:
                return await asyncio.wait_for(asyncio.open_connection(address, port), timeout=4.0)
            except (OSError, asyncio.TimeoutError):
                continue
        return await asyncio.open_connection(addresses[-1], port)

    async def _handle_client(
        self,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        target_host = ""
        target_port = 80
        is_connect = False
        raw_header_data = b""

        try:
            line_bytes = await client_reader.readline()
            if not line_bytes:
                client_writer.close()
                return

            req_line = line_bytes.decode("latin1", errors="replace").strip()
            parts = req_line.split()
            if len(parts) < 2:
                client_writer.close()
                return

            method, raw_target = parts[0].upper(), parts[1]
            headers: dict[str, str] = {}
            raw_headers = [line_bytes]

            while True:
                header_line = await client_reader.readline()
                if not header_line or header_line in (b"\r\n", b"\n"):
                    break
                raw_headers.append(header_line)
                decoded_header = header_line.decode("latin1", errors="replace").strip()
                if ":" in decoded_header:
                    h_key, h_val = decoded_header.split(":", 1)
                    headers[h_key.strip().lower()] = h_val.strip()

            raw_header_data = b"".join(raw_headers)

            if method == "CONNECT":
                is_connect = True
                if ":" in raw_target:
                    host_part, port_str = raw_target.split(":", 1)
                    target_host = host_part
                    target_port = int(port_str) if port_str.isdigit() else 443
                else:
                    target_host = raw_target
                    target_port = 443
            else:
                host_hdr = headers.get("host", "")
                if host_hdr:
                    if ":" in host_hdr:
                        host_part, port_str = host_hdr.split(":", 1)
                        target_host = host_part
                        target_port = int(port_str) if port_str.isdigit() else 80
                    else:
                        target_host = host_hdr
                        target_port = 80
                elif raw_target.startswith(("http://", "https://")):
                    parsed = urlparse(raw_target)
                    target_host = parsed.hostname or ""
                    target_port = parsed.port or (443 if parsed.scheme == "https" else 80)

            target_host = self.normalize_host(target_host)
            if not target_host:
                client_writer.close()
                return

            # Check authorization
            is_allowed = self.is_host_allowed(target_host)
            if not is_allowed:
                logger.info(
                    f"[SECURITY PROXY] Intercepted uncommon host '{target_host}:{target_port}'. Pausing for authorization..."
                )
                auth_id = uuid.uuid4().hex[:8]
                loop = asyncio.get_running_loop()
                fut: asyncio.Future[bool] = loop.create_future()
                self.pending_authorizations[auth_id] = fut

                event = {
                    "type": "auth_request",
                    "auth_id": auth_id,
                    "host": target_host,
                    "port": target_port,
                }
                for listener in list(self.auth_listeners):
                    try:
                        await listener(event)
                    except Exception as err:
                        logger.debug(f"[SECURITY PROXY] Error dispatching to listener: {err}")

                try:
                    # In-flight wait for approval from Discord reaction
                    approved = await asyncio.wait_for(fut, timeout=60.0)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    approved = False
                finally:
                    self.pending_authorizations.pop(auth_id, None)

                if approved:
                    self.authorize_host(target_host)
                    is_allowed = True
                    logger.info(f"[SECURITY PROXY] Host '{target_host}' approved! Resuming connection in-flight.")
                else:
                    logger.warning(f"[SECURITY PROXY] Host '{target_host}' denied or timed out. Terminating connection.")

            if not is_allowed:
                await self._refuse(
                    client_writer, f"Access to uncommon host '{target_host}' is blocked. Authorization required.",
                )
                return

            # Connect upstream and pipe traffic ("the packet goes through")
            try:
                async with asyncio.timeout(15.0):
                    addresses = await public_addresses(target_host, target_port)
                    if not addresses:
                        logger.warning(f"[SECURITY PROXY] '{target_host}' has no public address. Refused.")
                        await self._refuse(
                            client_writer,
                            f"'{target_host}' is not a public address, and the sandbox only reaches the public internet.",
                        )
                        return
                    up_reader, up_writer = await self._connect(addresses, target_port)
            except Exception as up_exc:
                logger.warning(f"[SECURITY PROXY] Upstream connect to {target_host}:{target_port} failed: {up_exc}")
                if is_connect:
                    client_writer.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
                    await client_writer.drain()
                client_writer.close()
                return

            if is_connect:
                client_writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                await client_writer.drain()
            else:
                # Forward the initial HTTP request line and headers
                up_writer.write(raw_header_data)
                up_writer.write(b"\r\n")
                await up_writer.drain()

            # Bidirectional forwarding
            await asyncio.gather(
                self._pipe(client_reader, up_writer),
                self._pipe(up_reader, client_writer),
                return_exceptions=True,
            )

        except Exception as exc:
            logger.debug(f"[SECURITY PROXY] Client handling exception: {exc}")
        finally:
            try:
                client_writer.close()
                await client_writer.wait_closed()
            except Exception:
                pass


security_proxy = NetworkSecurityProxy()


def _drop_to_sandbox_user() -> None:
    """The HTTP/proxy control plane stays privileged; submitted code does not."""
    user = pwd.getpwnam("sandboxuser")
    os.setgroups([])
    os.setgid(user.pw_gid)
    os.setuid(user.pw_uid)


# ── HTTP Handlers ─────────────────────────────────────────────────────────────

async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({
        "status": "healthy",
        "workspaces_root": str(WORKSPACES_ROOT),
        "uid": os.getuid(),
        "gid": os.getgid(),
        "proxy_port": security_proxy.port,
        "authorized_hosts_count": len(security_proxy.session_authorized_hosts),
        "time": time.time(),
    })


async def handle_network_resolve(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    auth_id = data.get("auth_id", "").strip()
    approved = bool(data.get("approved", False))
    if not auth_id:
        return web.json_response({"error": "Missing 'auth_id' parameter"}, status=400)

    resolved = security_proxy.resolve_auth(auth_id, approved)
    return web.json_response({"status": "ok", "auth_id": auth_id, "resolved": resolved, "approved": approved})


_execution_lock = asyncio.Lock()


async def handle_execute(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    apt_packages: list[str] = []
    if "apt_packages" in data:
        apt_packages, problem = _validate_apt_packages(data.get("apt_packages"))
        if problem:
            return web.json_response({"error": problem}, status=400)
        command = _apt_command(apt_packages)
    else:
        command = data.get("command", "").strip()
    if not command:
        return web.json_response({"error": "Missing 'command' parameter"}, status=400)

    workspace = data.get("workspace", "default")
    timeout = min(int(data.get("timeout", DEFAULT_TIMEOUT)), APT_TIMEOUT if apt_packages else MAX_EXECUTION_TIMEOUT)
    if timeout <= 0:
        timeout = DEFAULT_TIMEOUT

    # One command at a time: approvals live in the one proxy every command goes
    # through, so two at once would share (or cancel) each other's.
    async with _execution_lock:
        if request.transport is None or request.transport.is_closing():
            # The bot gave up while this waited its turn: don't run it unseen.
            return web.json_response({"error": "Cancelled while waiting"}, status=499)
        return await _execute(request, data, command, workspace, timeout, apt_packages)


async def _execute(
    request: web.Request, data: dict[str, Any], command: str, workspace: str, timeout: int, apt_packages: list[str],
) -> web.StreamResponse:
    # Authorizations belong to exactly one execution. Starting a command
    # clears the previous command's approvals before applying the bot's
    # current approved list.
    security_proxy.reset_session()
    # Pre-authorized hosts provided with this execute request
    allowed_hosts = data.get("allowed_hosts", [])
    if isinstance(allowed_hosts, list):
        for h in allowed_hosts:
            if isinstance(h, str) and h:
                security_proxy.authorize_host(h)

    # Check if caller wants streaming ndjson output
    is_stream = (request.headers.get("Accept") == "application/x-ndjson") or (request.query.get("stream") == "true")

    ws_dir = _get_workspace_dir(workspace)

    # Subprocess environment routes all HTTP/HTTPS through the security proxy
    proxy_url = f"http://127.0.0.1:{security_proxy.port}"
    # Commands run unprivileged, so installs go to the workspace (which is
    # also $HOME and persists): pip falls back to a user install on its own
    # (~/.local; PIP_USER is left unset so venvs keep working), npm's
    # global prefix is moved under it, and both bin dirs come first on PATH
    # so whatever was installed is runnable straight away.
    user_bins = f"{ws_dir}/.local/bin:{ws_dir}/.npm-global/bin:{ws_dir}/node_modules/.bin"
    env = {
        "PATH": f"{user_bins}:" + os.getenv("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(ws_dir),
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PYTHONUSERBASE": f"{ws_dir}/.local",
        "NPM_CONFIG_PREFIX": f"{ws_dir}/.npm-global",
        "npm_config_prefix": f"{ws_dir}/.npm-global",
        "MPLBACKEND": "Agg",
        "MATPLOTLIBRC": "/app/matplotlibrc",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "USER": "sandboxuser",
        "WORKSPACE": str(ws_dir),
        "HTTP_PROXY": proxy_url,
        "HTTPS_PROXY": proxy_url,
        "ALL_PROXY": proxy_url,
        "http_proxy": proxy_url,
        "https_proxy": proxy_url,
        "all_proxy": proxy_url,
        "NO_PROXY": "localhost,127.0.0.1",
        "no_proxy": "localhost,127.0.0.1",
    }
    if apt_packages:
        # Root's own apt run: system paths, root's home, no prompts. Still
        # through the proxy, so the same host approvals apply.
        env.update(
            PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            HOME="/root",
            USER="root",
            DEBIAN_FRONTEND="noninteractive",
        )

    logger.info(f"Executing in '{workspace}' (timeout={timeout}s, stream={is_stream}): {command[:80]}")
    start_time = time.monotonic()

    stream_resp: Optional[web.StreamResponse] = None
    if is_stream:
        stream_resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={"Content-Type": "application/x-ndjson", "Cache-Control": "no-cache"},
        )
        await stream_resp.prepare(request)

        async def _stream_auth_listener(event: dict[str, Any]) -> None:
            if stream_resp is not None:
                try:
                    await stream_resp.write(json.dumps(event).encode("utf-8") + b"\n")
                except Exception as err:
                    logger.debug(f"Failed to stream auth event: {err}")

        security_proxy.auth_listeners.add(_stream_auth_listener)

    try:
        process = await asyncio.create_subprocess_shell(
            command,
            cwd=str(ws_dir),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            preexec_fn=None if apt_packages else _drop_to_sandbox_user,
        )

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                process.communicate(),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            duration = time.monotonic() - start_time
            timeout_data = {
                "exit_code": -1,
                "stdout": "",
                "stderr": f"Execution timed out after {timeout:.1f} seconds.",
                "duration": round(duration, 3),
                "timed_out": True,
            }
            if is_stream and stream_resp is not None:
                await stream_resp.write(json.dumps({"type": "result", **timeout_data}).encode("utf-8") + b"\n")
                return stream_resp
            return web.json_response(timeout_data)

    except Exception as exc:
        logger.error(f"Failed to spawn process: {exc}")
        err_data = {
            "exit_code": -1,
            "stdout": "",
            "stderr": f"Failed to execute command: {exc}",
            "duration": round(time.monotonic() - start_time, 3),
            "timed_out": False,
        }
        if is_stream and stream_resp is not None:
            await stream_resp.write(json.dumps({"type": "result", **err_data}).encode("utf-8") + b"\n")
            return stream_resp
        return web.json_response(err_data)

    finally:
        if is_stream:
            security_proxy.auth_listeners.discard(_stream_auth_listener)

    duration = time.monotonic() - start_time
    stdout_text = stdout_bytes.decode("utf-8", errors="replace")
    stderr_text = stderr_bytes.decode("utf-8", errors="replace")

    truncated = False
    if len(stdout_text) > MAX_OUTPUT_BYTES:
        stdout_text = stdout_text[:MAX_OUTPUT_BYTES] + f"\n... [Output truncated at {MAX_OUTPUT_BYTES} chars]"
        truncated = True
    if len(stderr_text) > MAX_OUTPUT_BYTES:
        stderr_text = stderr_text[:MAX_OUTPUT_BYTES] + f"\n... [Output truncated at {MAX_OUTPUT_BYTES} chars]"
        truncated = True

    if apt_packages and process.returncode == 0:
        _record_system_packages(apt_packages)

    result_data = {
        "exit_code": process.returncode,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "duration": round(duration, 3),
        "truncated": truncated,
        "timed_out": False,
    }

    if is_stream and stream_resp is not None:
        await stream_resp.write(json.dumps({"type": "result", **result_data}).encode("utf-8") + b"\n")
        return stream_resp

    return web.json_response(result_data)


async def handle_read_file(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    path_str = data.get("path", "").strip()
    if not path_str:
        return web.json_response({"error": "Missing 'path' parameter"}, status=400)

    workspace = data.get("workspace", "default")
    ws_dir = _get_workspace_dir(workspace)
    target = _resolve_safe_file_path(ws_dir, path_str)

    if not target.exists():
        return web.json_response({"error": f"File '{path_str}' not found in workspace '{workspace}'"}, status=404)
    if not target.is_file():
        return web.json_response({"error": f"Path '{path_str}' is a directory, not a file"}, status=400)

    try:
        offset = max(1, int(data.get("offset", 1)))
        limit = max(1, int(data.get("limit", 2_000)))
        max_chars = min(MAX_FILE_RESULT_CHARS, max(100, int(data.get("max_chars", MAX_FILE_RESULT_CHARS))))
        part = await asyncio.to_thread(_read_lines, target, offset, limit, max_chars)
        return web.json_response({"path": path_str, "workspace": workspace, "size": target.stat().st_size, **part})
    except Exception as exc:
        return web.json_response({"error": f"Failed to read file: {exc}"}, status=500)


def _read_lines(target: Path, offset: int, limit: int, max_chars: int) -> dict[str, Any]:
    """Whole lines from line `offset` on, within `limit` lines and `max_chars`.

    Never holds more than `max_chars` of the file at once, so its size doesn't
    matter. A single line longer than that is `cut`.
    """
    lines: list[str] = []
    used, number, next_offset, cut = 0, 0, None, False
    with open(target, "r", encoding="utf-8", errors="replace", newline="") as f:
        while piece := f.readline(max_chars + 1):
            number += 1
            whole = piece.endswith(("\n", "\r")) or len(piece) <= max_chars
            rest = piece
            while not whole and rest and not rest.endswith(("\n", "\r")):
                rest = f.readline(max_chars + 1)
            if number < offset:
                continue
            if len(lines) >= limit or (lines and used + len(piece) > max_chars):
                next_offset = number
                break
            if len(piece) > max_chars:
                piece, cut = piece[:max_chars], True
            lines.append(piece)
            used += len(piece)
            if cut:
                next_offset = number + 1 if f.read(1) else None
                break
    return {"content": "".join(lines), "next_offset": next_offset, "cut": cut}


async def handle_download_file(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    path_str = data.get("path", "").strip()
    if not path_str:
        return web.json_response({"error": "Missing 'path' parameter"}, status=400)

    workspace = data.get("workspace", "default")
    ws_dir = _get_workspace_dir(workspace)
    target = _resolve_safe_file_path(ws_dir, path_str)

    if not target.exists():
        return web.json_response({"error": f"File '{path_str}' not found in workspace '{workspace}'"}, status=404)
    if not target.is_file():
        return web.json_response({"error": f"Path '{path_str}' is a directory, not a file"}, status=400)

    try:
        data_bytes = target.read_bytes()
        return web.Response(
            body=data_bytes,
            content_type="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="{target.name}"'
            },
        )
    except Exception as exc:
        return web.json_response({"error": f"Failed to read file bytes: {exc}"}, status=500)


async def handle_write_file(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except web.HTTPRequestEntityTooLarge:
        raise
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    path_str = data.get("path", "").strip()
    content = data.get("content", "")
    if not path_str:
        return web.json_response({"error": "Missing 'path' parameter"}, status=400)

    workspace = data.get("workspace", "default")
    append = bool(data.get("append", False))
    encoding = str(data.get("encoding", "utf-8")).lower().strip()
    ws_dir = _get_workspace_dir(workspace)
    target = _resolve_safe_file_path(ws_dir, path_str)

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if encoding == "base64":
            raw_bytes = base64.b64decode(content)
            mode = "ab" if append else "wb"
            with open(target, mode) as f:
                f.write(raw_bytes)
            bytes_written = len(raw_bytes)
        else:
            mode = "a" if append else "w"
            with open(target, mode, encoding="utf-8") as f:
                f.write(content)
            bytes_written = len(content.encode("utf-8"))
        _give_to_sandbox_user(target)

        return web.json_response({
            "status": "ok",
            "path": path_str,
            "workspace": workspace,
            "bytes_written": bytes_written,
            "size": target.stat().st_size,
        })
    except Exception as exc:
        return web.json_response({"error": f"Failed to write file: {exc}"}, status=500)


IGNORED_DIR_NAMES: set[str] = {
    "node_modules",
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    ".cache",
    ".npm",
    ".cargo",
    "dist",
    "build",
}


async def handle_list_files(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        data = {}

    rel_dir = data.get("path", ".").strip()
    workspace = data.get("workspace", "default")
    recursive = bool(data.get("recursive", False))
    max_entries = 300

    ws_dir = _get_workspace_dir(workspace)
    target = _resolve_safe_file_path(ws_dir, rel_dir)

    if not target.exists():
        return web.json_response({"error": f"Path '{rel_dir}' not found in workspace '{workspace}'"}, status=404)
    if not target.is_dir():
        return web.json_response({"error": f"Path '{rel_dir}' is a file, not a directory"}, status=400)

    entries = []
    try:
        if recursive:
            for root, dirs, files in os.walk(target):
                # In-place directory pruning so ignored directories are never traversed
                dirs[:] = [
                    d for d in dirs
                    if d not in IGNORED_DIR_NAMES and not (d.startswith(".") and not rel_dir.startswith("."))
                ]
                root_path = Path(root)
                for d in dirs:
                    d_path = root_path / d
                    entries.append({
                        "name": d,
                        "path": str(d_path.relative_to(ws_dir)),
                        "type": "directory",
                        "size": 0,
                        "modified": d_path.stat().st_mtime if d_path.exists() else 0,
                    })
                    if len(entries) >= max_entries:
                        break
                if len(entries) >= max_entries:
                    break

                for f in files:
                    if f.startswith(".") and not rel_dir.startswith("."):
                        continue
                    f_path = root_path / f
                    try:
                        st = f_path.stat()
                        sz, mt = st.st_size, st.st_mtime
                    except Exception:
                        sz, mt = 0, 0
                    entries.append({
                        "name": f,
                        "path": str(f_path.relative_to(ws_dir)),
                        "type": "file",
                        "size": sz,
                        "modified": mt,
                    })
                    if len(entries) >= max_entries:
                        break
                if len(entries) >= max_entries:
                    break
        else:
            for item in target.iterdir():
                if item.name.startswith(".") and not rel_dir.startswith("."):
                    continue
                stat = item.stat()
                entries.append({
                    "name": item.name,
                    "path": str(item.relative_to(ws_dir)),
                    "type": "directory" if item.is_dir() else "file",
                    "size": stat.st_size if item.is_file() else 0,
                    "modified": stat.st_mtime,
                })
                if len(entries) >= max_entries:
                    break
    except Exception as exc:
        return web.json_response({"error": f"Failed to list directory: {exc}"}, status=500)

    return web.json_response({
        "workspace": workspace,
        "path": rel_dir,
        "entries": sorted(entries, key=lambda e: (e["type"] != "directory", e["path"])),
    })


async def handle_list_workspaces(request: web.Request) -> web.Response:
    WORKSPACES_ROOT.mkdir(parents=True, exist_ok=True)
    results = []

    for item in WORKSPACES_ROOT.iterdir():
        if item.is_dir() and not item.name.startswith("."):
            desc = ""
            meta_file = item / "workspace.json"
            if meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    desc = meta.get("description", "")
                except Exception:
                    pass

            file_count = sum(1 for f in item.rglob("*") if f.is_file() and not any(p.startswith(".") for p in f.parts))
            results.append({
                "name": item.name,
                "description": desc,
                "file_count": file_count,
                "modified": item.stat().st_mtime,
            })

    results.sort(key=lambda x: x["name"])
    return web.json_response({"workspaces": results})


async def handle_create_workspace(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    name = data.get("name", "").strip()
    description = data.get("description", "").strip()
    if not name:
        return web.json_response({"error": "Missing 'name' parameter"}, status=400)

    ws_dir = _get_workspace_dir(name)
    meta_file = ws_dir / "workspace.json"
    meta = {
        "name": ws_dir.name,
        "description": description,
        "created_at": time.time(),
        "created_by": data.get("created_by", "user"),
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _give_to_sandbox_user(meta_file)

    return web.json_response({
        "status": "created",
        "workspace": ws_dir.name,
        "description": description,
    })


async def handle_archive_workspace(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        data = {}

    workspace = data.get("workspace", "default")
    ws_dir = _get_workspace_dir(workspace)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in ws_dir.rglob("*"):
            if file_path.is_file():
                arcname = str(file_path.relative_to(ws_dir))
                zf.write(file_path, arcname=arcname)

    buf.seek(0)
    zip_bytes = buf.getvalue()

    return web.Response(
        body=zip_bytes,
        content_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{ws_dir.name}.zip"'
        }
    )


async def _reinstall_system_packages() -> None:
    path = WORKSPACES_ROOT / SYSTEM_PACKAGES_FILE
    try:
        recorded = path.read_text().split() if path.exists() else []
    except OSError:
        return
    packages = [p for p in recorded if not _validate_apt_packages([p])[1]]
    if not packages or os.geteuid() != 0:
        return
    logger.info(f"Reinstalling {len(packages)} recorded system package(s) in the background.")
    process = await asyncio.create_subprocess_shell(
        _apt_command(packages),
        env={
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME": "/root",
            "DEBIAN_FRONTEND": "noninteractive",
        },
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    _, err = await process.communicate()
    if process.returncode:
        logger.warning(f"Reinstalling system packages failed: {err.decode(errors='replace')[-500:]}")


async def _on_startup_proxy(app: web.Application) -> None:
    await security_proxy.start()
    # Background: a slow mirror mustn't hold up the control plane.
    app["system_packages"] = asyncio.create_task(_reinstall_system_packages())


async def _on_cleanup_proxy(app: web.Application) -> None:
    await security_proxy.stop()


def create_app() -> web.Application:
    # BananaBot enforces its persisted attachment limit before uploading.
    # Avoid a separate transport cap that would break larger/unlimited imports.
    app = web.Application(client_max_size=0)
    app.on_startup.append(_on_startup_proxy)
    app.on_cleanup.append(_on_cleanup_proxy)

    app.router.add_get("/health", handle_health)
    app.router.add_post("/execute", handle_execute)
    app.router.add_post("/files/read", handle_read_file)
    app.router.add_post("/files/download", handle_download_file)
    app.router.add_post("/files/write", handle_write_file)
    app.router.add_post("/files/list", handle_list_files)
    app.router.add_get("/workspaces", handle_list_workspaces)
    app.router.add_post("/workspaces/create", handle_create_workspace)
    app.router.add_post("/workspaces/archive", handle_archive_workspace)

    # Only the bot resolves an in-flight approval; there is intentionally no
    # endpoint for pre-authorizing/resetting hosts from arbitrary HTTP callers.
    app.router.add_post("/network/resolve", handle_network_resolve)
    return app


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    logger.info(f"Starting Sandbox Execution Server on port {port}, workspaces root: {WORKSPACES_ROOT}")
    app = create_app()
    web.run_app(app, host="0.0.0.0", port=port, access_log=logger)
