"""
server.py — Lightweight, unprivileged Sandbox Execution Service for BananaBot.

Runs inside the bananabot_sandbox container.
Provides:
  - POST /execute: Run shell commands within a confined workspace directory with timeouts & process group cleanup.
  - POST /files/read: Read file content with strict path traversal checks.
  - POST /files/write: Write/update files within a workspace.
  - POST /files/list: List directory trees within a workspace.
  - GET /workspaces: List all available persistent workspaces.
  - POST /workspaces/create: Create a new named workspace with optional description.
  - POST /workspaces/archive: Export a workspace as a zip archive for Discord attachment.
  - GET /health: Health status and basic metrics.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import signal
import time
import zipfile
from pathlib import Path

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
MAX_FILE_READ_BYTES = int(os.getenv("MAX_FILE_READ_BYTES", "1048576"))  # 1 MB

SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9_-][a-zA-Z0-9._-]*$")


def _sanitize_workspace_name(name: str) -> str:
    cleaned = name.strip().lstrip("./\\")
    if not cleaned or cleaned in (".", ".."):
        return "default"
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", cleaned)
    return cleaned or "default"


def _get_workspace_dir(name: str) -> Path:
    ws_name = _sanitize_workspace_name(name)
    target = (WORKSPACES_ROOT / ws_name).resolve()
    # Path traversal validation
    try:
        target.relative_to(WORKSPACES_ROOT)
    except ValueError:
        raise web.HTTPForbidden(reason="Invalid workspace path (traversal attempt detected).")
    target.mkdir(parents=True, exist_ok=True)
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


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({
        "status": "healthy",
        "workspaces_root": str(WORKSPACES_ROOT),
        "uid": os.getuid(),
        "gid": os.getgid(),
        "time": time.time(),
    })


async def handle_execute(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    command = data.get("command", "").strip()
    if not command:
        return web.json_response({"error": "Missing 'command' parameter"}, status=400)

    workspace = data.get("workspace", "default")
    timeout = min(int(data.get("timeout", DEFAULT_TIMEOUT)), MAX_EXECUTION_TIMEOUT)
    if timeout <= 0:
        timeout = DEFAULT_TIMEOUT

    ws_dir = _get_workspace_dir(workspace)

    # Sanitize environment variables passed to the subprocess
    env = {
        "PATH": os.getenv("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(ws_dir),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "USER": "sandboxuser",
        "WORKSPACE": str(ws_dir),
    }

    logger.info(f"Executing in '{workspace}' (timeout={timeout}s): {command[:80]}")
    start_time = time.monotonic()

    # Launch subprocess with its own process group (start_new_session=True)
    # so we can kill all child threads/processes cleanly on timeout.
    try:
        process = await asyncio.create_subprocess_shell(
            command,
            cwd=str(ws_dir),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                process.communicate(),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            try:
                # Terminate the whole process group
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            duration = time.monotonic() - start_time
            return web.json_response({
                "exit_code": -1,
                "stdout": "",
                "stderr": f"Execution timed out after {timeout:.1f} seconds.",
                "duration": round(duration, 3),
                "timed_out": True,
            })

    except Exception as exc:
        logger.error(f"Failed to spawn process: {exc}")
        return web.json_response({
            "exit_code": -1,
            "stdout": "",
            "stderr": f"Failed to execute command: {exc}",
            "duration": round(time.monotonic() - start_time, 3),
            "timed_out": False,
        })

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

    return web.json_response({
        "exit_code": process.returncode,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "duration": round(duration, 3),
        "truncated": truncated,
        "timed_out": False,
    })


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

    file_size = target.stat().st_size
    if file_size > MAX_FILE_READ_BYTES:
        return web.json_response({
            "error": f"File size ({file_size} bytes) exceeds maximum limit ({MAX_FILE_READ_BYTES} bytes)"
        }, status=413)

    try:
        content = target.read_text(encoding="utf-8", errors="replace")
        return web.json_response({
            "path": path_str,
            "workspace": workspace,
            "size": file_size,
            "content": content,
        })
    except Exception as exc:
        return web.json_response({"error": f"Failed to read file: {exc}"}, status=500)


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
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    path_str = data.get("path", "").strip()
    content = data.get("content", "")
    if not path_str:
        return web.json_response({"error": "Missing 'path' parameter"}, status=400)

    workspace = data.get("workspace", "default")
    append = bool(data.get("append", False))
    ws_dir = _get_workspace_dir(workspace)
    target = _resolve_safe_file_path(ws_dir, path_str)

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with open(target, mode, encoding="utf-8") as f:
            f.write(content)

        return web.json_response({
            "status": "ok",
            "path": path_str,
            "workspace": workspace,
            "bytes_written": len(content.encode("utf-8")),
            "size": target.stat().st_size,
        })
    except Exception as exc:
        return web.json_response({"error": f"Failed to write file: {exc}"}, status=500)


async def handle_list_files(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except Exception:
        data = {}

    rel_dir = data.get("path", ".").strip()
    workspace = data.get("workspace", "default")
    recursive = bool(data.get("recursive", False))

    ws_dir = _get_workspace_dir(workspace)
    target = _resolve_safe_file_path(ws_dir, rel_dir)

    if not target.exists():
        return web.json_response({"error": f"Path '{rel_dir}' not found in workspace '{workspace}'"}, status=404)
    if not target.is_dir():
        return web.json_response({"error": f"Path '{rel_dir}' is a file, not a directory"}, status=400)

    entries = []
    try:
        iterator = target.rglob("*") if recursive else target.iterdir()
        for item in iterator:
            # Skip hidden files like .git unless specifically targeted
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


def create_app() -> web.Application:
    app = web.Application()
    app.router.add_get("/health", handle_health)
    app.router.add_post("/execute", handle_execute)
    app.router.add_post("/files/read", handle_read_file)
    app.router.add_post("/files/download", handle_download_file)
    app.router.add_post("/files/write", handle_write_file)
    app.router.add_post("/files/list", handle_list_files)
    app.router.add_get("/workspaces", handle_list_workspaces)
    app.router.add_post("/workspaces/create", handle_create_workspace)
    app.router.add_post("/workspaces/archive", handle_archive_workspace)
    return app


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    logger.info(f"Starting Sandbox Execution Server on port {port}, workspaces root: {WORKSPACES_ROOT}")
    app = create_app()
    web.run_app(app, host="0.0.0.0", port=port, access_log=logger)
