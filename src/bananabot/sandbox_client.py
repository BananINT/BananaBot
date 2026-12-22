"""
sandbox_client.py — Async HTTP client for communicating with bananabot_sandbox.

Encapsulates all requests to the sandbox service:
  - Command execution (bash, python, node, gcc, etc.)
  - File reading and writing
  - Workspace management (list, create, archive)
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Optional

import asyncio
import aiohttp

from bananabot.config import config
from bananabot.log import get_logger

log = get_logger(__name__)


class SandboxClient:
    def __init__(self, base_url: Optional[str] = None) -> None:
        self.base_url = (base_url or config.sandbox_host).rstrip("/")

    async def is_available(self) -> bool:
        """Check if the sandbox service is running and healthy."""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{self.base_url}/health", timeout=aiohttp.ClientTimeout(total=2.0)) as resp:
                    return resp.status == 200
        except Exception:
            return False

    async def execute(
        self,
        command: str,
        workspace: str = "default",
        timeout: int = 30,
        allowed_hosts: list[str] | None = None,
        on_auth_request: Optional[Callable[[str, str], Awaitable[bool]]] = None,
        apt_packages: list[str] | None = None,
    ) -> dict[str, Any]:
        """Execute a shell command inside the specified workspace.

        Supports in-flight streaming authorization for uncommon network hosts.
        With `apt_packages`, `command` is ignored and the sandbox's privileged
        control plane installs those Debian packages instead.
        """
        import json

        url = f"{self.base_url}/execute"
        payload = {
            "command": command,
            "workspace": workspace,
            "timeout": timeout,
            "allowed_hosts": allowed_hosts or [],
        }
        if apt_packages:
            payload["apt_packages"] = list(apt_packages)
        # Client-side timeout has generous buffer for user reaction wait time
        # and for a command from another chat to finish first.
        client_timeout = aiohttp.ClientTimeout(total=timeout + 75 + 120)
        headers = {"Accept": "application/x-ndjson"}

        try:
            async with aiohttp.ClientSession(timeout=client_timeout) as session:
                async with session.post(url, json=payload, headers=headers) as resp:
                    if resp.status == 200:
                        content_type = resp.headers.get("Content-Type", "")
                        if "application/x-ndjson" in content_type:
                            result_data = None
                            while True:
                                line_bytes = await resp.content.readline()
                                if not line_bytes:
                                    break
                                line_str = line_bytes.decode("utf-8").strip()
                                if not line_str:
                                    continue
                                try:
                                    event = json.loads(line_str)
                                except Exception:
                                    continue

                                if event.get("type") == "auth_request":
                                    auth_id = event.get("auth_id", "")
                                    host = event.get("host", "")
                                    approved = False
                                    if on_auth_request:
                                        try:
                                            approved = await on_auth_request(auth_id, host)
                                        except Exception as auth_err:
                                            log.error(f"Error handling auth request for '{host}': {auth_err}")
                                    await self.resolve_auth(auth_id, approved)
                                elif event.get("type") == "result":
                                    result_data = event
                            if result_data is not None:
                                return result_data
                            return {
                                "exit_code": -1,
                                "stdout": "",
                                "stderr": "The sandbox disconnected before the command finished, so it may have run only partly.",
                                "duration": 0.0,
                                "timed_out": False,
                            }

                        return await resp.json()

                    err = await resp.text()
                    return {
                        "exit_code": -1,
                        "stdout": "",
                        "stderr": f"Sandbox HTTP error ({resp.status}): {err}",
                        "duration": 0.0,
                        "timed_out": False,
                    }
        except aiohttp.ClientConnectorError:
            return {
                "exit_code": -1,
                "stdout": "",
                "stderr": f"Cannot connect to sandbox service at {self.base_url}. Is bananabot_sandbox running?",
                "duration": 0.0,
                "timed_out": False,
            }
        except asyncio.TimeoutError:
            return {
                "exit_code": -1,
                "stdout": "",
                "stderr": f"Sandbox request timed out after {timeout}s.",
                "duration": float(timeout),
                "timed_out": True,
            }
        except Exception as exc:
            return {
                "exit_code": -1,
                "stdout": "",
                "stderr": f"Error executing in sandbox: {exc}",
                "duration": 0.0,
                "timed_out": False,
            }

    async def resolve_auth(self, auth_id: str, approved: bool) -> dict[str, Any]:
        """Resolve an in-flight authorization request in the sandbox proxy."""
        url = f"{self.base_url}/network/resolve"
        payload = {"auth_id": auth_id, "approved": approved}
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5.0)) as session:
                async with session.post(url, json=payload) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    return {"error": f"HTTP {resp.status}"}
        except Exception as exc:
            log.debug(f"Failed to resolve auth {auth_id}: {exc}")
            return {"error": str(exc)}

    async def read_file(
        self, path: str, workspace: str = "default", offset: int = 1, limit: int = 2_000, max_chars: int = 30_000
    ) -> dict[str, Any]:
        """Read `limit` lines of a text file, from line `offset` (the first is 1).
        `next_offset` in the answer is the line to go on from, if there is one."""
        url = f"{self.base_url}/files/read"
        payload = {"path": path, "workspace": workspace, "offset": offset, "limit": limit, "max_chars": max_chars}
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10.0)) as session:
                async with session.post(url, json=payload) as resp:
                    return await resp.json()
        except Exception as exc:
            return {"error": f"Failed to read file from sandbox: {exc}"}

    async def write_file(
        self,
        path: str,
        content: str,
        workspace: str = "default",
        append: bool = False,
    ) -> dict[str, Any]:
        """Write text content to a file in the workspace."""
        url = f"{self.base_url}/files/write"
        payload = {
            "path": path,
            "content": content,
            "workspace": workspace,
            "append": append,
        }
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10.0)) as session:
                async with session.post(url, json=payload) as resp:
                    return await resp.json()
        except Exception as exc:
            return {"error": f"Failed to write file in sandbox: {exc}"}

    async def upload_file(
        self,
        path: str,
        data: bytes,
        workspace: str = "default",
    ) -> dict[str, Any]:
        """Upload raw binary or text bytes directly to a file in the workspace."""
        import base64

        b64_content = base64.b64encode(data).decode("ascii")
        url = f"{self.base_url}/files/write"
        payload = {
            "path": path,
            "content": b64_content,
            "encoding": "base64",
            "workspace": workspace,
            "append": False,
        }
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120.0)) as session:
                async with session.post(url, json=payload) as resp:
                    if resp.status >= 400:
                        detail = (await resp.text())[:500]
                        return {"error": f"Sandbox upload returned HTTP {resp.status}: {detail}"}
                    return await resp.json()
        except Exception as exc:
            return {"error": f"Failed to upload file to sandbox: {exc}"}

    async def list_files(
        self,
        path: str = ".",
        workspace: str = "default",
        recursive: bool = False,
    ) -> dict[str, Any]:
        """List files in the workspace."""
        url = f"{self.base_url}/files/list"
        payload = {
            "path": path,
            "workspace": workspace,
            "recursive": recursive,
        }
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10.0)) as session:
                async with session.post(url, json=payload) as resp:
                    return await resp.json()
        except Exception as exc:
            return {"error": f"Failed to list files in sandbox: {exc}"}

    async def list_workspaces(self) -> list[dict[str, Any]]:
        """List all persistent workspaces."""
        url = f"{self.base_url}/workspaces"
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10.0)) as session:
                async with session.get(url) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return data.get("workspaces", [])
                    return []
        except Exception as exc:
            log.warning(f"Failed to list workspaces: {exc}")
            return []

    async def create_workspace(
        self,
        name: str,
        description: str = "",
        created_by: str = "user",
    ) -> dict[str, Any]:
        """Create a new project workspace."""
        url = f"{self.base_url}/workspaces/create"
        payload = {
            "name": name,
            "description": description,
            "created_by": created_by,
        }
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10.0)) as session:
                async with session.post(url, json=payload) as resp:
                    return await resp.json()
        except Exception as exc:
            return {"error": f"Failed to create workspace: {exc}"}

    async def download_file(self, path: str, workspace: str = "default") -> bytes | None:
        """Download raw file bytes from the workspace.

        First attempts POST /files/download for binary efficiency, and falls back to
        POST /files/read if running against an older container.
        """
        url = f"{self.base_url}/files/download"
        payload = {"path": path, "workspace": workspace}
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120.0)) as session:
                async with session.post(url, json=payload) as resp:
                    if resp.status == 200:
                        return await resp.read()
        except Exception as exc:
            log.debug(f"POST /files/download failed for '{path}' ({exc}), trying /files/read fallback.")

        # Fallback to /files/read, for whole text files only: a part of one, or
        # what is left of a picture read as text, would pass for the real file.
        res = await self.read_file(path=path, workspace=workspace)
        content = res.get("content")
        if "error" in res or not isinstance(content, str):
            return None
        if res.get("next_offset") is not None or res.get("cut") or "\ufffd" in content:
            log.warning(f"Sandbox file '{path}' could not be downloaded whole; not using the part that was read.")
            return None
        return content.encode("utf-8")

    async def archive_workspace(self, workspace: str = "default") -> bytes | None:
        """Download workspace as a zip archive."""
        url = f"{self.base_url}/workspaces/archive"
        payload = {"workspace": workspace}
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30.0)) as session:
                async with session.post(url, json=payload) as resp:
                    if resp.status == 200:
                        return await resp.read()
                    return None
        except Exception as exc:
            log.warning(f"Failed to archive workspace '{workspace}': {exc}")
            return None


# Global default client
sandbox_client = SandboxClient()
