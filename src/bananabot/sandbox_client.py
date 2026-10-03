"""
sandbox_client.py — Async HTTP client for communicating with bananabot_sandbox.

Encapsulates all requests to the sandbox service:
  - Command execution (bash, python, node, gcc, etc.)
  - File reading and writing
  - Workspace management (list, create, archive)
"""
from __future__ import annotations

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
    ) -> dict[str, Any]:
        """Execute a shell command inside the specified workspace."""
        url = f"{self.base_url}/execute"
        payload = {
            "command": command,
            "workspace": workspace,
            "timeout": timeout,
        }
        # Client-side timeout has a small grace buffer over server timeout
        client_timeout = aiohttp.ClientTimeout(total=timeout + 5)
        try:
            async with aiohttp.ClientSession(timeout=client_timeout) as session:
                async with session.post(url, json=payload) as resp:
                    if resp.status == 200:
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

    async def read_file(self, path: str, workspace: str = "default") -> dict[str, Any]:
        """Read text content from a file in the workspace."""
        url = f"{self.base_url}/files/read"
        payload = {"path": path, "workspace": workspace}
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
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15.0)) as session:
                async with session.post(url, json=payload) as resp:
                    if resp.status == 200:
                        return await resp.read()
        except Exception as exc:
            log.debug(f"POST /files/download failed for '{path}' ({exc}), trying /files/read fallback.")

        # Fallback to /files/read
        res = await self.read_file(path=path, workspace=workspace)
        if "content" in res and "error" not in res:
            content = res["content"]
            return content.encode("utf-8") if isinstance(content, str) else None
        return None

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
