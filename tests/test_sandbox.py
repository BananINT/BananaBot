"""
tests/test_sandbox.py — Tests for BananaBot sandbox tools, client, and server logic.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch
import pytest

os.environ.setdefault("DISCORD_TOKEN", "mock_token")

from bananabot.engines.payloads import describe_tool
from bananabot.sandbox_client import SandboxClient
from bananabot.tools import TOOL_FAMILIES
from bananabot.tools.sandbox_tools import (
    SANDBOX_TOOLS,
    attach_file,
    list_workspaces,
    Read,
    Bash,
    Write,
    start_collecting,
    take_pending,
)
import importlib.util

_server_path = Path(__file__).parent.parent / "docker" / "sandbox" / "server.py"
_spec = importlib.util.spec_from_file_location("sandbox_server", _server_path)
server_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server_module)


async def test_upload_ten_mib_through_real_sandbox_http(tmp_path, monkeypatch):
    from aiohttp.test_utils import TestServer

    monkeypatch.setattr(server_module, "WORKSPACES_ROOT", tmp_path)
    app = server_module.create_app()
    # This test exercises file HTTP transport, without starting the network proxy.
    app.on_startup.clear()
    app.on_cleanup.clear()
    body = bytes(10 * 1024 * 1024)
    async with TestServer(app) as server:
        client = SandboxClient(base_url=str(server.make_url("")))
        result = await client.upload_file("International.zip", body)

    assert result["bytes_written"] == len(body)
    assert (tmp_path / "default" / "International.zip").read_bytes() == body


async def test_upload_reports_http_body_limit(tmp_path, monkeypatch):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    monkeypatch.setattr(server_module, "WORKSPACES_ROOT", tmp_path)
    app = web.Application(client_max_size=1024)
    app.router.add_post("/files/write", server_module.handle_write_file)
    async with TestServer(app) as server:
        client = SandboxClient(base_url=str(server.make_url("")))
        result = await client.upload_file("large.zip", bytes(2048))

    assert "HTTP 413" in result["error"]
    assert not (tmp_path / "default" / "large.zip").exists()


def test_sandbox_tool_family_registered() -> None:
    assert "sandbox" in TOOL_FAMILIES
    assert set(SANDBOX_TOOLS).issubset(set(TOOL_FAMILIES["sandbox"]))
    assert len(SANDBOX_TOOLS) >= 6


def test_describe_tool_schemas_for_sandbox_tools() -> None:
    """Verify describe_tool can parse all sandbox tools into valid ToolSchema objects."""
    for tool in SANDBOX_TOOLS:
        schema = describe_tool(tool)
        assert schema.name == tool.__name__
        assert schema.description
        assert "type" in schema.parameters
        assert schema.parameters["type"] == "object"


def test_sanitize_workspace_name() -> None:
    assert server_module._sanitize_workspace_name("my-project") == "my-project"
    assert server_module._sanitize_workspace_name("hello_world_1") == "hello_world_1"
    assert server_module._sanitize_workspace_name("../escape") == "escape"
    assert server_module._sanitize_workspace_name("..") == "default"
    assert server_module._sanitize_workspace_name("   ") == "default"
    assert server_module._sanitize_workspace_name("project/sub") == "project_sub"


def test_sandbox_does_not_expose_host_authorization_endpoints() -> None:
    routes = {route.resource.canonical for route in server_module.create_app().router.routes()}
    assert "/network/authorize" not in routes
    assert "/network/reset" not in routes


def test_resolve_safe_file_path() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        ws_dir = Path(tmpdir).resolve()
        safe_path = server_module._resolve_safe_file_path(ws_dir, "test.txt")
        assert safe_path == ws_dir / "test.txt"

        nested = server_module._resolve_safe_file_path(ws_dir, "sub/dir/test.txt")
        assert nested == ws_dir / "sub" / "dir" / "test.txt"

        # Traversal attempt should raise HTTPForbidden
        with pytest.raises(Exception):  # aiohttp.web.HTTPForbidden
            server_module._resolve_safe_file_path(ws_dir, "../../etc/passwd")


@pytest.mark.asyncio
async def test_bash_formatting() -> None:
    mock_client = SandboxClient(base_url="http://mock:8000")
    with patch("bananabot.tools.sandbox_tools.sandbox_client", mock_client):
        with patch.object(mock_client, "execute", new_callable=AsyncMock) as mock_exec:
            mock_exec.return_value = {
                "exit_code": 0,
                "stdout": "Hello from sandbox!",
                "stderr": "",
                "duration": 0.05,
                "timed_out": False,
            }
            output = await Bash(command="echo 'Hello from sandbox!'")
            assert "[Workspace: 'default' | Exit Code: 0 | Duration: 0.05s]" in output
            from unittest.mock import ANY
            mock_exec.assert_awaited_once_with(
                command="echo 'Hello from sandbox!'",
                workspace="default",
                timeout=30,
                allowed_hosts=[],
                on_auth_request=ANY,
            )


@pytest.mark.asyncio
async def test_bash_timeout() -> None:
    mock_client = SandboxClient(base_url="http://mock:8000")
    with patch("bananabot.tools.sandbox_tools.sandbox_client", mock_client):
        with patch.object(mock_client, "execute", new_callable=AsyncMock) as mock_exec:
            mock_exec.return_value = {
                "exit_code": -1,
                "stdout": "",
                "stderr": "Execution timed out after 5.0 seconds.",
                "duration": 5.0,
                "timed_out": True,
            }
            output = await Bash(command="sleep 100", timeout=5)
            assert "[TIMED OUT]" in output
            assert "Execution timed out after 5.0 seconds." in output


@pytest.mark.asyncio
async def test_sandbox_read_write_file() -> None:
    mock_client = SandboxClient(base_url="http://mock:8000")
    with patch("bananabot.tools.sandbox_tools.sandbox_client", mock_client):
        with patch.object(mock_client, "write_file", new_callable=AsyncMock) as mock_write:
            mock_write.return_value = {"status": "ok", "bytes_written": 14}
            res_write = await Write(file_path="hello.py", content="print('hello')")
            assert "[hello.py written: 14 bytes]" in res_write

        with patch.object(mock_client, "read_file", new_callable=AsyncMock) as mock_read:
            mock_read.return_value = {
                "path": "hello.py",
                "workspace": "default",
                "size": 14,
                "content": "print('hello')",
            }
            res_read = await Read(file_path="hello.py")
            assert res_read == "1\tprint('hello')"


@pytest.mark.asyncio
async def test_sandbox_list_workspaces() -> None:
    mock_client = SandboxClient(base_url="http://mock:8000")
    with patch("bananabot.tools.sandbox_tools.sandbox_client", mock_client):
        with patch.object(mock_client, "list_workspaces", new_callable=AsyncMock) as mock_list:
            mock_list.return_value = [
                {"name": "default", "description": "Default workspace", "file_count": 2},
                {"name": "scraper", "description": "Web scraper", "file_count": 5},
            ]
            res = await list_workspaces()
            assert "Found 2 workspace(s)" in res
            assert "• default (2 files) - Default workspace" in res
            assert "• scraper (5 files) - Web scraper" in res


@pytest.mark.asyncio
async def test_sandbox_attach_file() -> None:
    mock_client = SandboxClient(base_url="http://mock:8000")
    with patch("bananabot.tools.sandbox_tools.sandbox_client", mock_client):
        start_collecting()
        with patch.object(mock_client, "download_file", new_callable=AsyncMock) as mock_dl:
            mock_dl.return_value = b"<html><body>Playground</body></html>"
            res = await attach_file(file_path="cosmic_playground.html")
            assert "cosmic_playground.html" in res
            assert "attached to your reply" in res

            pending = take_pending()
            assert len(pending) == 1
            assert pending[0].filename == "cosmic_playground.html"
            assert pending[0].data == b"<html><body>Playground</body></html>"
            assert pending[0].workspace == "default"


@pytest.mark.asyncio
async def test_sandbox_client_download_file_fallback() -> None:
    client = SandboxClient(base_url="http://mock:8000")
    with patch.object(client, "read_file", new_callable=AsyncMock) as mock_read:
        # Simulate /files/download failing with exception, falling back to read_file
        with patch("aiohttp.ClientSession.post", side_effect=Exception("Connection refused")):
            mock_read.return_value = {"content": "const x = 42;"}
            data = await client.download_file(path="script.js", workspace="default")
            assert data == b"const x = 42;"


@pytest.mark.asyncio
async def test_server_handle_write_file_base64_binary(tmp_path: Path) -> None:
    """Verify docker/sandbox/server.py handle_write_file decodes base64 and writes binary bytes."""
    import base64
    from aiohttp.test_utils import make_mocked_request

    binary_data = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRbinarypayload"
    b64_str = base64.b64encode(binary_data).decode("ascii")

    with patch.object(server_module, "WORKSPACES_ROOT", tmp_path):
        payload = {
            "path": "images/test.png",
            "content": b64_str,
            "encoding": "base64",
            "workspace": "my_ws",
        }
        req = make_mocked_request("POST", "/files/write")
        req.json = AsyncMock(return_value=payload)

        resp = await server_module.handle_write_file(req)
        assert resp.status == 200

        written_file = tmp_path / "my_ws" / "images" / "test.png"
        assert written_file.exists()
        assert written_file.read_bytes() == binary_data


@pytest.mark.asyncio
async def test_sandbox_client_upload_file() -> None:
    client = SandboxClient(base_url="http://mock:8000")
    binary_data = b"ZIP_ARCHIVE_DATA_12345"

    with patch("aiohttp.ClientSession.post") as mock_post:
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(return_value={"status": "ok", "bytes_written": len(binary_data)})
        mock_post.return_value.__aenter__.return_value = mock_resp

        res = await client.upload_file("data.zip", binary_data, workspace="datasets")
        assert res["status"] == "ok"
        assert res["bytes_written"] == len(binary_data)
        assert mock_post.called
        call_kwargs = mock_post.call_args[1]
        assert call_kwargs["json"]["encoding"] == "base64"
        assert call_kwargs["json"]["path"] == "data.zip"
        assert call_kwargs["json"]["workspace"] == "datasets"


@pytest.mark.asyncio
async def test_server_handle_list_files_prunes_ignored_dirs(tmp_path: Path) -> None:
    """Verify recursive directory listing ignores node_modules, .venv, etc."""
    from aiohttp.test_utils import make_mocked_request
    import json

    ws_dir = tmp_path / "default"
    ws_dir.mkdir(parents=True, exist_ok=True)

    # Legitimate project files
    (ws_dir / "src").mkdir()
    (ws_dir / "src" / "index.js").write_text("console.log(1);")
    (ws_dir / "package.json").write_text("{}")

    # Ignored directory with deep noise files
    (ws_dir / "node_modules").mkdir()
    (ws_dir / "node_modules" / "express").mkdir()
    (ws_dir / "node_modules" / "express" / "package.json").write_text("{}")

    # Ignored venv directory
    (ws_dir / ".venv").mkdir()
    (ws_dir / ".venv" / "lib").mkdir()
    (ws_dir / ".venv" / "lib" / "python.py").write_text("x=1")

    with patch.object(server_module, "WORKSPACES_ROOT", tmp_path):
        payload = {"path": ".", "workspace": "default", "recursive": True}
        req = make_mocked_request("POST", "/files/list")
        req.json = AsyncMock(return_value=payload)

        resp = await server_module.handle_list_files(req)
        assert resp.status == 200
        body = json.loads(resp.text)
        paths = [e["path"] for e in body["entries"]]

        # Valid files must be included
        assert "package.json" in paths
        assert "src/index.js" in paths or "src" in paths

        # Node modules and venv must be completely pruned
        assert not any("node_modules" in p for p in paths)
        assert not any(".venv" in p for p in paths)


@pytest.mark.asyncio
async def test_server_handle_list_files_max_entries_cap(tmp_path: Path) -> None:
    """Verify recursive directory listing is capped at 300 entries."""
    from aiohttp.test_utils import make_mocked_request
    import json

    ws_dir = tmp_path / "default"
    ws_dir.mkdir(parents=True, exist_ok=True)

    # Create 350 files
    for i in range(350):
        (ws_dir / f"file_{i}.txt").write_text("ok")

    with patch.object(server_module, "WORKSPACES_ROOT", tmp_path):
        payload = {"path": ".", "workspace": "default", "recursive": True}
        req = make_mocked_request("POST", "/files/list")
        req.json = AsyncMock(return_value=payload)

        resp = await server_module.handle_list_files(req)
        assert resp.status == 200
        body = json.loads(resp.text)
        assert len(body["entries"]) <= 300





async def test_server_hands_created_paths_to_sandboxuser(tmp_path: Path, monkeypatch) -> None:
    import types

    chowned: list[Path] = []
    monkeypatch.setattr(server_module, "WORKSPACES_ROOT", tmp_path)
    monkeypatch.setattr(server_module.os, "geteuid", lambda: 0)
    monkeypatch.setattr(server_module.os, "chown", lambda p, uid, gid: chowned.append(Path(p)))
    monkeypatch.setattr(
        server_module.pwd, "getpwnam",
        lambda name: types.SimpleNamespace(pw_uid=1000, pw_gid=1000),
    )

    request = AsyncMock()
    request.json.return_value = {"workspace": "scan", "path": "out/sample.txt", "content": "x"}
    response = await server_module.handle_write_file(request)

    assert response.status == 200
    ws = tmp_path / "scan"
    assert ws in chowned
    assert ws / "out" in chowned
    assert ws / "out" / "sample.txt" in chowned
    assert tmp_path not in chowned


# ── System packages (apt) ────────────────────────────────────────────────────
#
# Commands run as sandboxuser and can't apt-get; the root control plane
# installs Debian packages for them from validated names only.

class _FakeProcess:
    returncode = 0
    pid = 1

    async def communicate(self):
        return b"ok", b""


def _capture_spawns(monkeypatch) -> list[dict]:
    spawns: list[dict] = []

    async def fake_spawn(command, **kwargs):
        spawns.append({"command": command, **kwargs})
        return _FakeProcess()

    monkeypatch.setattr(server_module.asyncio, "create_subprocess_shell", fake_spawn)
    return spawns


def test_apt_package_names_are_validated() -> None:
    ok, problem = server_module._validate_apt_packages(["libgtk-3-0", "g++", "libc6:amd64", "XVFB"])
    assert problem == "" and ok == ["libgtk-3-0", "g++", "libc6:amd64", "xvfb"]
    for bad in (["-o", "x"], ["foo; rm -rf /"], ["APT::Update::Pre-Invoke::=id"], ["sudo"], [], "curl"):
        assert server_module._validate_apt_packages(bad)[1], bad


async def test_apt_install_runs_as_root_and_is_recorded(tmp_path, monkeypatch):
    from aiohttp.test_utils import TestServer

    monkeypatch.setattr(server_module, "WORKSPACES_ROOT", tmp_path)
    spawns = _capture_spawns(monkeypatch)
    app = server_module.create_app()
    app.on_startup.clear()
    app.on_cleanup.clear()
    async with TestServer(app) as server:
        client = SandboxClient(base_url=str(server.make_url("")))
        installed = await client.execute(command="ignored", apt_packages=["xvfb", "libgtk-3-0"], timeout=300)
        refused = await client.execute(command="", apt_packages=["--allow-unauthenticated"])
        plain = await client.execute(command="echo hi")

    assert installed["exit_code"] == 0
    assert spawns[0]["command"].startswith("apt-get update")
    assert spawns[0]["command"].endswith("xvfb libgtk-3-0")
    assert spawns[0]["preexec_fn"] is None  # root, not sandboxuser
    assert spawns[0]["env"]["DEBIAN_FRONTEND"] == "noninteractive"
    assert "HTTP error (400)" in refused["stderr"]
    # Ordinary commands still drop privileges.
    assert spawns[1]["command"] == "echo hi"
    assert spawns[1]["preexec_fn"] is server_module._drop_to_sandbox_user
    assert (tmp_path / ".system-packages").read_text().split() == ["xvfb", "libgtk-3-0"]


async def test_reinstall_ignores_names_planted_by_sandboxed_code(tmp_path, monkeypatch):
    """The record sits on a volume sandboxuser can write; root must not run
    an apt option smuggled into it."""
    monkeypatch.setattr(server_module, "WORKSPACES_ROOT", tmp_path)
    monkeypatch.setattr(server_module.os, "geteuid", lambda: 0)
    (tmp_path / ".system-packages").write_text("xvfb\n-o\nAPT::Update::Pre-Invoke::=id\nsudo\n")
    spawns = _capture_spawns(monkeypatch)

    await server_module._reinstall_system_packages()

    assert len(spawns) == 1
    assert spawns[0]["command"].endswith("--no-install-recommends -o DPkg::Lock::Timeout=120 xvfb")


@pytest.mark.asyncio
async def test_sandbox_install_packages_tool() -> None:
    from bananabot.tools.sandbox_tools import install_packages

    assert install_packages in SANDBOX_TOOLS
    mock_client = SandboxClient(base_url="http://mock:8000")
    with patch("bananabot.tools.sandbox_tools.sandbox_client", mock_client):
        with patch.object(mock_client, "execute", new_callable=AsyncMock) as mock_exec:
            mock_exec.return_value = {"exit_code": 0, "stdout": "", "stderr": "", "duration": 12.0}
            ok = await install_packages(["xvfb"])
            assert mock_exec.call_args.kwargs["apt_packages"] == ["xvfb"]
            assert "Installed: xvfb" in ok

            mock_exec.return_value = {"exit_code": 100, "stdout": "", "stderr": "E: Unable to locate package nope"}
            failed = await install_packages(["nope"])
            assert "exit code 100" in failed and "Unable to locate" in failed
    assert (await install_packages([])).startswith("Error")


async def test_commands_take_turns(tmp_path, monkeypatch):
    """Approvals live in one proxy: a second command must not share, or cancel, the first one's."""
    import asyncio

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    monkeypatch.setattr(server_module, "WORKSPACES_ROOT", tmp_path)
    running, most = 0, 0

    async def execute(*_):
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.02)
        running -= 1
        return web.json_response({"exit_code": 0, "stdout": "", "stderr": ""})

    monkeypatch.setattr(server_module, "_execute", execute)
    monkeypatch.setattr(server_module, "_execution_lock", asyncio.Lock())
    app = server_module.create_app()
    app.on_startup.clear()
    app.on_cleanup.clear()
    async with TestServer(app) as server:
        client = SandboxClient(base_url=str(server.make_url("")))
        results = await asyncio.gather(*(client.execute("true") for _ in range(4)))
    assert [r["exit_code"] for r in results] == [0] * 4 and most == 1


async def test_a_dropped_sandbox_is_named():
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def drop(request):
        response = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
        await response.prepare(request)
        return response

    app = web.Application()
    app.router.add_post("/execute", drop)
    async with TestServer(app) as server:
        result = await SandboxClient(base_url=str(server.make_url(""))).execute("true")
    assert "disconnected" in result["stderr"] and result["exit_code"] == -1
