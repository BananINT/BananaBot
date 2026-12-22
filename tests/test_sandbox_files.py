"""Read, Write, Edit, Glob and Grep against the sandbox's own server code."""
from __future__ import annotations

import asyncio
import shutil
from unittest.mock import AsyncMock

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

from bananabot.platform.model import Conversation
from bananabot.platform.request import RequestContext, bind_request
from bananabot.sandbox_client import SandboxClient
from bananabot.tools import sandbox_tools
from bananabot.tools.sandbox_tools import Bash, Edit, Glob, Grep, Read, Write, open_workspace
from test_sandbox import server_module


@pytest.fixture
async def box(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "WORKSPACES_ROOT", tmp_path)
    monkeypatch.setattr(sandbox_tools, "_workspaces", {})
    app = server_module.create_app()
    app.on_startup.clear()
    app.on_cleanup.clear()
    async with TestServer(app) as server:
        client = SandboxClient(base_url=str(server.make_url("")))
        monkeypatch.setattr(sandbox_tools, "sandbox_client", client)
        (tmp_path / "default").mkdir()
        yield tmp_path / "default", client


async def test_reading_numbers_lines_and_pages_by_line(box):
    folder, _ = box
    (folder / "é.txt").write_text("".join(f"ligne été {n}\n" for n in range(1, 6)))
    assert await Read("é.txt", offset=2, limit=2) == "2\tligne été 2\n3\tligne été 3\n[The file goes on: Read it with offset 4.]"
    assert await Read("/workspaces/default/é.txt", offset=5) == "5\tligne été 5"
    assert "has no line 9" in await Read("é.txt", offset=9)
    assert "Use Glob" in await Read("nope.txt")


async def test_a_file_of_any_size_can_be_read_in_parts(box):
    folder, _ = box
    (folder / "big.log").write_text("".join(f"row {n} {'x' * 90}\n" for n in range(30_000)))  # 3 MB
    seen, offset = 0, 1
    while offset and seen < 3_000:
        said = await Read("big.log", offset=offset)
        rows = [line for line in said.splitlines() if "\trow " in line]
        assert rows[0].startswith(f"{offset}\trow {offset - 1} ")
        seen += len(rows)
        offset += len(rows)
    assert "row 29999 " in await Read("big.log", offset=30_000)


async def test_one_enormous_line_is_cut_and_says_so(box):
    folder, _ = box
    (folder / "min.js").write_text("y" * 200_000 + "\nlast\n")
    said = await Read("min.js")
    assert "was cut" in said and "offset 2" in said and len(said) < 31_000
    assert await Read("min.js", offset=2) == "2\tlast"


async def test_edit_changes_exactly_one_place(box):
    folder, _ = box
    await Write("src/a.py", "x = 1\ny = 1\n")
    assert await Edit("src/a.py", "x = 1", "x = 2") == "[src/a.py changed: 1 replacement, from line 1]"
    assert (folder / "src/a.py").read_text() == "x = 2\ny = 1\n"
    await Write("b.py", "a\na\n")
    assert "occurs 2 times" in await Edit("b.py", "a", "b")
    assert (folder / "b.py").read_text() == "a\na\n"
    assert "2 replacements" in await Edit("b.py", "a", "b", replace_all=True)
    assert "Write creates it" in await Edit("none.py", "a", "b")


async def test_edit_forgives_line_numbers_and_windows_line_ends(box):
    folder, _ = box
    (folder / "a.py").write_text("def f():\n    return 1\n")
    assert "changed" in await Edit("a.py", "1\tdef f():\n2\t    return 1", "1\tdef f():\n2\t    return 2")
    assert (folder / "a.py").read_text() == "def f():\n    return 2\n"
    (folder / "w.txt").write_bytes(b"one\r\ntwo\r\n")
    assert "changed" in await Edit("w.txt", "one\ntwo", "one\nthree")
    assert (folder / "w.txt").read_bytes() == b"one\r\nthree\r\n"


async def test_a_missed_edit_shows_the_closest_lines(box):
    folder, _ = box
    (folder / "a.py").write_text("import os\n\ndef total(items):\n    return sum(items)\n")
    said = await Edit("a.py", "def totals(items):", "def t(items):")
    assert "nothing was changed" in said and "3\tdef total(items):" in said


async def test_a_picture_is_never_saved_from_its_text(box, monkeypatch):
    folder, client = box
    (folder / "p.png").write_bytes(b"\x89PNG\xff\xfe" * 50)
    assert await client.download_file("p.png") == b"\x89PNG\xff\xfe" * 50
    # An older sandbox without /files/download: text comes through whole, or not at all.
    monkeypatch.setattr("aiohttp.ClientSession.post", _refuse_downloads)
    (folder / "ok.txt").write_text("fine\n")
    (folder / "long.txt").write_text("row\n" * 5_000)
    assert await client.download_file("p.png") is None
    assert await client.download_file("long.txt") is None
    assert await client.download_file("ok.txt") == b"fine\n"


_real_post = aiohttp.ClientSession.post


def _refuse_downloads(self, url, **kwargs):
    return _real_post(self, str(url).replace("/files/download", "/nowhere"), **kwargs)


async def test_each_conversation_has_its_own_workspace(box):
    root = box[0].parent
    one, two = (RequestContext(conversation=Conversation(id=f"discord:{n}", kind="group")) for n in (1, 2))
    with bind_request(one):
        assert "newly created" in await open_workspace("proj")
        await Write("a.txt", "one")
        assert sandbox_tools.current_workspace() == "proj"
    with bind_request(two):
        assert sandbox_tools.current_workspace() == "default"
        assert "Use Glob" in await Read("a.txt")
    assert (root / "proj/a.txt").read_text() == "one"
    assert sandbox_tools.current_workspace("discord:1") == "proj"


@pytest.mark.parametrize("given, seconds", [(30, 30), (0, 1), (500, 120), (45_000, 45), (600_000, 120)])
async def test_bash_accepts_milliseconds(monkeypatch, given, seconds):
    run = AsyncMock(return_value={"exit_code": 0, "stdout": "ok"})
    monkeypatch.setattr(sandbox_tools.sandbox_client, "execute", run)
    monkeypatch.setattr(sandbox_tools.sandbox_client, "list_files", AsyncMock(return_value={}))
    await Bash("true", timeout=given)
    assert run.await_args.kwargs["timeout"] == seconds


@pytest.mark.skipif(not shutil.which("rg"), reason="needs ripgrep")
async def test_searching(box, monkeypatch):
    folder, client = box

    async def execute(command, workspace, timeout):
        process = await asyncio.create_subprocess_shell(
            command, cwd=folder.parent / workspace, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        out, err = await process.communicate()
        return {"exit_code": process.returncode, "stdout": out.decode(), "stderr": err.decode()}

    monkeypatch.setattr(client, "execute", execute)
    for name, text in {"a.py": "print(1)\n", "src/b.py": "Print(2)\n", "node_modules/c.py": "print(3)\n", "n.txt": "print(\n", "workspace.json": "print"}.items():
        (folder / name).parent.mkdir(exist_ok=True)
        (folder / name).write_text(text)
    assert sorted((await Glob("*.py")).splitlines()) == ["a.py", "src/b.py"]
    assert await Glob("*.py", path="src") == "src/b.py"
    assert await Glob("src/*.py") == "src/b.py"
    assert await Glob("*.rs") == "[No file matches *.rs]"
    assert await Grep("print", glob="*.py") == "a.py:1:print(1)"
    assert sorted((await Grep("print", ignore_case=True, output_mode="files_with_matches")).splitlines()) == ["a.py", "n.txt", "src/b.py"]
    said = await Grep("print(", path="n.txt")
    assert "plain text" in said and "print(" in said
    assert await Grep("zzz") == "[Nothing matches zzz]"
