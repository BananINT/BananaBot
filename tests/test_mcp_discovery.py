"""What a server offers reaches the model whole: every page of tools, its
changes, its own notes, pictures and structured results; and a server that was
down comes back by itself."""
from __future__ import annotations

import asyncio

import pytest
from mcp import types
from mcp.shared.exceptions import McpError

from bananabot.interfaces.tools import McpServerConfig
from bananabot.mcp_servers import mcp_client
from bananabot.mcp_servers.mcp_client import McpManager
from bananabot.tools import reloaded_images


def _tool(name: str) -> types.Tool:
    return types.Tool(name=name, inputSchema={"type": "object"})


class Session:
    def __init__(self) -> None:
        self.pages = {None: ([_tool("one")], None)}
        self.prompts: list[types.Prompt] = []
        self.result = types.CallToolResult(content=[])

    async def list_tools(self, params=None):
        tools, following = self.pages[params.cursor if params else None]
        return types.ListToolsResult(tools=tools, nextCursor=following)

    async def list_prompts(self):
        return types.ListPromptsResult(prompts=self.prompts)

    async def get_prompt(self, name):
        text = types.TextContent(type="text", text=f"note {name}")
        return types.GetPromptResult(messages=[types.PromptMessage(role="user", content=text)])

    async def call_tool(self, name, arguments):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.fixture
async def server(monkeypatch):
    """A manager whose connections reach `session`, or fail while it is `down`."""
    manager, session = McpManager(), Session()
    session.down = False

    async def hold(name, config, ready, stop):
        if session.down:
            ready.set_exception(ConnectionError("down"))
            return
        ready.set_result(session)
        await stop.wait()

    monkeypatch.setattr(manager, "_hold", hold)
    yield manager, session
    await manager.shutdown()


async def _connect(manager):
    await manager.connect_to_server("srv", McpServerConfig(url="http://srv.test/mcp"))


async def test_every_page_of_tools_is_read(server):
    manager, session = server
    session.pages = {None: ([_tool("one")], "b"), "b": ([_tool("two")], "c"), "c": ([_tool("three")], None)}
    await _connect(manager)
    assert list(manager.tool_map) == ["one", "two", "three"]


async def test_a_cursor_that_repeats_does_not_loop(server):
    manager, session = server
    session.pages = {None: ([_tool("one")], "b"), "b": ([_tool("two")], "b")}
    await _connect(manager)
    assert list(manager.tool_map) == ["one", "two"]


async def test_a_server_down_at_startup_is_connected_when_it_returns(server, monkeypatch):
    monkeypatch.setattr(mcp_client, "MCP_RETRY_FIRST_SECONDS", 0.02)
    manager, session = server
    session.down = True
    await _connect(manager)
    assert not manager.tool_map and "srv" in manager._retries
    await asyncio.sleep(0.1)
    session.down = False
    async with asyncio.timeout(5):
        while not manager.tool_map:
            await asyncio.sleep(0.02)
    await asyncio.sleep(0.02)
    assert "srv" in manager.sessions and not manager._retries and not manager.last_errors


async def test_a_removed_server_is_not_tried_again(server):
    manager, session = server
    session.down = True
    await _connect(manager)
    retry = manager._retries["srv"]
    await manager.disconnect_server("srv")
    await asyncio.wait({retry}, timeout=1)
    assert retry.cancelled() and not manager._retries


async def test_changed_tools_are_read_again(server, monkeypatch):
    monkeypatch.setattr(mcp_client, "MCP_TOOLS_CHANGED_DELAY_SECONDS", 0)
    manager, session = server
    await _connect(manager)
    changed = asyncio.Event()
    watcher = asyncio.create_task(manager._watch_tools("srv", session, changed))
    session.pages = {None: ([_tool("new")], None)}
    changed.set()
    async with asyncio.timeout(5):
        while list(manager.tool_map) != ["new"]:
            await asyncio.sleep(0.01)
    watcher.cancel()


async def test_instructions_are_the_note_and_a_cut_is_said(server):
    manager, session = server
    session.prompts = [types.Prompt(name="p")]
    manager._instructions["srv"] = "Use ISO dates."
    await _connect(manager)
    assert manager.cached_guidance("srv") == "Use ISO dates."
    manager._instructions["srv"] = "x" * 1000
    await _connect(manager)
    assert manager.cached_guidance("srv").endswith("[… cut here]")


async def test_a_prompt_with_required_arguments_does_not_lose_the_others(server):
    manager, session = server
    session.prompts = [
        types.Prompt(name="form", arguments=[types.PromptArgument(name="x", required=True)]), types.Prompt(name="p"),
    ]
    await _connect(manager)
    assert manager.cached_guidance("srv") == "note p"


async def test_a_picture_reaches_the_model_or_says_why_not(server, monkeypatch):
    manager, session = server
    session.result = types.CallToolResult(content=[types.ImageContent(type="image", data="AAAA", mimeType="image/png")])
    await _connect(manager)
    reloaded_images.start_collecting()
    monkeypatch.setattr(reloaded_images, "can_show_images", lambda: True)
    assert "shown with this result" in await manager.call_tool("one", {})
    assert [i.data for i in reloaded_images.take_pending()] == ["AAAA"]
    monkeypatch.setattr(reloaded_images, "can_show_images", lambda: False)
    assert "not shown" in await manager.call_tool("one", {})
    assert not reloaded_images.take_pending()


async def test_structured_content_is_shown_only_when_no_text_repeats_it(server):
    manager, session = server
    await _connect(manager)
    session.result = types.CallToolResult(content=[], structuredContent={"n": "é"})
    assert await manager.call_tool("one", {}) == '{"n": "é"}'
    session.result = types.CallToolResult(content=[types.TextContent(type="text", text="n=é")], structuredContent={"n": "é"})
    assert await manager.call_tool("one", {}) == "n=é"


async def test_a_session_the_server_forgot_is_replaced(server):
    manager, session = server
    await _connect(manager)
    session.result = McpError(types.ErrorData(code=32600, message="Session terminated"))
    with pytest.raises(McpError):
        await manager.call_tool("one", {})
    session.result = types.CallToolResult(content=[types.TextContent(type="text", text="ok")])
    assert await manager.call_tool("one", {}) == "ok"


def test_an_error_keeps_the_keys_of_a_url_to_itself():
    error = ExceptionGroup("g", [ValueError("500 for url 'https://me:pw@srv.test/mcp?key=SECRET'")])
    assert mcp_client._root_cause(error) == "500 for url 'https://srv.test/mcp?…'"
