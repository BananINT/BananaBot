"""Tool requirements: platform capabilities gate which tools the model is offered."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from bananabot.interfaces.tools import tool_metadata
from bananabot.pipeline.answer import build_tool_guidance
from bananabot.engines.payloads import describe_tool
from bananabot.interfaces.adapter import Limits
from bananabot.platform.capabilities import (
    CAPABILITIES,
    capabilities_of,
    requires,
    supported_tools,
)
from bananabot.platform.discord.adapter import DiscordAdapter
from bananabot.platform.discord.request import bind_discord
from bananabot.interfaces.messages import Conversation
from bananabot.interfaces.request import RequestContext, bind_request
from bananabot.platform.request import upload_limit
from bananabot.tools import ALL_TOOLS, TOOL_FAMILIES, get_all_tools
from bananabot.tools.families import voice_tools
from bananabot.tools.meme_tools import is_current_channel_nsfw

DECORATED = {
    "create_poll": {"Polls"},
    "find_in_server": {"Directory"},
    "search_discord": {"History"},
    "read_message": {"History"},
    "catch_up": {"History"},
    "speak_in_voice": {"VoiceChannels"},
    "play_music_in_voice": {"VoiceChannels"},
    "stop_voice": {"VoiceChannels"},
}


class BareAdapter:
    """The minimum a platform must be: no optional capability at all."""

    name = "bare"
    limits = Limits(500, 1234, "plain")
    self_user = None

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    def is_addressed(self, message) -> bool: return True
    async def send(self, conversation, content, reply_to=None): ...


def _discord_adapter() -> DiscordAdapter:
    return DiscordAdapter(SimpleNamespace(user=SimpleNamespace(id=1, name="bot")))  # type: ignore[arg-type]


def mcp_like() -> str:
    """A tool that requires nothing, as every MCP tool."""
    return "ok"


def test_discord_adapter_has_every_required_capability() -> None:
    caps = capabilities_of(_discord_adapter())
    assert set().union(*DECORATED.values()) <= caps


def test_discord_filtering_is_identity_and_order_preserving() -> None:
    tools = get_all_tools(include_mcp=False)
    assert get_all_tools(include_mcp=False, adapter=_discord_adapter()) == tools
    assert supported_tools(ALL_TOOLS, _discord_adapter()) == ALL_TOOLS
    assert voice_tools(TOOL_FAMILIES, adapter=_discord_adapter()) == voice_tools(TOOL_FAMILIES)


def test_none_adapter_means_no_filtering() -> None:
    assert supported_tools(ALL_TOOLS, None) == ALL_TOOLS


def test_bare_adapter_drops_exactly_the_decorated_tools() -> None:
    kept = supported_tools([*ALL_TOOLS, mcp_like], BareAdapter())
    dropped = {t.__name__ for t in ALL_TOOLS} - {t.__name__ for t in kept}
    gated = {t.__name__ for t in ALL_TOOLS if tool_metadata(t).platforms}
    assert dropped == (set(DECORATED) & {t.__name__ for t in ALL_TOOLS}) | gated
    assert mcp_like in kept
    # Everything kept stays in its original relative order.
    assert kept == [t for t in [*ALL_TOOLS, mcp_like] if t.__name__ not in dropped]


def test_decorations_match_expectations() -> None:
    from bananabot.platform.discord.tools import history_tools, search_tools
    from bananabot.tools import poll_tools, voice_tools as vt

    found = {}
    for mod in (poll_tools, search_tools, history_tools, vt):
        for name in DECORATED:
            fn = getattr(mod, name, None)
            if fn is not None and tool_metadata(fn).requires:
                found[name] = set(tool_metadata(fn).requires)
    assert found == DECORATED


def test_get_all_tools_with_bare_adapter_omits_them() -> None:
    names = {t.__name__ for t in get_all_tools(include_mcp=False, adapter=BareAdapter())}
    assert not names & set(DECORATED)
    assert not {n for n in names if n in {"recall_attachment", "ocr_image"}}


def test_guidance_never_mentions_dropped_tools() -> None:
    full = build_tool_guidance(tools=get_all_tools(include_mcp=False))
    bare = build_tool_guidance(
        tools=get_all_tools(include_mcp=False, adapter=BareAdapter())
    )
    assert "Discord: questions about who said what" in full
    assert "Discord: questions about who said what" not in bare
    assert "read the whole stretch in one call" not in bare


def test_requires_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match="Nope"):
        requires("Nope")
    assert "Polls" in CAPABILITIES


def test_requires_does_not_wrap_or_change_schema() -> None:
    async def sample(query: str = "") -> str:
        """Look something up.

        Args:
            query: What to look up.
        """
        return query

    before = describe_tool(sample)
    marked = requires("Directory")(sample)
    assert marked is sample and tool_metadata(sample).requires == frozenset({"Directory"})
    sample2 = describe_tool(sample)
    assert sample2 == before


def test_decorated_tool_schema_has_no_trace_of_requirement() -> None:
    from bananabot.tools.poll_tools import create_poll

    schema = describe_tool(create_poll)
    assert "requires" not in str(schema).lower()
    assert schema.name == "create_poll"


# ── neutral per-conversation properties ───────────────────────────────────────

class Chan:
    def __init__(self, nsfw: bool, guild=None, id=5) -> None:
        self.id = id
        self._nsfw = nsfw
        self.guild = guild

    def is_nsfw(self) -> bool:
        return self._nsfw


def test_nsfw_follows_the_bound_conversation() -> None:
    client = SimpleNamespace(user=SimpleNamespace(id=1), get_channel=lambda _i: None)
    with bind_discord(client, Chan(True), 7, "ann"):  # type: ignore[arg-type]
        assert is_current_channel_nsfw() is True
    with bind_discord(client, Chan(False), 7, "ann"):  # type: ignore[arg-type]
        assert is_current_channel_nsfw() is False


def test_nsfw_is_false_when_unbound_or_unknown() -> None:
    assert is_current_channel_nsfw() is False
    assert Conversation("x:1", "group").nsfw is False


def test_upload_limit_unbound_is_ten_megabytes() -> None:
    assert upload_limit() == 10 * 1024 * 1024


def test_upload_limit_uses_guild_allowance_on_discord() -> None:
    client = SimpleNamespace(user=SimpleNamespace(id=1), get_channel=lambda _i: None)
    guild = SimpleNamespace(filesize_limit=50 * 1024 * 1024)
    with bind_discord(client, Chan(False, guild), 7, "ann"):  # type: ignore[arg-type]
        assert upload_limit() == 50 * 1024 * 1024
    # A DM has no guild: the same 10 MB as before, not the adapter's flat 25.
    with bind_discord(client, Chan(False, None), 7, "ann"):  # type: ignore[arg-type]
        assert upload_limit() == 10 * 1024 * 1024


def test_upload_limit_falls_back_to_adapter_limits() -> None:
    ctx = RequestContext(adapter=BareAdapter(), conversation=Conversation("bare:1", "group"))
    with bind_request(ctx):
        assert upload_limit() == 1234


def test_a_platform_without_uploads_is_never_offered_file_tools():
    from types import SimpleNamespace

    from bananabot.platform.capabilities import supported_tools
    from bananabot.tools import ALL_TOOLS

    text_only = SimpleNamespace(name="instagram", limits=SimpleNamespace(max_upload_bytes=0))
    offered = {t.__name__ for t in supported_tools(ALL_TOOLS, text_only)}
    assert not offered & {
        "generate_image", "attach_images", "create_meme", "fetch_meme", "caption_gif", "render_chart",
        "speak", "play_music", "generate_music", "attach_file", "get_timestamp",
    }
    assert {"WebSearch", "recall", "set_reminder", "Bash"} <= offered
