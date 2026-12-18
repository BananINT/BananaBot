"""Per-request context: neutral binding, the legacy shim, and DiscordAdapter."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from bananabot.platform.adapter import PlatformAdapter
from bananabot.platform.capabilities import capabilities_of
from bananabot.platform.discord.adapter import DiscordAdapter, discord_adapter_for
from bananabot.platform.discord.convert import to_message
from bananabot.platform.discord.request import bind_discord, handles
from bananabot.platform.request import current_request, is_bound
from bananabot.tools import discord_context

ME = 100


class Chan:
    def __init__(self, cid=5, guild="g", name="general"):
        self.id, self.guild, self.name = cid, guild, name


class Client:
    user = SimpleNamespace(id=ME, display_name="bot", name="bot", bot=True)


def test_unbound_is_empty():
    assert not is_bound()
    ctx = current_request()
    assert ctx.platform is None and ctx.capabilities == frozenset()
    assert discord_context.current().channel is None


def test_bind_neutral_fields_and_unbind():
    client, chan = Client(), Chan()
    with bind_discord(client, chan, 7, "ann", anchor_message_id=9):
        ctx = current_request()
        assert ctx.platform == "discord"
        assert ctx.conversation.id == "discord:5"
        assert ctx.requester.id == "discord:7" and ctx.requester_id_str == "discord:7"
        assert ctx.anchor_message_id == "discord:9"
        assert handles().channel is chan
    assert not is_bound()


def test_nesting_restores_outer():
    with bind_discord(None, Chan(1), 1, "a"):
        with bind_discord(None, Chan(2), 2, "b"):
            assert discord_context.current().requester_id == 2
        assert discord_context.current().requester_id == 1


async def test_isolated_across_tasks():
    async def run(n):
        with bind_discord(None, Chan(n), n, f"u{n}"):
            await asyncio.sleep(0.01)
            return discord_context.current().channel.id, current_request().requester.name

    assert await asyncio.gather(run(1), run(2)) == [(1, "u1"), (2, "u2")]


def test_shim_attribute_parity():
    client, chan = Client(), Chan()
    with discord_context.bind(client, chan, 7, "ann", anchor_message_id=9):
        c = discord_context.current()
        assert (c.bot, c.channel, c.guild) == (client, chan, "g")
        assert (c.requester_id, c.requester_name, c.anchor_message_id) == (7, "ann", 9)
        assert c.seen is current_request().seen


def test_shim_positional_and_keyword_bind():
    with discord_context.bind(None, Chan()):
        assert discord_context.current().requester_id == 0
    with discord_context.bind(bot=None, channel=Chan(), requester_id=7, anchor_message_id=9):
        assert discord_context.current().anchor_message_id == 9


def test_anchor_update_both_forms():
    with bind_discord(None, Chan(), 7, "a", anchor_message_id=9):
        discord_context.update_anchor_message_id(42)
        assert discord_context.current().anchor_message_id == 42
        assert current_request().anchor_message_id == "discord:42"


def test_note_messages_records_attachments():
    att = SimpleNamespace(id=11)
    msg = SimpleNamespace(id=10, attachments=[att])
    with bind_discord(None, Chan(), 7, "a"):
        discord_context.note_messages([msg, SimpleNamespace(id=12, attachments=[])])
        assert discord_context.current().seen == {10: msg, 11: msg}


# ── adapter ──────────────────────────────────────────────────────────────────

def test_adapter_protocol_and_capabilities():
    adapter = DiscordAdapter(Client())
    assert isinstance(adapter, PlatformAdapter)
    assert adapter.limits.max_message_len == 2000
    assert adapter.self_user.id == f"discord:{ME}"
    assert capabilities_of(adapter) == {
        "Editable", "History", "Typing", "Threads", "Reactions",
        "Interactive", "Polls", "Directory", "Commands", "Voice", "VoiceChannels",
    }


def test_adapter_cache_per_client():
    a, b = Client(), Client()
    assert discord_adapter_for(a) is discord_adapter_for(a)
    assert discord_adapter_for(a) is not discord_adapter_for(b)


def test_bound_context_reports_capabilities():
    with bind_discord(Client(), Chan(), 7, "a"):
        assert "Editable" in current_request().capabilities


def _msg(*, author_id=7, content="hi", guild="g", mentions=(), attachments=(), reference=None):
    author = SimpleNamespace(id=author_id, display_name="x", name="x", bot=False)
    channel = SimpleNamespace(id=5, guild=guild, name="c")
    return SimpleNamespace(
        id=1, author=author, channel=channel, content=content, clean_content=content,
        mentions=list(mentions), attachments=list(attachments), reference=reference,
        created_at=None, edited_at=None, embeds=[], poll=None,
    )


def _addressed(raw):
    adapter = DiscordAdapter(Client())
    return adapter.is_addressed(to_message(raw, bot_id=ME))


def test_is_addressed_cases():
    me = Client.user
    assert _addressed(_msg(guild=None))  # DM
    assert _addressed(_msg(mentions=[me], content="@bot hi"))
    assert _addressed(_msg(content=f"<@{ME}> hi"))
    assert not _addressed(_msg(content="hello"))
    assert not _addressed(_msg(author_id=ME, guild=None))  # ourselves

    voice = SimpleNamespace(
        id=3, filename="v.ogg", is_voice_message=lambda: True, duration=1.0,
        content_type="audio/ogg", size=1, url="",
    )
    ours = SimpleNamespace(resolved=SimpleNamespace(author=SimpleNamespace(id=ME)), message_id=2)
    theirs = SimpleNamespace(resolved=SimpleNamespace(author=SimpleNamespace(id=8)), message_id=2)
    assert _addressed(_msg(attachments=[voice], reference=ours))
    assert not _addressed(_msg(attachments=[voice], reference=theirs))
    assert not _addressed(_msg(attachments=[voice]))
