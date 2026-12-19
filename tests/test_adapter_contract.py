"""The adapter contract (adapter_contract.py) against every adapter we have."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from adapter_contract import CHECKS, ContractEnv
from fakes import CONV, DM, FakeAdapter, NoHistoryAdapter, msg
from bananabot.platform.model import Conversation, Message, User


# ── in-memory platforms ───────────────────────────────────────────────────────

def _fake_env(adapter) -> ContractEnv:
    def make(conv: Conversation, text: str, mention: User | None) -> Message:
        return msg(1, text, conversation=conv, mentions=(mention,) if mention else ())

    return ContractEnv(adapter, CONV, DM, make)


# ── Discord over a stub client ────────────────────────────────────────────────

BOT_ID = 1000


class _StubChannel:
    def __init__(self, cid: int, guild) -> None:
        self.id, self.guild, self.name = cid, guild, "c"
        self.messages: list = []

    async def send(self, content=None, *, files=None, reference=None, **_):
        message = _stub_message(
            len(self.messages) + 100, self, SimpleNamespace(id=BOT_ID, display_name="bot", name="bot", bot=True),
            content or "",
        )
        self.messages.append(message)
        return message

    async def history(self, limit=None, before=None):
        for message in list(reversed(self.messages))[:limit]:
            yield message

    async def fetch_message(self, mid: int):
        return next(m for m in self.messages if m.id == mid)


def _stub_message(mid, channel, author, content, mentions=()):
    return SimpleNamespace(
        id=mid, author=author, channel=channel, guild=channel.guild, content=content,
        clean_content=content, mentions=list(mentions), attachments=[], reference=None,
        created_at=None, edited_at=None, embeds=[], poll=None,
    )


def _discord_env() -> ContractEnv:
    from bananabot.platform.discord.adapter import DiscordAdapter

    me = SimpleNamespace(id=BOT_ID, display_name="bot", name="bot", bot=True)
    channels = {5: _StubChannel(5, object()), 6: _StubChannel(6, None)}
    closed = asyncio.Event()

    async def start(token):
        await closed.wait()

    async def close():
        closed.set()

    client = SimpleNamespace(
        user=me, is_ready=lambda: True, get_channel=channels.get, start=start, close=close,
    )
    adapter = DiscordAdapter(client)  # type: ignore[arg-type]

    def make(conv: Conversation, text: str, mention: User | None) -> Message:
        from bananabot.platform.discord.convert import to_message

        channel = channels[int(conv.id.split(":")[1])]
        mentions = [me] if mention else []
        content = f"<@{BOT_ID}> {text}" if mention else text
        author = SimpleNamespace(id=7, display_name="u", name="u", bot=False)
        return to_message(_stub_message(1, channel, author, content, mentions), bot_id=BOT_ID)

    return ContractEnv(
        adapter, Conversation("discord:5", "group"), Conversation("discord:6", "dm"), make,
        unsupported={},
    )


CASES = {
    "fake-with-history": lambda: _fake_env(FakeAdapter()),
    "fake-without-history": lambda: _fake_env(NoHistoryAdapter()),
    "discord-stub": _discord_env,
}


@pytest.mark.parametrize("check", sorted(CHECKS))
@pytest.mark.parametrize("case", sorted(CASES))
async def test_adapter_contract(case: str, check: str):
    env = CASES[case]()
    if check in env.unsupported:
        pytest.skip(env.unsupported[check])
    await CHECKS[check](env)


async def test_discord_login_failure_is_an_adapter_start_error():
    import discord

    from bananabot.platform.adapter import AdapterStartError
    from bananabot.platform.discord.adapter import DiscordAdapter

    closed: list[bool] = []

    async def start(token):
        raise discord.LoginFailure("Improper token")

    async def close():
        closed.append(True)

    adapter = DiscordAdapter(SimpleNamespace(start=start, close=close))  # type: ignore[arg-type]
    with pytest.raises(AdapterStartError, match="rejected the bot token"):
        await adapter.start()
    assert closed  # the half-started client is closed


async def test_discord_start_passes_the_configured_token():
    from bananabot.config import config
    from bananabot.platform.discord.adapter import DiscordAdapter

    seen: list[str] = []

    async def start(token):
        seen.append(token)

    async def close(): ...

    await DiscordAdapter(SimpleNamespace(start=start, close=close)).start()  # type: ignore[arg-type]
    assert seen == [config.discord_token]
