"""
The @mention/DM answer path in the platform-neutral core.

A fake non-Discord platform drives `handle_message` -> `answer_message` ->
`run_managed_request` with no Discord object anywhere, and a Discord message
is checked against what the cog's old `_answer` built.
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bananabot.pipeline import answer, context, generation
from bananabot.settings.config import config
from bananabot.pipeline.core import handle_message
from bananabot.engines.llm_client import set_llm_client
from bananabot.platform import record
from bananabot.interfaces.messages import MessageRef
from fakes import BOT, CONV, T0, FakeAdapter, FakeSink, NoHistoryAdapter, msg

_T0 = T0
_msg = msg


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(config, "message_record_per_conversation", 200)
    monkeypatch.setattr(config, "message_record_retention_days", 30)
    monkeypatch.setattr(record, "_last_age_sweep", 0.0)
    context._anchors.clear()
    monkeypatch.setattr(answer, "auto_recall_note", AsyncMock(return_value=""))
    monkeypatch.setattr(answer, "get_all_tools", lambda **_: [])
    from bananabot.access.rate_limiter import check_rate_limit  # noqa: F401
    monkeypatch.setattr("bananabot.pipeline.core.check_rate_limit", AsyncMock(return_value=(True, 0)))
    set_llm_client(object())
    seen: dict = {}

    async def fake_resolve_model(client=None):
        seen["client"] = client
        return "fake-model"

    async def fake_generate(**kwargs):
        seen.update(kwargs)
        await kwargs["on_update"]("Hi there.", "fake-model", "writing")
        return ("Hi there.", "fake-model", False, 3, 1.0, "", [])

    monkeypatch.setattr(generation, "resolve_model", fake_resolve_model)
    monkeypatch.setattr(generation, "generate_response", fake_generate)
    monkeypatch.setattr("bananabot.settings.flags.is_locked", lambda: False)
    yield seen
    context._anchors.clear()
    set_llm_client(None)
    record.close()


def _prompt(seen: dict) -> str:
    return "\n".join(
        m.content if isinstance(m.content, str) else str(m.content) for m in seen["messages"]
    )


async def test_a_fake_platform_is_answered_end_to_end(_env):
    adapter = FakeAdapter([_msg(1, "earlier line"), _msg(2, "second line")])
    trigger = _msg(3, "@Banana what's up?", mentions=(BOT,))
    assert await handle_message(adapter, trigger) is True

    # The reply went to the platform's own sink; the model was reached through
    # the process-wide client, not a Discord bot.
    assert [c.text for c in adapter.sink.sent if "Hi there." in c.text]
    assert _env["client"] is not None
    # Formatting rules for a plain-text platform, not Discord's.
    system = _env["system_prompt"]
    assert context.transcript_guide("Banana", "plain") in system
    assert context.transcript_guide("Banana", "discord") not in system
    assert "Discord channel" not in system
    # History came through `fetch_history`, oldest first, trigger not doubled,
    # and the own @mention is gone from the question.
    prompt = _prompt(_env)
    assert prompt.index("earlier line") < prompt.index("second line")
    assert prompt.count("what's up?") == 1
    assert "@Banana" not in prompt


async def test_without_history_the_window_comes_from_the_record():
    adapter = NoHistoryAdapter()
    await record.record_many([_msg(1, "remembered one"), _msg(2, "remembered two")])
    window = await context.build_conversation(
        adapter=adapter, conversation=CONV, bot_id=BOT.id, bot_name="Banana",
        text="now", speaker="Alice", trigger=_msg(3, "now"),
    )
    body = window[0].content
    assert body.index("remembered one") < body.index("remembered two")


async def test_a_reply_trigger_quotes_its_parent_through_fetch_message(_env):
    old = _msg(1, "the actual request: summarise the thread")
    adapter = FakeAdapter([old])
    # Newer than the window can hold, so the parent is only reachable by id.
    filler = [_msg(n, f"filler {n}") for n in range(2, 40)]
    adapter.messages += filler
    trigger = _msg(50, "@Banana do it", reply_to="fake:1", mentions=(BOT,))
    await answer.answer_message(adapter, trigger, adapter.sink)
    assert MessageRef("fake:1", CONV.id) in adapter.fetched
    assert "<REPLIED_TO>" in _prompt(_env)
    assert "summarise the thread" in _prompt(_env)


async def test_a_failure_is_reported_privately_through_the_sink(monkeypatch):
    adapter = FakeAdapter([])
    monkeypatch.setattr(answer, "build_conversation", AsyncMock(side_effect=RuntimeError("boom")))
    await answer.answer_message(adapter, _msg(1, "@Banana hi", mentions=(BOT,)), adapter.sink)
    assert len(adapter.sink.private) == 1


def test_the_answer_module_imports_nothing_from_discord():
    source = Path(answer.__file__).read_text()
    assert not re.search(r"^\s*(import|from)\s+\S*discord", source, re.MULTILINE)


# ── Discord parity ────────────────────────────────────────────────────────────

def _old_strip_own_mention(text: str, bot_id: int, display_name: str) -> str:
    """platform/discord/cogs/ask.py `_strip_own_mention` as it was before the move."""
    text = re.sub(rf"<@!?{bot_id}>", "", text)
    return re.sub(rf"@{re.escape(display_name)}(?!\w)", "", text).strip()


@pytest.mark.parametrize(
    "clean, raw",
    [
        ("@BananaBot what time is it?", "<@1000> what time is it?"),
        ("hey @BananaBot, hi @Carol", "hey <@1000>, hi <@3>"),
        ("what time is it? @BananaBot", "what time is it? <@!1000>"),
        ("@BananaBotanist is not us @BananaBot", "x"),
    ],
)
async def test_discord_mention_prompt_matches_the_old_path(clean, raw, monkeypatch):
    from bananabot.platform.discord.adapter import DiscordAdapter
    from bananabot.platform.discord.convert import to_message

    me = SimpleNamespace(id=1000, display_name="BananaBot", name="BananaBot", bot=True)
    carol = SimpleNamespace(id=3, display_name="Carol", name="Carol", bot=False)
    discord_message = SimpleNamespace(
        id=77,
        author=SimpleNamespace(id=2000, display_name="Dave", name="Dave", bot=False),
        guild=object(),
        channel=SimpleNamespace(id=5, name="general", guild=object()),
        mentions=[me, carol],
        content=raw,
        clean_content=clean,
        attachments=[],
        reference=None,
    )
    adapter = DiscordAdapter(SimpleNamespace(user=me))
    neutral = to_message(discord_message, bot_id=1000)

    # What the old `_answer` computed: message_body on the Discord message,
    # then its own mention stripped.
    expected = _old_strip_own_mention(
        context.message_body(discord_message, 1000, "BananaBot"), 1000, "BananaBot"
    )

    built = AsyncMock(return_value=[])
    monkeypatch.setattr(answer, "build_conversation", built)
    monkeypatch.setattr(answer, "run_managed_request", AsyncMock())
    monkeypatch.setattr(answer, "resolve_persona", lambda **_: SimpleNamespace(system_prompt="p"))
    monkeypatch.setattr(answer, "attachment_blobs", AsyncMock(return_value=[]))
    await answer.answer_message(adapter, neutral, FakeSink())

    kwargs = built.await_args.kwargs
    assert kwargs["text"] == expected
    assert kwargs["speaker"] == "Dave"
    assert kwargs["trigger"] is neutral
    assert kwargs["conversation"].id == "discord:5"
