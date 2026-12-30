"""core.handle_message writes what a platform without History needs remembered."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from bananabot.pipeline import core
from bananabot.settings.config import config
from bananabot.platform import record
from bananabot.interfaces.adapter import Content
from bananabot.interfaces.reply import SentMessage
from bananabot.platform.reply_recording import recording
from bananabot.platform.reply_recording import _flushes, drain_recordings
from fakes import ALICE, BOT, CONV, DM, FakeAdapter, NoHistoryAdapter, msg


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(config, "message_record_per_conversation", 200)
    monkeypatch.setattr(config, "message_record_retention_days", 30)
    monkeypatch.setattr(record, "_last_age_sweep", 0.0)
    monkeypatch.setattr(core, "check_rate_limit", AsyncMock(return_value=(True, 0)))


async def _ids() -> list[str]:
    return [m.id for m in await record.recent(CONV.id, 50)]


async def test_every_message_is_recorded_even_when_not_addressed():
    adapter = NoHistoryAdapter()
    chatter = msg(1, "just talking")
    assert await core.handle_message(adapter, chatter, answer=AsyncMock()) is False
    other_bot = msg(2, "beep", author=type(ALICE)("fake:other", "Other", True))
    await core.handle_message(adapter, other_bot, answer=AsyncMock())
    await core.handle_message(adapter, msg(3, "hi", author=BOT), answer=AsyncMock())
    assert await _ids() == ["fake:1", "fake:2", "fake:3"]


async def test_a_platform_with_history_is_not_recorded_by_the_core():
    await core.handle_message(FakeAdapter(), msg(1, "hello"), answer=AsyncMock())
    assert await _ids() == []


async def test_recording_off_records_nothing(monkeypatch):
    monkeypatch.setattr(config, "message_record_per_conversation", 0)
    await core.handle_message(NoHistoryAdapter(), msg(1, "hello"), answer=AsyncMock())
    assert await _ids() == []


async def test_our_replies_are_recorded_with_their_final_text(monkeypatch):
    monkeypatch.setattr("bananabot.platform.reply_recording.EDIT_WRITE_SECONDS", 0.05)
    class EditableSink(NoHistoryAdapter().sink.__class__):
        async def edit(self, sent, content):
            return SentMessage(sent.ref, content)

    adapter = NoHistoryAdapter()
    sink = recording(EditableSink(), adapter)
    assert recording(sink, adapter) is sink  # idempotent
    first = await sink.send_first(Content("draft"))
    await sink.send_next(Content("page two"))
    writes: list[str] = []
    real = record.record

    async def spy(message, **kwargs):
        writes.append(message.text)
        await real(message, **kwargs)

    monkeypatch.setattr(record, "record", spy)
    for text in ("d1", "d2", "d3", "final"):
        await sink.edit(first, Content(text))
    await asyncio.sleep(0.2)
    assert writes.count("final") == 1 and "d1" not in writes  # coalesced
    texts = {m.id: (m.text, m.author.id) for m in await record.recent(CONV.id, 50)}
    assert texts["fake:out1"] == ("final", BOT.id)
    assert texts["fake:out2"][0] == "page two"


async def test_a_platform_with_history_keeps_its_sink_unwrapped():
    adapter = FakeAdapter()
    sink = recording(adapter.sink, adapter)
    await sink.send_first(Content("hello"))
    assert await _ids() == []


async def test_the_rate_limit_notice_is_recorded_too(monkeypatch):
    monkeypatch.setattr(core, "check_rate_limit", AsyncMock(return_value=(False, 5)))
    adapter = NoHistoryAdapter()
    await core.handle_message(adapter, msg(1, "hi", conversation=DM))
    assert any(m.author.id == BOT.id for m in await record.recent(DM.id, 10))


async def test_drain_recordings_writes_pending_edits_at_once(monkeypatch):
    from bananabot.platform import reply_recording as reply

    monkeypatch.setattr(reply, "EDIT_WRITE_SECONDS", 60.0)  # would never fire in the test

    class EditableSink(NoHistoryAdapter().sink.__class__):
        async def edit(self, sent, content):
            return SentMessage(sent.ref, content)

    adapter = NoHistoryAdapter()
    sink = recording(EditableSink(), adapter)
    first = await sink.send_first(Content("draft"))
    await sink.edit(first, Content("the final text"))
    texts = {m.id: m.text for m in await record.recent(CONV.id, 50)}
    assert texts[first.ref.id] == "draft"  # the edit is still waiting
    assert _flushes

    await asyncio.wait_for(drain_recordings(), 2)

    texts = {m.id: m.text for m in await record.recent(CONV.id, 50)}
    assert texts[first.ref.id] == "the final text"
    await asyncio.sleep(0)
    assert not _flushes
    await drain_recordings()  # nothing pending: a no-op


def test_the_recording_sink_delegates_every_member_of_the_contract():
    from bananabot.interfaces.reply import ReplySink
    from bananabot.platform.reply_recording import _RecordingSink

    public = {n for n in {*vars(ReplySink), *ReplySink.__annotations__} if not n.startswith("_")}
    assert public <= set(vars(_RecordingSink))
