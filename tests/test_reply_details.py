"""Reply details: what the engines capture, how it is stored, and the footer."""
import asyncio
import json
import sqlite3
import time
from types import SimpleNamespace as NS

import pytest

import bananabot.engines
from bananabot.pipeline import generation, reply_details
from bananabot.settings.config import config
from bananabot.pipeline.context import ChatMessage, clean_bot_message, fit_messages_to_context
from bananabot.interfaces.engine import GenerationRequest, GenerationResult
from bananabot.interfaces import reply_metadata
from bananabot.engines.stream import StreamAccumulator
from bananabot.engines.anthropic_engine import AnthropicEngine, _BlockTracker, _consume_event
from bananabot.engines.lmstudio_engine import LMStudioEngine, _wrap_tool
from bananabot.engines.openai_engine import OpenAIEngine
from bananabot.rendering.reply_footer import get_footer_text, get_message_footer
from bananabot.knowledge.persona_manager import DEFAULT_PERSONA, SERIOUS_PERSONA
from bananabot.platform import record
from bananabot.interfaces.reply_metadata import ReplyDetails
from bananabot.interfaces.messages import MessageRef
from bananabot.interfaces.reply import SentMessage
from bananabot.tool_runtime.tool_guard import ToolGuard

from fakes import FakeSink


# ── Fake OpenAI stream ────────────────────────────────────────────────────────

def chunk(content=None, *, reasoning=None, call=None, usage=None, model=None):
    calls = [NS(index=0, id="c1", function=NS(name=call[0], arguments=call[1]))] if call else None
    choices = []
    if content or reasoning or call:
        delta = NS(content=content, reasoning_content=reasoning, tool_calls=calls)
        choices = [NS(delta=delta, finish_reason=None)]
    return NS(choices=choices, usage=usage, model=model)


def usage(prompt, completion, cached=None, thinking=None, **extra):
    return NS(
        prompt_tokens=prompt, completion_tokens=completion,
        prompt_tokens_details=None if cached is None else NS(cached_tokens=cached),
        completion_tokens_details=None if thinking is None else {"reasoning_tokens": thinking},
        **extra,
    )


class Stream:
    def __init__(self, chunks, delay=0.0):
        self.chunks, self.delay = list(chunks), delay

    def __aiter__(self):
        return self

    async def __anext__(self):
        await asyncio.sleep(self.delay)
        if not self.chunks:
            raise StopAsyncIteration
        return self.chunks.pop(0)

    async def close(self):
        pass


def client_for(*rounds):
    queue = [Stream(r) for r in rounds]

    async def create(**kwargs):
        return queue.pop(0)

    return NS(chat=NS(completions=NS(create=create)))


def echo(text: str = "") -> str:
    """Echo the text."""
    return "Error: nope" if text == "bad" else text


async def run_openai(*rounds, tools=None, enable_thinking=None):
    engine = OpenAIEngine()
    request = GenerationRequest(
        client=client_for(*rounds), system_prompt="s", messages=[], username="u",
        model_id="org/asked", tools=tools, enable_thinking=enable_thinking,
    )
    acc = StreamAccumulator("org/asked", None)
    await engine._generate(request, acc)
    return engine._finalize(request, acc)


async def test_rounds_are_summed_and_input_is_the_last_rounds(monkeypatch):
    monkeypatch.setattr(config, "temperature", 0.4)
    result = await run_openai(
        [
            chunk(reasoning="hmm", model="served-x"),
            chunk(call=("echo", '{"text": "bad"}')),
            # A running total on two chunks counts once.
            chunk(usage=usage(100, 10, cached=20, thinking=4)),
            chunk(usage=usage(100, 30, cached=20, thinking=8)),
        ],
        [chunk("done"), chunk(usage=usage(150, 5, cached=100))],
        tools=[echo], enable_thinking=True,
    )
    d = result.details
    assert result.token_count == d.output_tokens == 35
    assert not d.output_estimated
    assert (d.input_tokens, d.cached_tokens) == (150, 100)
    assert (d.thinking_tokens, d.thinking_estimated) == (8, False)
    assert d.requested_model == "org/asked" and d.served_model == "served-x"
    assert d.backend == "OpenAI-compatible"
    assert (d.rounds, d.temperature, d.thinking_enabled, d.reasoned) == (2, 0.4, True, True)
    assert [(t["name"], t["failed"]) for t in d.tools] == [("echo", True)]
    assert d.tools[0]["seconds"] >= 0
    assert d.tokens_per_second is None  # too quick to mean anything
    assert result[:7] == tuple(result)[:7]


async def test_a_round_without_usage_marks_the_total_estimated():
    result = await run_openai(
        [chunk(call=("echo", '{"text": "hi"}')), chunk(usage=usage(100, 30))],
        [chunk("a"), chunk("b")],
        tools=[echo],
    )
    d = result.details
    assert d.output_tokens == 32 and d.output_estimated
    assert d.input_tokens is None and d.cached_tokens is None  # the last round said nothing
    assert d.thinking_tokens is None and not d.reasoned
    assert d.tools[0]["failed"] is False


@pytest.mark.parametrize("extra", [
    {}, {"prompt_tokens_details": None, "completion_tokens_details": None},
    {"prompt_tokens_details": {}, "completion_tokens_details": NS()},
])
async def test_missing_usage_details(extra):
    result = await run_openai([chunk("x"), chunk(usage=NS(prompt_tokens=3, completion_tokens=2, **extra))])
    d = result.details
    assert (d.input_tokens, d.output_tokens, d.cached_tokens, d.thinking_tokens) == (3, 2, None, None)


async def test_unreported_thinking_is_estimated_from_its_share():
    result = await run_openai(
        [chunk(reasoning="r" * 30), chunk("a" * 10), chunk(usage=usage(5, 100))]
    )
    assert (result.details.thinking_tokens, result.details.thinking_estimated) == (75, True)


async def test_nothing_reported_at_all_is_estimated():
    d = (await run_openai([chunk("a"), chunk("b")])).details
    assert (d.output_tokens, d.output_estimated, d.input_tokens) == (2, True, None)


async def test_first_token_and_generation_time(monkeypatch):
    monkeypatch.setattr(reply_metadata, "MIN_RATE_SECONDS", 0.01)
    engine = OpenAIEngine()
    stream = Stream([chunk("a"), chunk("b"), chunk(usage=usage(1, 20))], delay=0.05)

    async def create(**kwargs):
        return stream

    request = GenerationRequest(
        client=NS(chat=NS(completions=NS(create=create))), system_prompt="s",
        messages=[], username="u", model_id="m",
    )
    acc = StreamAccumulator("m", None)
    await engine._generate(request, acc)
    d = acc.details()
    assert d.first_token_seconds >= 0.04 and d.generation_seconds >= 0.09
    assert d.tokens_per_second == 20 / d.generation_seconds


async def test_approval_waits_are_not_tool_time():
    op = generation.ActiveOp()
    op.pause_status = "waiting"
    await asyncio.sleep(0.05)
    op.pause_status = None
    waited = op.paused_seconds
    assert waited >= 0.04
    await asyncio.sleep(0.02)
    assert op.paused_seconds == waited


# ── Anthropic ─────────────────────────────────────────────────────────────────

async def test_anthropic_counts_cache_reads_and_takes_the_last_output():
    acc = StreamAccumulator("claude", None)
    acc.begin_round()
    blocks = _BlockTracker()
    start = NS(model="claude-x-20260101", usage=NS(
        input_tokens=10, cache_read_input_tokens=90, cache_creation_input_tokens=None, output_tokens=1,
    ))
    events = [
        NS(type="message_start", message=start),
        NS(type="content_block_start", index=0, content_block=NS(type="text")),
        NS(type="content_block_delta", index=0, delta=NS(type="text_delta", text="hi")),
        NS(type="message_delta", usage=NS(output_tokens=4), delta=NS(stop_reason=None)),
        NS(type="message_delta", usage=NS(output_tokens=9), delta=NS(stop_reason="end_turn")),
    ]
    for event in events:
        await _consume_event(event, acc, blocks)
    acc.end_round()
    d = acc.details()
    assert (d.input_tokens, d.cached_tokens, d.output_tokens) == (100, 90, 9)
    assert d.served_model == "claude-x-20260101" and d.stop_reason == "end_turn"
    assert d.temperature is None
    assert AnthropicEngine.display_name == "Anthropic"


# ── LM Studio ─────────────────────────────────────────────────────────────────

async def test_lmstudio_plain_stats():
    acc = StreamAccumulator("m", None)
    acc.begin_round()
    acc.add_reply("hello", 3)
    LMStudioEngine._adopt_stats(acc, NS(
        prompt_tokens_count=12, predicted_tokens_count=4, tokens_per_second=33.0, stop_reason="eosFound",
    ))
    acc.end_round()
    d = acc.details()
    assert (d.input_tokens, d.output_tokens, d.stop_reason, d.tokens_per_second) == (12, 4, "eosFound", 33.0)


async def test_lmstudio_act_results_are_matched_to_their_runs():
    acc = StreamAccumulator("m", None)
    wrapped = _wrap_tool(echo, acc, ToolGuard())
    good, bad = await wrapped(text="é"), await wrapped(text="bad")
    acc.record_calls([{"id": i, "name": "echo"} for i in ("1", "2", "3")])
    LMStudioEngine._record_act_result(acc, "1", json.dumps(good, ensure_ascii=False))
    LMStudioEngine._record_act_result(acc, "2", json.dumps(bad, ensure_ascii=False))
    LMStudioEngine._record_act_result(acc, "3", '"no such tool"')
    tools = acc.details().tools
    assert [t["failed"] for t in tools] == [False, True, True]
    assert tools[0]["seconds"] is not None and tools[2]["seconds"] is None


# ── Context ───────────────────────────────────────────────────────────────────

def test_fitting_reports_what_it_dropped():
    dropped = []
    messages = [ChatMessage(role="user", content="x" * 4000) for _ in range(4)]
    kept = fit_messages_to_context(
        system_prompt="", messages=messages, tools=None, context_length=2500,
        reserve=100, on_dropped=dropped.append,
    )
    assert sum(dropped) == 4 - len(kept) > 0


# ── Storage ───────────────────────────────────────────────────────────────────

def test_json_round_trip_ignores_unknown_and_defaults_missing():
    d = ReplyDetails(output_tokens=3, tools=[{"name": "a", "seconds": None, "failed": False}])
    assert ReplyDetails.from_json(d.to_json()) == d
    assert ReplyDetails.from_json('{"output_tokens": 1, "new_field": 2}') == ReplyDetails(output_tokens=1)


async def test_save_load_latest_with_recording_off(monkeypatch):
    monkeypatch.setattr(config, "message_record_per_conversation", 0)
    await reply_details.save(["fake:1", "fake:2"], "fake:room", ReplyDetails(output_tokens=1))
    await reply_details.save(["fake:3"], "fake:room", ReplyDetails(output_tokens=2))
    assert (await reply_details.load("fake:2")).output_tokens == 1
    assert (await reply_details.latest("fake:room")).output_tokens == 2
    assert await reply_details.load("fake:9") is None
    assert await reply_details.latest("fake:other") is None


async def test_retention_sweeps_details(monkeypatch):
    monkeypatch.setattr(config, "message_record_retention_days", 1)
    await reply_details.save(["fake:1"], "fake:room", ReplyDetails())
    with record._db() as conn, conn:
        conn.execute("UPDATE reply_details SET created_at = ?", (time.time() - 2 * 86400,))
    await record.sweep()
    assert await reply_details.load("fake:1") is None


async def test_a_version_1_database_is_upgraded():
    path = record.db_path()
    record.close()
    old = sqlite3.connect(path)
    old.executescript(
        "CREATE TABLE messages (platform TEXT, conversation_id TEXT, message_id TEXT, created_at REAL);"
        "INSERT INTO messages VALUES ('fake', 'fake:room', 'fake:1', 1e12);"
        "PRAGMA user_version = 1;"
    )
    old.close()
    await reply_details.save(["fake:1"], "fake:room", ReplyDetails(rounds=1))
    assert (await reply_details.load("fake:1")).rounds == 1
    with record._db() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 1


# ── Footer ────────────────────────────────────────────────────────────────────

def calls(*names, failed=()):
    events = []
    for i, name in enumerate(names):
        events.append({"type": "call", "id": str(i), "name": name})
        events.append({"type": "result", "id": str(i), "content": "", "failed": i in failed})
    return events


def test_footer_as_planned():
    details = ReplyDetails(
        output_tokens=838, thinking_tokens=610, reasoned=True,
        tools=reply_details.tools_from_events(calls("WebSearch", "Bash", "WebSearch", "WebSearch")),
    )
    text = get_footer_text("aztek/unsloth/gemma-4-E4B-GGUF", details=details)
    assert text == "💭 gemma-4-E4B • 🧰 WebSearch ×3, Bash • 838 tok (💭 610)"


def test_footer_tools():
    events = calls("a", "b", "c", "d", "e", "a", failed=(1,))
    assert get_footer_text("m", tool_events=events) == "m • 🧰 a ×2, b, c +2 (1 failed)"
    assert get_footer_text("m", tool_events=[{"type": "thinking", "content": "x"}]) == "💬 m"
    assert get_footer_text("m", tool_events=[{"type": "artifact", "content": "x"}]) == "💬 m"
    hostile = get_footer_text("m", tool_events=calls("@everyone\n# `x" + "y" * 80))
    assert "\n" not in hostile and "@" not in hostile and "`" not in hostile and len(hostile) < 60


def test_footer_estimates_persona_and_note():
    details = ReplyDetails(
        output_tokens=10, output_estimated=True, thinking_tokens=4, thinking_estimated=True,
    )
    assert get_footer_text("m", True, "Reacted by Bo", details=details) == (
        "👁️ m • ~10 tok (💭 ~4) • Reacted by Bo"
    )
    assert get_footer_text("m", tokens=5, persona=DEFAULT_PERSONA) == f"💬 m • {DEFAULT_PERSONA.display_label} • 5 tok"
    assert SERIOUS_PERSONA.display_label in get_footer_text("m", persona=SERIOUS_PERSONA)
    assert get_footer_text("m", details=ReplyDetails()) == "💬 m"
    assert get_footer_text("m", details=ReplyDetails(output_tokens=1, thinking_tokens=0)) == "💬 m • 1 tok"


@pytest.mark.parametrize("requested,served,shown", [
    ("openai/gpt-4o", "gpt-4o-2024-08-06", "gpt-4o"),
    ("claude-x", "claude-x-20260101", "claude-x"),
    ("gpt-4o", "gpt-4o-mini", "gpt-4o-mini"),
    ("qwen-3", "qwen-4", "qwen-4"),
    ("auto", "vendor/big-model", "big-model"),
    ("gemma-GGUF", "C:\\models\\gemma.gguf", "gemma"),
    ("m", None, "m"),
])
def test_footer_model(requested, served, shown):
    assert get_footer_text(requested, details=ReplyDetails(served_model=served)) == f"💬 {shown}"


def test_footer_with_tools_is_stripped_from_history():
    footer = get_message_footer("m", tool_events=calls("Bash"), tokens=3)
    assert clean_bot_message(f"Answer.{footer}") == "Answer."


# ── The whole request ─────────────────────────────────────────────────────────

@pytest.fixture
def fake_engine(monkeypatch):
    async def respond(**kwargs):
        await kwargs["on_update"]("done", "asked", "writing")
        details = ReplyDetails(requested_model="asked", output_tokens=7, rounds=1)
        return GenerationResult("done", "asked", False, 7, 1.0, "", [], "stop", details)

    async def resolve(client=None):
        return "asked"

    monkeypatch.setattr(bananabot.engines.engine, "generate_response", respond)
    monkeypatch.setattr(generation, "resolve_model", resolve)
    monkeypatch.setattr(config, "context_length", 8000)


async def ask(sink, **kwargs):
    await generation.run_managed_request(
        sink=sink, system_prompt="p", messages=[ChatMessage(role="user", content="hi")], **kwargs
    )


async def test_a_reply_stores_its_details(fake_engine):
    sink = FakeSink()
    await ask(sink, extra_info="note", persona=SERIOUS_PERSONA)
    stored = await reply_details.load("fake:out1")
    assert stored == await reply_details.latest("fake:room")
    assert (stored.note, stored.context_limit, stored.dropped_messages) == ("note", 8000, 0)
    assert stored.persona == SERIOUS_PERSONA.display_label and stored.persona_is_default is False
    assert stored.queue_seconds >= 0 and stored.total_seconds >= stored.queue_seconds
    assert "7 tok" in sink.sent[-1].text


async def test_a_storage_failure_leaves_the_reply_alone(fake_engine, monkeypatch):
    async def boom(*args):
        raise OSError("disk")

    monkeypatch.setattr(reply_details, "save", boom)
    sink = FakeSink()
    await ask(sink)
    assert sink.sent[-1].text.startswith("done") and not sink.private


async def test_a_finalize_callback_saves_what_it_sent(fake_engine):
    async def finalize(*args):
        assert reply_details.current().output_tokens == 7
        reply_details.note_sent("discord:55")

    async def finalize_quietly(*args):
        pass

    async def update(partial, model, state, sent):
        return sent

    await ask(FakeSink(), on_update_callback=update, on_finalize_callback=finalize)
    assert (await reply_details.load("discord:55")).output_tokens == 7
    assert reply_details.current() is None

    async def streamed(partial, model, state, sent):
        return SentMessage(MessageRef("discord:66", "discord:1"), NS(content=""))

    async def respond(**kwargs):
        await kwargs["on_update"]("x", "asked", "writing")
        return GenerationResult("x", "asked", False, 1, 1.0, "", [], "stop")

    bananabot.engines.engine.generate_response = respond
    await ask(FakeSink(), on_update_callback=streamed, on_finalize_callback=finalize_quietly)
    assert (await reply_details.load("discord:66")).output_tokens == 1
