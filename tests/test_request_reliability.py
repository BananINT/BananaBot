"""
tests/test_request_reliability.py — the pieces added to keep a request on track:
tool budget, repetition cut-off, empty-stream retries, reply quoting, automatic
memory, outbound proxies, capability hints, search parsing and video captions.
"""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import discord
import pytest


from bananabot.interfaces.tools import tool_metadata
from bananabot.settings.config import config
from bananabot.pipeline.context import Entry, Window
from bananabot.engines.stream import (
    LOOP_COPIES,
    StreamAccumulator,
    is_transient_empty_failure,
    repeated_tail,
    retry_empty_round,
)
from bananabot.tool_runtime.tool_guard import ToolGuard


# ── Tool budget ──────────────────────────────────────────────────────────────

def test_tool_budget_stops_every_tool_after_the_limit():
    with patch.object(config, "max_tool_calls", 3):
        guard = ToolGuard()
    results = [guard.observe("WebSearch", {"query": f"q{n}"}, f"result {n}") for n in range(3)]
    assert "budget" not in results[0] and "budget" not in results[1]
    assert "Tool budget for this reply used up" in results[2]
    assert guard.exhausted
    # Every tool — not only the one that crossed the line — is refused from here.
    assert "budget" in (guard.notice("calculate") or "")
    assert "budget" in guard.observe("calculate", {"expr": "1+1"}, "2")


def test_tool_budget_reads_config_per_request():
    with patch.object(config, "max_tool_calls", 1):
        assert ToolGuard().max_calls == 1
    with patch.object(config, "max_tool_calls", 0):
        assert ToolGuard().max_calls == 1  # never zero: one call always allowed


# ── Repetition cut-off ───────────────────────────────────────────────────────

def test_repeated_tail_finds_a_loop_and_ignores_normal_text():
    phrase = "I will now check the file again to be sure. "
    assert repeated_tail("intro " + phrase * LOOP_COPIES) == len(phrase)
    assert repeated_tail("intro " + phrase * (LOOP_COPIES - 1)) == 0
    prose = " ".join(f"Sentence number {n} says something different." for n in range(80))
    assert repeated_tail(prose) == 0


def test_accumulator_trims_a_looping_reply_to_one_copy():
    acc = StreamAccumulator("model", None)
    phrase = "and then the answer is the same as before, "
    acc.add_reply("Start. ")
    for _ in range(40):
        acc.add_reply(phrase)
        if acc.looping:
            break
    assert acc.looping
    assert acc.reply.count(phrase) < LOOP_COPIES
    assert acc.reply.startswith("Start. ")


# ── Empty-stream retries ─────────────────────────────────────────────────────

class _Status(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"status {status}")
        self.status_code = status


def test_transient_classification():
    assert is_transient_empty_failure(RuntimeError("Stream ended before producing a non-ping SSE event"))
    assert is_transient_empty_failure(
        RuntimeError("Stream produced no non-ping SSE event within 95000ms (max=600000ms)")
    )
    assert is_transient_empty_failure(_Status(503))
    assert not is_transient_empty_failure(_Status(400))
    assert not is_transient_empty_failure(_Status(429))
    assert not is_transient_empty_failure(ValueError("bad tool schema"))


@pytest.mark.asyncio
async def test_retry_resends_a_round_that_produced_nothing():
    acc = StreamAccumulator("model", None)
    run = AsyncMock(side_effect=[RuntimeError("Stream ended before producing a non-ping SSE event"), "ok"])
    with patch.object(config, "stream_retry_attempts", 2), patch("asyncio.sleep", AsyncMock()):
        assert await retry_empty_round(acc, run) == "ok"
    assert run.await_count == 2


@pytest.mark.asyncio
async def test_retry_never_replays_a_round_with_output():
    acc = StreamAccumulator("model", None)

    async def partial():
        acc.add_reply("half an answer")
        raise RuntimeError("Stream ended before producing a non-ping SSE event")

    with patch.object(config, "stream_retry_attempts", 2), patch("asyncio.sleep", AsyncMock()):
        with pytest.raises(RuntimeError):
            await retry_empty_round(acc, partial)
    assert acc.reply == "half an answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", [_Status(400), _Status(429), ValueError("nope")])
async def test_retry_leaves_non_transient_errors_alone(exc):
    acc = StreamAccumulator("model", None)
    run = AsyncMock(side_effect=exc)
    with patch.object(config, "stream_retry_attempts", 3), patch("asyncio.sleep", AsyncMock()):
        with pytest.raises(type(exc)):
            await retry_empty_round(acc, run)
    assert run.await_count == 1


@pytest.mark.asyncio
async def test_retry_gives_up_after_the_configured_attempts():
    acc = StreamAccumulator("model", None)
    run = AsyncMock(side_effect=_Status(503))
    with patch.object(config, "stream_retry_attempts", 2), patch("asyncio.sleep", AsyncMock()):
        with pytest.raises(_Status):
            await retry_empty_round(acc, run)
    assert run.await_count == 3


# ── Reply quoting ────────────────────────────────────────────────────────────

def test_reply_to_a_message_outside_the_window_is_quoted():
    parent = Entry(id=10, author="Alice", text="1. fix the bug 2. write tests")
    current = Entry(id=20, author="Bob", text="do it", parent_id=10, quoted=parent)
    rendered = Window(history=[], current=current).render()
    assert "<REPLIED_TO>" in rendered and "fix the bug" in rendered
    assert "->0 Bob>do it" in rendered
    assert rendered.index("<REPLIED_TO>") < rendered.index("do it")


def test_reply_without_quote_still_marks_unknown_parent():
    current = Entry(id=20, author="Bob", text="do it", parent_id=10)
    rendered = Window(history=[], current=current).render()
    assert "->?" in rendered and "<REPLIED_TO>" not in rendered


def test_memory_note_rides_after_the_current_message():
    window = Window(history=[], current=Entry(id=1, author="A", text="hi there"), note="<MEMORY>x</MEMORY>")
    rendered = window.render()
    assert rendered.index("hi there") < rendered.index("<MEMORY>")


# ── Automatic memory ─────────────────────────────────────────────────────────

def _hit(distance: float, content: str = "Alice prefers Rust", kind: str = "text"):
    return SimpleNamespace(id=7, title="", content=content, kind=kind, distance=distance)


@pytest.mark.asyncio
async def test_auto_recall_includes_close_notes_only():
    from bananabot.tools import knowledge_tools

    search = AsyncMock(return_value=[_hit(0.4), _hit(1.4, "unrelated"), _hit(0.2, kind="image")])
    with patch.object(knowledge_tools, "search_knowledge", search), \
         patch("bananabot.settings.flags.is_auto_memory_enabled", return_value=True), \
         patch("bananabot.tools.families.is_family_enabled", return_value=True):
        note = await knowledge_tools.auto_recall_note("what language does Alice like?")
    assert "<MEMORY" in note and "Alice prefers Rust" in note
    assert "unrelated" not in note


@pytest.mark.asyncio
@pytest.mark.parametrize("auto, family, text", [
    (False, True, "what language does Alice like?"),
    (True, False, "what language does Alice like?"),
    (True, True, "hi"),
])
async def test_auto_recall_gating(auto, family, text):
    from bananabot.tools import knowledge_tools

    search = AsyncMock(return_value=[_hit(0.1)])
    with patch.object(knowledge_tools, "search_knowledge", search), \
         patch("bananabot.settings.flags.is_auto_memory_enabled", return_value=auto), \
         patch("bananabot.tools.families.is_family_enabled", return_value=family):
        assert await knowledge_tools.auto_recall_note(text) == ""
    search.assert_not_awaited()


@pytest.mark.asyncio
async def test_auto_recall_failure_is_silent():
    from bananabot.tools import knowledge_tools

    with patch.object(knowledge_tools, "search_knowledge", AsyncMock(side_effect=RuntimeError("db down"))), \
         patch("bananabot.settings.flags.is_auto_memory_enabled", return_value=True), \
         patch("bananabot.tools.families.is_family_enabled", return_value=True):
        assert await knowledge_tools.auto_recall_note("what language does Alice like?") == ""


# ── Outbound proxies ─────────────────────────────────────────────────────────

def test_proxy_list_parsing_and_redaction():
    from bananabot.network import outbound_proxy

    urls, bad = outbound_proxy._parse(
        "socks5://10.0.0.2:1080\n# comment\nhttp://u:secret@p.example:8080, socks5://10.0.0.2:1080\nnot a proxy"
    )
    assert urls == ["socks5://10.0.0.2:1080", "http://u:secret@p.example:8080"]
    assert bad == ["not a proxy"]
    assert "secret" not in outbound_proxy._redact("http://u:secret@p.example:8080")


def test_set_proxies_persists_and_clears():
    from bananabot.network import outbound_proxy

    store: dict = {}
    with patch.object(outbound_proxy, "save_dict", lambda k, v: store.__setitem__(k, v)), \
         patch.object(outbound_proxy, "load_dict", lambda k: store.get(k, {})):
        assert "Not a proxy URL" in outbound_proxy.set_proxies("ftp://x:21")
        assert outbound_proxy.set_proxies("socks5h://10.0.0.2:1080") == ""
        assert outbound_proxy.pick_proxy() == "socks5h://10.0.0.2:1080"
        assert outbound_proxy.set_proxies("") == ""
        assert outbound_proxy.pick_proxy() is None
        assert outbound_proxy.describe() == "direct (no proxy)"


def test_playwright_proxy_shape():
    from bananabot.network.outbound_proxy import playwright_proxy

    assert playwright_proxy(None) is None
    assert playwright_proxy("socks5h://h:1080") == {"server": "socks5://h:1080"}
    assert playwright_proxy("http://u:p@h:8080") == {"server": "http://h:8080", "username": "u", "password": "p"}


# ── Capability hints ─────────────────────────────────────────────────────────

def _tool(name: str):
    async def fn() -> str:
        return ""
    fn.__name__ = name
    return fn


def test_capability_hints_follow_offered_tools():
    from bananabot.pipeline.answer import build_tool_guidance

    bare = build_tool_guidance(tools=[_tool("calculate")])
    assert "Memory:" not in bare and "News," not in bare
    full = build_tool_guidance(tools=[_tool("recall"), _tool("WebSearch")])
    assert "Memory:" in full and "News," in full


# ── Search parsing ───────────────────────────────────────────────────────────

def test_search_terms_keep_quoted_phrases_and_fold_accents():
    from bananabot.tools.word_match import query_terms

    assert query_terms('Déploiement "build failed" prod') == ["build failed", "deploiement", "prod"]


def test_search_ids_and_bounds():
    from bananabot.platform.discord.tools.search_tools import _id_of, _parse_bound

    assert _id_of("<#123456789012345678>") == 123456789012345678
    assert _id_of("<@!123456789012345678>") == 123456789012345678
    assert _id_of("42") is None  # a short number is a name, not an id
    bound = _parse_bound("https://discord.com/channels/1/2/123456789012345678")
    assert isinstance(bound, discord.Object) and bound.id == 123456789012345678
    ago = _parse_bound("3d")
    assert isinstance(ago, datetime) and (datetime.now(timezone.utc) - ago).days == 3
    assert _parse_bound("2025-01-31").tzinfo is not None
    assert _parse_bound("whenever") is None


# ── Video captions ───────────────────────────────────────────────────────────

def test_vtt_to_text_drops_scrolling_duplicates_and_tags():
    from bananabot.tools.video_tools import vtt_to_text

    vtt = """WEBVTT
Kind: captions
Language: en

00:00:00.000 --> 00:00:02.000
hello <c.colorE5E5E5>everyone</c>

00:00:02.000 --> 00:00:04.000
hello everyone
welcome back

00:00:25.000 --> 00:00:27.000
welcome back
today we cook
"""
    text = vtt_to_text(vtt)
    assert text.count("hello everyone") == 1 and text.count("welcome back") == 1
    assert "<c" not in text and "today we cook" in text
    assert text.splitlines()[0].startswith("[0:00]")


def test_pick_subtitles_prefers_manual_then_video_language():
    from bananabot.tools.video_tools import _pick_subtitles

    vtt = lambda u: [{"ext": "json3", "url": u + ".json"}, {"ext": "vtt", "url": u}]  # noqa: E731
    info = {
        "language": "fr",
        "subtitles": {},
        "automatic_captions": {"en": vtt("auto-en"), "fr": vtt("auto-fr")},
    }
    assert _pick_subtitles(info) == ("auto-fr", "vtt", "fr")
    info["subtitles"] = {"de": vtt("manual-de")}
    assert _pick_subtitles(info) == ("manual-de", "vtt", "de")
    assert _pick_subtitles({}) is None


@pytest.mark.asyncio
async def test_watch_video_refuses_private_addresses():
    from bananabot.tools.video_tools import watch_video

    assert (await watch_video("http://127.0.0.1/video.mp4")).startswith("Error")


@pytest.mark.asyncio
async def test_watch_video_never_downloads_a_live_stream():
    from bananabot.tools import video_tools

    info = {"title": "Live now", "is_live": True, "live_status": "is_live"}
    download = patch.object(video_tools, "_download", side_effect=AssertionError("downloaded a live stream"))
    with patch.object(video_tools, "_extract_info", return_value=info), download, \
         patch("bananabot.network.network_safety.validate_public_url", AsyncMock(return_value="")), \
         patch("bananabot.tools.reloaded_images.can_show_images", return_value=True), \
         patch("bananabot.audio.audio_state.is_transcription_enabled", return_value=True):
        out = await video_tools.watch_video("https://www.youtube.com/watch?v=live")
    assert "Live now" in out and "live or upcoming stream" in out


def test_watch_video_timeout_follows_the_admin_tool_timeout():
    from bananabot.tools.video_tools import watch_video

    with patch.object(config, "tool_timeout_seconds", 30):
        assert tool_metadata(watch_video).timeout() == 300.0
    with patch.object(config, "tool_timeout_seconds", 500):
        assert tool_metadata(watch_video).timeout() == 500.0


def test_find_in_transcript_returns_matching_moments_with_context():
    from bananabot.tools.video_tools import find_in_transcript

    transcript = "\n".join(f"[{n}:00] line {n}" for n in range(60))
    transcript += "\n[60:00] and now the Économie section"
    found = find_in_transcript(transcript, "economie")
    assert found.splitlines() == ["[59:00] line 59", "[60:00] and now the Économie section"]
    spread = find_in_transcript(transcript, "line 1")  # every word, any line containing both
    assert "[1:00] line 1" in spread and "…" in spread
    assert find_in_transcript(transcript, "absent") == ""
