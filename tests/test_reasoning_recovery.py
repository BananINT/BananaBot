"""
Tests for the inline-reasoning recovery in engines._finalize.

What this protects is not cosmetic. A thought block left in the reply is
posted to Discord, and the next request reads that message back as one of our
own turns — so the model is shown its previous reasoning as though it had said
it out loud, which Google explicitly tells you not to do with Gemma 4. The
usual path never gets there (a well-templated server sends reasoning on its
own channel, and it goes to the trace thread); this is the net for when the
server's chat template is stale and the markers land in the text instead.

No token, no network and no model: `_finalize` is pure given an accumulator.
"""
from __future__ import annotations

import os

import pytest

# config.py exits the process on a missing variable, and it's imported
# transitively by nearly everything. Satisfy it before the first import.
for _key in (
    "DISCORD_TOKEN",
    "SYSTEM_PROMPT",
    "TLDR_PROMPT",
    "TRANSLATE_PROMPT",
    "BANANA_REACTION_PROMPT",
    "SUMMARY_REACTION_PROMPT",
):
    os.environ.setdefault(_key, "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.engines import (  # noqa: E402
    GenerationRequest,
    InferenceEngine,
    StreamAccumulator,
)


class _StubEngine(InferenceEngine):
    """Just enough engine to reach `_finalize`, which is what's under test."""

    async def create_client(self): ...
    async def close_client(self, client): ...
    async def is_reachable(self, client) -> bool: ...
    async def list_available_models(self, client) -> list[str]: ...
    async def list_loaded_models(self, client) -> list[str]: ...
    async def load_model(self, client, model) -> None: ...
    async def unload_model(self, client, model): ...
    def connection_error_hint(self) -> str: ...
    def describe(self) -> str: ...
    async def _generate(self, request, acc) -> None: ...


def finalize(reply: str, *, reasoning: str = "") -> tuple[str, str]:
    """Run one reply through the real `_finalize`. Returns (reply, reasoning)."""
    request = GenerationRequest(
        client=None,
        system_prompt="",
        messages=[],
        username="tester",
        model_id="gemma-4-26b-it",
    )
    acc = StreamAccumulator("gemma-4-26b-it", None)
    acc.reply = reply
    acc.reasoning = reasoning

    result = _StubEngine()._finalize(request, acc)
    return result.reply, result.reasoning


@pytest.mark.parametrize(
    "name, reply, expected_reply, expected_reasoning",
    [
        # Gemma 4's own delimiters, which reach the reply only when the
        # server's template is out of date — the case the trace thread and
        # clean_bot_message between them would otherwise never catch.
        (
            "gemma4",
            "<|channel>thought I should check.<channel|>The answer is 42.",
            "The answer is 42.",
            "I should check.",
        ),
        # Gemma 4 emits one of these with thinking disabled. Nothing to file
        # under reasoning, but it still has to come off the reply.
        (
            "gemma4 empty block",
            "<|channel>thought<channel|>The answer is 42.",
            "The answer is 42.",
            "",
        ),
        # One reply accumulates across every tool round, so a model that
        # thinks before each round leaves several blocks. All of them are
        # stripped, so all of them have to be kept.
        (
            "gemma4 once per tool round",
            "<|channel>thought first<channel|>A <|channel>thought second<channel|>B",
            "A B",
            "first\n\nsecond",
        ),
        # Cut off mid-thought: the block runs to the end of the reply rather
        # than failing to match and being shown to the user.
        (
            "gemma4 unclosed",
            "<|channel>thought cut off mid-thou",
            "",
            "cut off mid-thou",
        ),
        # The conventions that worked before Gemma 4 still do.
        ("thought", "<thought>hmm</thought>Hello.", "Hello.", "hmm"),
        ("think", "<think>hmm</think>Hello.", "Hello.", "hmm"),
        ("bracket", "[THOUGHT]hmm[/THOUGHT]Hello.", "Hello.", "hmm"),
        ("bracket reasoning", "[REASONING]hmm[/REASONING]Hi.", "Hi.", "hmm"),
        # A reply with no reasoning in it is left exactly as it came.
        ("none", "Just a plain answer.", "Just a plain answer.", ""),
    ],
)
def test_inline_reasoning_is_lifted_out(
    name: str, reply: str, expected_reply: str, expected_reasoning: str
) -> None:
    got_reply, got_reasoning = finalize(reply)
    assert got_reply == expected_reply
    assert got_reasoning == expected_reasoning


def test_separate_reasoning_channel_is_left_alone() -> None:
    """Recovery is a fallback. A backend that already separated the channel
    has told us where the thought ends, and re-parsing the reply on top of
    that could only cut into the answer."""
    reply, reasoning = finalize(
        "The <thought> tag delimits reasoning.", reasoning="already separated"
    )
    assert reply == "The <thought> tag delimits reasoning."
    assert reasoning == "already separated"
