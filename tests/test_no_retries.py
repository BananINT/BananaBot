"""Provider failures must propagate without replaying requests or side effects."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import anthropic
import httpx
import pytest
from openai import BadRequestError

from bananabot.pipeline.context import ChatMessage
from bananabot.interfaces.engine import GenerationRequest
from bananabot.engines.stream import StreamAccumulator
from bananabot.engines.openai_engine import OpenAIEngine, _Payload
from bananabot.engines.anthropic_engine import AnthropicEngine, _RequestState, _new_client


def provider_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://provider.test/chat")
    response = httpx.Response(status, request=request, headers={"retry-after": "10"})
    return httpx.HTTPStatusError("Provider refused request", request=request, response=response)


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("failure", [ConnectionError("connection reset"), provider_error(429), provider_error(500)])
async def test_generation_attempted_once_even_after_tools_and_partial_reply(monkeypatch, partial, failure):
    engine = OpenAIEngine()
    monkeypatch.setattr("bananabot.pipeline.generation.resolve_model", AsyncMock(return_value="test-model"))
    calls = []

    async def generate(request, acc):
        calls.append((request, acc))
        if partial:
            acc.add_reply("Partial answer")
            acc.record_calls([{"id": "write", "name": "Write", "args": {"path": "a.txt"}}])
            acc.record_result("write", "written")
        raise failure

    monkeypatch.setattr(engine, "_generate", generate)
    with pytest.raises(type(failure)) as caught:
        await engine.generate_response(
            client=None, system_prompt="System", messages=[], username="Tester",
        )
    assert caught.value is failure
    assert len(calls) == 1
    _, acc = calls[0]
    assert acc.reply == ("Partial answer" if partial else "")
    assert len(acc.tool_events) == (2 if partial else 0)


@pytest.mark.parametrize("reason", [
    "tools unsupported by template", "response_format unsupported",
    "context length exceeded", "image input is not supported", "stream_options unsupported",
])
async def test_openai_rejection_does_not_resubmit_or_remove_input(reason):
    client = MagicMock()
    response = httpx.Response(400, request=httpx.Request("POST", "https://provider.test/chat"))
    error = BadRequestError(reason, response=response, body={"error": {"message": reason}})
    client.chat.completions.create = AsyncMock(side_effect=error)
    request = GenerationRequest(
        client=client, system_prompt="System", messages=[ChatMessage(role="user", content="Question")],
        username="Tester", model_id="test-model",
    )
    payload = _Payload(request)
    original = payload.build("test-model")
    with pytest.raises(BadRequestError) as caught:
        await OpenAIEngine()._open_stream(StreamAccumulator("test-model", None), payload)
    assert caught.value is error
    client.chat.completions.create.assert_awaited_once()
    assert payload.build("test-model") == original


async def test_anthropic_rejected_thinking_is_not_resubmitted():
    client = MagicMock()
    response = httpx.Response(400, request=httpx.Request("POST", "https://provider.test/messages"))
    error = anthropic.BadRequestError("thinking unsupported", response=response, body={})
    client.messages.create = AsyncMock(side_effect=error)
    state = _RequestState(client, thinking={"type": "disabled"}, tools=[])
    with pytest.raises(anthropic.BadRequestError):
        await AnthropicEngine()._open_stream(StreamAccumulator("test-model", None), [], "System", state)
    client.messages.create.assert_awaited_once()
    assert state.thinking == {"type": "disabled"}


async def test_image_rate_limit_is_not_resubmitted(monkeypatch):
    from bananabot.settings.config import Endpoint
    from bananabot.models.model_backends import OpenAIImageBackend

    backend = OpenAIImageBackend(Endpoint("openai", "api.openai.com", "https", "k"))
    request = AsyncMock(side_effect=provider_error(429))
    monkeypatch.setattr(backend, "_post_generation", request)
    with pytest.raises(httpx.HTTPStatusError):
        await backend.generate("banana", "1024x1024")
    request.assert_awaited_once()


async def test_sdk_clients_disable_automatic_retries():
    openai = await OpenAIEngine().create_client()
    anthropic = _new_client()
    try:
        assert openai.max_retries == 0
        assert anthropic.max_retries == 0
    finally:
        await openai.close()
        await anthropic.close()


@pytest.mark.parametrize("emoji", ["▶️", "▶", "🔄"])
async def test_old_resume_reactions_do_not_trigger_generation(monkeypatch, emoji):
    from types import SimpleNamespace
    from bananabot.access.authorization import authorization_manager
    from bananabot.platform.discord.cogs.reactions import ReactionsCog

    bot = MagicMock()
    bot.user.id = 1
    monkeypatch.setattr(authorization_manager, "has_pending_request", lambda message_id: False)
    payload = SimpleNamespace(emoji=emoji, user_id=2, channel_id=3, message_id=4)
    await ReactionsCog(bot).on_raw_reaction_add(payload)
    bot.get_channel.assert_not_called()


async def test_send_private_error_view_support():
    from bananabot.platform.discord.private_notices import send_private_error

    bot = MagicMock()
    mock_user = MagicMock()
    mock_user.send = AsyncMock(return_value=MagicMock(id=12345))
    bot.get_user.return_value = mock_user

    dummy_view = MagicMock()
    msg = await send_private_error(bot, 456, "Quota exceeded", view=dummy_view)
    mock_user.send.assert_called_once_with(content="Quota exceeded", view=dummy_view)
    assert msg is not None
    assert msg.id == 12345

