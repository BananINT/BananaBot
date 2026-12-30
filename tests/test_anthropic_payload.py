"""
tests/test_anthropic_payload.py — Unit tests for AnthropicEngine multimodal tool_result embedding.
"""
from __future__ import annotations

import base64
import io
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from PIL import Image
import pytest

from bananabot.engines.anthropic_engine import AnthropicEngine
from bananabot.interfaces.engine import GenerationRequest
from bananabot.engines.stream import StreamAccumulator
from bananabot.tools.history_tools import ReloadedImage


@pytest.mark.asyncio
async def test_anthropic_tool_loop_embeds_reloaded_image_inside_tool_result():
    """Verify that reloaded images are placed directly inside the tool_result content block (Claude Code pattern)."""
    engine = AnthropicEngine()
    acc = StreamAccumulator("claude-3-7-sonnet-20250219", None)

    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 30, 30)).save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    def dummy_recall(name: str):
        """Dummy recall attachment."""
        return f"[Image '{name}' retrieved and attached]"

    dummy_recall.__name__ = "recall_attachment"

    request = GenerationRequest(
        client=None,
        system_prompt="System instructions",
        messages=[SimpleNamespace(role="user", content="Show me the diagram", segments=[], images=[])],
        username="tester",
        model_id="claude-3-7-sonnet-20250219",
        tools=[dummy_recall],
    )

    round_calls = [
        [
            {
                "id": "toolu_123",
                "name": "recall_attachment",
                "args": {"name": "photo.png"},
            }
        ],
        [],  # Second round: no calls, finishes loop
    ]

    recorded_messages = []

    async def mock_run_round(acc, msgs, system, state):
        recorded_messages.append(list(msgs))
        return round_calls.pop(0)

    reloaded_images = [ReloadedImage(name="photo.png", data=png_b64)]

    with patch.object(engine, "_run_round", side_effect=mock_run_round), \
         patch("bananabot.tools.history_tools.take_pending", return_value=reloaded_images), \
         patch("bananabot.engines.anthropic_engine.run_tool", new_callable=AsyncMock, return_value="[Image 'photo.png' retrieved and attached]"):
        await engine._generate(request, acc)

    # In round 2, recorded_messages[1] contains the messages sent after round 1 tool execution.
    assert len(recorded_messages) >= 2
    post_tool_msgs = recorded_messages[1]
    tool_turn = post_tool_msgs[-1]
    assert tool_turn["role"] == "user"

    # Outer content must contain ONLY tool_result blocks (no bare image blocks as siblings)
    assert len(tool_turn["content"]) == 1
    tool_res = tool_turn["content"][0]
    assert tool_res["type"] == "tool_result"
    assert tool_res["tool_use_id"] == "toolu_123"

    # Inside the tool_result, content is an array containing text and image blocks
    assert isinstance(tool_res["content"], list)
    assert len(tool_res["content"]) == 2
    assert tool_res["content"][0] == {
        "type": "text",
        "text": "[Image 'photo.png' retrieved and attached]",
    }
    assert tool_res["content"][1]["type"] == "image"
    assert tool_res["content"][1]["source"]["type"] == "base64"
    assert tool_res["content"][1]["source"]["data"] == png_b64 or len(tool_res["content"][1]["source"]["data"]) > 0

    # StreamAccumulator marks vision as used
    assert acc.used_vision is True
