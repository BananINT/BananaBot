"""
lms.py — Async LM Studio client wrapper.

Responsibilities:
  - Connect to LM Studio via the official async SDK (lmstudio.AsyncClient)
  - Enumerate loaded models
  - Route requests to fast vs. smart model automatically
  - Stream responses with live chunk callbacks and timeout enforcement
  - Expose a cancel handle per-request via AsyncPredictionStream.cancel()
"""
from __future__ import annotations

import asyncio
import base64
import io
import re
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import lmstudio as lms
from lmstudio import Chat

from bananabot.config import config
from bananabot.log import get_logger

log = get_logger(__name__)

# Track loaded models capable of vision
vision_capable_models: set[str] = set()

# ── Complexity heuristic ──────────────────────────────────────────────────────

_COMPLEX_PATTERN = re.compile(
    r"\b(explain|how does|how do|why does|why do|compare|analyze|analyse|write|create|"
    r"build|implement|debug|fix|refactor|code|script|program|function|class|algorithm|"
    r"summarize|summarise|essay|translate|describe in detail|step by step|pros and cons|"
    r"plan|architecture|philosophy|meaning|evaluate|criticize|criticise|theory|"
    r"mathematics|physics|equation|regex)\b",
    re.IGNORECASE,
)


def pick_model(prompt: str, has_images: bool = False) -> str:
    """Return the model identifier best suited for this request."""
    if has_images:
        if config.smart_model in vision_capable_models:
            return config.smart_model
        if config.fast_model in vision_capable_models:
            return config.fast_model
        return config.smart_model or config.fast_model or ""
    if not config.fast_model:
        return config.smart_model or ""
    if not config.smart_model:
        return config.fast_model
    if len(prompt) > 250:
        return config.smart_model
    if _COMPLEX_PATTERN.search(prompt):
        return config.smart_model
    if len(re.findall(r"[.!?]", prompt)) > 3:
        return config.smart_model
    return config.fast_model


# ── Active operations registry ────────────────────────────────────────────────
# Maps channel_id → ActiveOp

@dataclass
class ActiveOp:
    stream: "lms.async_api.AsyncPredictionStream | None" = None
    requester_id: int = 0
    requester_name: str = ""
    aborted_by_id: int | None = None
    aborted_by_name: str = ""


# Global registry (module-level, single-process)
active_ops: dict[int, ActiveOp] = {}


# ── Message type ──────────────────────────────────────────────────────────────

@dataclass
class LmsMessage:
    role: str  # "user" | "assistant" | "system"
    content: str
    images: list[str] = field(default_factory=list)  # base64-encoded images


# ── Utility: list loaded LLM model IDs ───────────────────────────────────────

async def refresh_model_capabilities() -> None:
    """Query LM Studio to detect which loaded models support vision."""
    global vision_capable_models
    try:
        async with lms.AsyncClient(api_host=config.lms_host) as client:
            models = await client.llm.list_loaded()
            new_vision_capable = set()
            for m in models:
                try:
                    info = await m.get_info()
                    if getattr(info, "vision", False):
                        new_vision_capable.add(m.identifier)
                except Exception as e:
                    log.warning(f"Failed to get info for model {m.identifier}: {e}")
            vision_capable_models = new_vision_capable
            log.info(f"Refreshed vision models. Vision capable: {list(vision_capable_models)}")
    except Exception as exc:
        log.warning(f"Could not refresh model capabilities: {exc}")


async def list_loaded_models() -> list[str]:
    """Return identifiers of all LLM models currently loaded in LM Studio."""
    try:
        async with lms.AsyncClient(api_host=config.lms_host) as client:
            models = await client.llm.list_loaded()
            new_vision_capable = set()
            identifiers = []
            for m in models:
                identifiers.append(m.identifier)
                try:
                    info = await m.get_info()
                    if getattr(info, "vision", False):
                        new_vision_capable.add(m.identifier)
                except Exception:
                    pass
            global vision_capable_models
            vision_capable_models = new_vision_capable
            return identifiers
    except Exception as exc:
        log.error(f"Could not list loaded models: {exc}")
        return []


async def count_tokens_for_messages(model_id: str, messages: list[LmsMessage], system_prompt: str) -> int | None:
    """Estimate the token count for a list of messages under a given system prompt."""
    try:
        async with lms.AsyncClient(api_host=config.lms_host) as client:
            model = await client.llm.model(model_id)
            text = system_prompt + "\n"
            for m in messages:
                text += f"{m.role}: {m.content}\n"
            return await model.count_tokens(text)
    except Exception as exc:
        log.warning(f"Could not count tokens for model {model_id}: {exc}")
        return None


# ── Core generation function ──────────────────────────────────────────────────

async def generate_response(
    *,
    system_prompt: str,
    messages: list[LmsMessage],
    username: str,
    force_model: str | None = None,
    on_update: Callable[[str, str], Awaitable[None]] | None = None,
    channel_id: int | None = None,
    response_format: dict | None = None,
) -> tuple[str, str, bool]:
    """
    Stream a chat completion from LM Studio.

    Returns (reply_text, model_used, used_vision).
    `on_update(partial_text, model)` is called with accumulated text whenever
    there is new content (throttled to at most every ~1.5 s by caller).
    The caller should register channel_id in `active_ops` beforehand so /ftg
    can cancel the stream.
    """
    # Determine prompt text for routing
    prompt_text = next(
        (m.content for m in reversed(messages) if m.role == "user"),
        "",
    )
    has_images = any(m.images for m in messages)

    model_id = force_model or pick_model(prompt_text, has_images)

    max_attempts = 3
    backoff = 1.0

    for attempt in range(1, max_attempts + 1):
        reply = ""
        start_time = time.monotonic()
        last_update_time = time.monotonic()
        used_vision = False

        try:
            async with lms.AsyncClient(api_host=config.lms_host) as client:
                # Build a Chat object for the SDK
                chat = Chat(system_prompt)

                for m in messages:
                    if m.role == "user":
                        if m.images:
                            # Upload each image to LM Studio and get a FileHandle
                            file_handles = []
                            for b64 in m.images:
                                img_bytes = base64.b64decode(b64)
                                file_handle = await client.prepare_image(io.BytesIO(img_bytes))
                                file_handles.append(file_handle)
                            chat.add_user_message(m.content, images=file_handles)
                            used_vision = True
                        else:
                            chat.add_user_message(m.content)
                    elif m.role == "assistant":
                        chat.add_assistant_response(m.content)

                model_handle = await client.llm.model(model_id)

                stream = await model_handle.respond_stream(
                    chat,
                    response_format=response_format,
                    config={"contextLength": config.fast_ctx if model_id == config.fast_model else config.smart_ctx},
                )

                # Register stream for cancellation via /ftg
                if channel_id is not None and channel_id in active_ops:
                    active_ops[channel_id].stream = stream

                async with stream:
                    async for fragment in stream:
                        # Enforce response timeout
                        if time.monotonic() - start_time > config.response_timeout_seconds:
                            minutes_label = (
                                "1 minute"
                                if config.response_timeout_minutes == 1
                                else f"{config.response_timeout_minutes} minutes"
                            )
                            reply += f"\n\n⚠️ *(Response cut short: {minutes_label} limit reached)*"
                            await stream.cancel()
                            break

                        reply += fragment.content

                        # Throttled live updates
                        if on_update and time.monotonic() - last_update_time >= 1.5:
                            last_update_time = time.monotonic()
                            clean = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", reply).strip()
                            if clean:
                                try:
                                    await on_update(clean, model_id)
                                except Exception:
                                    pass

            # Break out of attempt loop if successfully completed
            break

        except asyncio.CancelledError:
            log.info("Generation cancelled by user/system.")
            if channel_id is not None and channel_id in active_ops:
                active_ops[channel_id].stream = None
            raise
        except Exception as exc:
            if attempt == max_attempts:
                log.error(f"Generation failed after {max_attempts} attempts: {exc}")
                if channel_id is not None and channel_id in active_ops:
                    active_ops[channel_id].stream = None
                raise
            log.warning(
                f"Connection error or generation failure (attempt {attempt}/{max_attempts}): {exc}. "
                f"Retrying in {backoff}s..."
            )
            await asyncio.sleep(backoff)
            backoff *= 2.0

    # Strip <think> tags from thinking models
    reply = re.sub(r"<think>[\s\S]*?</think>", "", reply).strip()

    # Final update with complete text
    if on_update:
        clean_final = reply
        if clean_final:
            try:
                await on_update(clean_final, model_id)
            except Exception:
                pass

    # Clear the stream reference
    if channel_id is not None and channel_id in active_ops:
        active_ops[channel_id].stream = None

    tag = "⚡" if model_id == config.fast_model else "🧠"
    log_prompt = prompt_text[:80].replace("\n", " ")
    ellipsis = "..." if len(prompt_text) > 80 else ""
    log.info(f'{tag} [{username}] "{log_prompt}{ellipsis}" → {model_id} ({len(reply)} chars)')

    return reply, model_id, used_vision
