"""
router_state.py — Manages dynamic router/inference engine switching on the fly.

Allows an admin to change the inference engine (9router, openai, lms, unsloth,
anthropic, gemini), host/URL, and API key at runtime without restarting the bot.
State is persisted to `data/config.json` under the "router" key so it survives
process restarts while allowing clean reversion back to `.env`.
"""
from __future__ import annotations

from typing import Any, Optional

from bananabot.config import Endpoint, _split_scheme, config
from bananabot.engines import (
    _ENGINES,
    engine,
    get_engine,
    set_active_engine,
)
from bananabot.log import get_logger
from bananabot.persisted_state import load_dict, save_dict

log = get_logger(__name__)

_KEY = "router"

# Sensible out-of-the-box defaults for each engine family
ENGINE_DEFAULTS: dict[str, tuple[str, str, str]] = {
    "9router": ("localhost:20128", "http", "9router"),
    "ninerouter": ("localhost:20128", "http", "9router"),
    "openai": ("localhost:1234", "http", "lm-studio"),
    "lms": ("localhost:1234", "http", "lm-studio"),
    "unsloth": ("localhost:8000", "http", "unsloth"),
    "anthropic": ("api.anthropic.com", "https", ""),
    "gemini": ("generativelanguage.googleapis.com", "https", ""),
}


def _apply_persisted() -> None:
    """Apply persisted router overrides onto config.chat and the active engine.

    Runs at import time so that BananaBot.setup_hook() builds its initial
    client using the persisted configuration if one exists.
    """
    saved = load_dict(_KEY)
    if not saved or "engine" not in saved or "host" not in saved:
        return

    persisted_engine = str(saved["engine"]).lower()
    if persisted_engine not in _ENGINES:
        log.warning(f"Ignoring unknown persisted router engine: {persisted_engine}")
        return

    host = str(saved["host"])
    scheme = str(saved.get("scheme", "http"))
    api_key = str(saved.get("api_key", ""))

    new_endpoint = Endpoint(
        engine=persisted_engine,
        host=host,
        scheme=scheme,
        api_key=api_key,
    )
    old_chat = config.chat
    config.chat = new_endpoint
    if config.images is old_chat or config.images == old_chat:
        config.images = new_endpoint

    set_active_engine(get_engine(persisted_engine))
    log.info(f"Overlayed persisted router configuration: {config.chat.engine} @ {config.chat.base_url}")


async def switch_router(
    bot: Any,
    *,
    engine_name: Optional[str] = None,
    host: Optional[str] = None,
    api_key: Optional[str] = None,
) -> tuple[bool, str]:
    """Switch the inference router/engine dynamically on the fly.

    Creates the new client, probes reachability, cancels in-flight streams,
    swaps `bot.client`, updates `config.chat`, re-points `engine`, and persists
    the change to `data/config.json`.
    """
    target_engine = (engine_name or config.chat.engine).lower()
    if target_engine not in _ENGINES:
        return False, f"Unknown engine '{target_engine}'. Valid: {', '.join(sorted(_ENGINES))}."

    # Determine host and scheme
    if host is not None and host.strip():
        scheme, host_str = _split_scheme(host.strip(), default_scheme=config.chat.scheme)
    elif engine_name is not None and target_engine in ENGINE_DEFAULTS:
        # Engine changed without explicit host -> use engine default
        default_host, default_scheme, default_key = ENGINE_DEFAULTS[target_engine]
        host_str = default_host
        scheme = default_scheme
        if api_key is None:
            api_key = default_key
    else:
        host_str = config.chat.host
        scheme = config.chat.scheme

    # Determine API key
    if api_key is not None:
        key = api_key.strip()
    elif target_engine != config.chat.engine and target_engine in ENGINE_DEFAULTS:
        key = ENGINE_DEFAULTS[target_engine][2]
    else:
        key = config.chat.api_key

    # Special default for 9router
    if target_engine in ("9router", "ninerouter") and not key:
        key = "9router"

    new_endpoint = Endpoint(
        engine=target_engine,
        host=host_str,
        scheme=scheme,
        api_key=key,
    )

    old_chat = config.chat
    old_engine_desc = engine.describe()

    # Update config.chat so client creation uses new parameters
    config.chat = new_endpoint
    if config.images is old_chat or config.images == old_chat:
        config.images = new_endpoint

    new_engine = get_engine(target_engine)

    try:
        new_client = await new_engine.create_client()
    except Exception as exc:
        # Revert config.chat on failure to create client
        config.chat = old_chat
        log.error(f"Failed to create client for {target_engine}: {exc}")
        return False, f"Could not create client for `{target_engine}`: {exc}"

    # Cancel in-flight operations to avoid stranding stale streams
    try:
        from bananabot.generation import active_ops

        for op in list(active_ops.values()):
            if op.stream:
                try:
                    await op.stream.cancel()
                except Exception:
                    pass
            elif op.task:
                op.task.cancel()
    except Exception as exc:
        log.debug(f"Error cancelling active operations during router switch: {exc}")

    # Close old client if bot is active
    if bot is not None and getattr(bot, "client", None) is not None:
        old_client = bot.client
        try:
            await engine.close_client(old_client)
        except Exception as exc:
            log.warning(f"Error closing old inference client: {exc}")
        bot.client = new_client

    # Switch active engine proxy target
    set_active_engine(new_engine)

    # Persist to data/config.json
    save_dict(_KEY, {
        "engine": new_endpoint.engine,
        "host": new_endpoint.host,
        "scheme": new_endpoint.scheme,
        "api_key": new_endpoint.api_key,
    })

    # Test reachability for user feedback
    reachable = False
    try:
        reachable = await new_engine.is_reachable(new_client)
    except Exception as exc:
        log.debug(f"Reachability check failed for {new_engine.describe()}: {exc}")

    # Spawn background refresh of model capabilities
    if bot is not None and getattr(bot, "loop", None):
        bot.loop.create_task(new_engine.refresh_model_capabilities(new_client))

    log.info(f"🔀 Admin switched router: {old_engine_desc} → {new_engine.describe()} (reachable: {reachable})")

    status_note = "🟢 Connected & verified." if reachable else "⚠️ Switched, but endpoint is unreachable. Ensure the service is running."
    return True, f"Switched router to **{new_engine.describe()}**.\n{status_note}"


async def reset_router(bot: Any) -> tuple[bool, str]:
    """Revert router configuration to values specified in `.env`."""
    from bananabot.config import _endpoint

    env_endpoint = _endpoint("INFERENCE")
    success, _ = await switch_router(
        bot,
        engine_name=env_endpoint.engine,
        host=f"{env_endpoint.scheme}://{env_endpoint.host}",
        api_key=env_endpoint.api_key,
    )

    # Remove the persisted override key from data/config.json
    try:
        data = load_dict(_KEY)
        if data:
            save_dict(_KEY, {})
    except Exception as exc:
        log.warning(f"Error clearing persisted router override: {exc}")

    desc = engine.describe()
    log.info(f"🔄 Reverted router configuration to .env ({desc})")
    return success, f"Reverted router to `.env` default: **{desc}**"


# Automatically overlay persisted overrides at import time
_apply_persisted()
