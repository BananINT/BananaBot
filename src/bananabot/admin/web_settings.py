"""
web_settings.py — whether the web admin page is served, and where.

The port is a runtime setting (`web_admin_port`). Who may sign in is
bananabot/access/account.py. The `python -m bananabot.admin` command runs in another
process than the bot, so the enabled flag is cached keyed on config.json's
modification time; the web service polls `config_signature()` and starts or
stops the server to match.
"""
from __future__ import annotations

from bananabot.settings.config import _is_container, config
from bananabot.settings.persisted_state import config_signature, load_flag, save_checked

_ENABLED_KEY = "web_admin_enabled"

# (signature, enabled): one snapshot of config.json.
_cache: tuple[tuple, bool] | None = None


def is_enabled() -> bool:
    global _cache
    signature = config_signature()
    if _cache is None or _cache[0] != signature:
        _cache = (signature, load_flag(_ENABLED_KEY))
    return _cache[1]


def set_enabled(enabled: bool) -> None:
    """Raises SaveFailed when config.json cannot be written."""
    save_checked(_ENABLED_KEY, enabled)


def port() -> int:
    return int(config.web_admin_port)


# The port compose.yaml publishes ("8090:8090"). Only a container listening on
# this port is reachable without editing compose.yaml too.
COMPOSE_PORT = 8090


def port_warning() -> str:
    """A warning when, in a container, the page listens on a port compose.yaml
    does not publish: the page would be unreachable until both match."""
    if _is_container() and port() != COMPOSE_PORT:
        return (
            f"The web admin listens on port {port()}, but compose.yaml publishes {COMPOSE_PORT}: "
            f"the page is unreachable until you change the ports mapping in compose.yaml to "
            f'"{port()}:{port()}" (and recreate the container), or set the port back to {COMPOSE_PORT}.'
        )
    return ""


def bind_host() -> str:
    """Where to listen: every interface inside the container (Docker's port
    mapping is what decides who can reach it), loopback only when running
    straight on a developer's machine."""
    return "0.0.0.0" if _is_container() else "127.0.0.1"


def reset_cache() -> None:
    """Forget the cached snapshot (tests point config at a fresh file)."""
    global _cache
    _cache = None
