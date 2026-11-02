"""
Pytest global fixtures and environment setup for BananaBot tests.
"""
import os

os.environ.setdefault("DISCORD_TOKEN", "mock_token")
os.environ.setdefault("ADMIN_USER_ID", "1")
os.environ.setdefault("LOG_LEVEL", "INFO")

# Every test writes settings through persisted_state; keep them out of the
# developer's real data/config.json.
import tempfile

os.environ.setdefault(
    "CONFIG_PATH", os.path.join(tempfile.mkdtemp(prefix="bananabot-tests-"), "config.json")
)

import pytest


@pytest.fixture
def fresh_targets(monkeypatch):
    """model_targets with every binding at its default, and no network:
    catalog refreshes and reachability checks are stubbed out."""
    from bananabot import model_targets
    from bananabot.config import config
    from bananabot.engines import get_engine, set_active_engine

    targets = model_targets.targets
    saved = dict(targets._bindings)
    targets._bindings = {}
    targets._apply(reset_clients=False)
    set_active_engine(get_engine(config.chat.engine))
    monkeypatch.setattr(targets, "_refresh_catalogs", _no_refresh)
    monkeypatch.setattr(model_targets, "_reachability_note", _no_note)
    yield targets
    targets._bindings = saved
    targets._apply(reset_clients=False)
    set_active_engine(get_engine(config.chat.engine))


async def _no_refresh(kinds, bot):
    return None


async def _no_note(kind, bot):
    return ""
