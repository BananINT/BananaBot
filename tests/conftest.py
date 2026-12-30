"""
Pytest global fixtures and environment setup for BananaBot tests.
"""
import os


# Every test writes settings through persisted_state; keep them out of the
# developer's real data/config.json.
import tempfile

os.environ.setdefault(
    "CONFIG_PATH", os.path.join(tempfile.mkdtemp(prefix="bananabot-tests-"), "config.json")
)

import pytest


@pytest.fixture
def link_admin(tmp_path, monkeypatch):
    """`link_admin("discord:1", ...)`: these chats are the admin's, in a config
    file of the test's own."""
    from bananabot.settings import persisted_state

    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "admin-config.json"))
    return lambda *ids: persisted_state.save_dict("admin_chats", dict.fromkeys(ids, "Boss"))


@pytest.fixture(autouse=True)
def _isolated_platform_registry():
    """Every test starts with no platform registered and leaves the registry as
    it found it, so one test's fake adapter never answers another's lookup."""
    from bananabot.platform import registry

    saved = dict(registry._ADAPTERS)
    saved_commands = dict(registry._NATIVE_COMMANDS)
    registry._STATES.clear()
    registry._ADAPTERS.clear()
    registry._NATIVE_COMMANDS.clear()
    yield
    registry._STATES.clear()
    registry._ADAPTERS.clear()
    registry._ADAPTERS.update(saved)
    registry._NATIVE_COMMANDS.clear()
    registry._NATIVE_COMMANDS.update(saved_commands)


@pytest.fixture(autouse=True)
def _mcp_commands_run_here(request, monkeypatch):
    """The tests' own MCP servers are started directly: there is no worker."""
    if request.module.__name__.endswith("test_mcp_worker"):
        return
    from bananabot.mcp_servers import mcp_client, mcp_config

    def start(name, config, stopped):
        from mcp.client import stdio

        return stdio.stdio_client(stdio.StdioServerParameters(command=config.command, args=config.args, env=config.env))

    async def forget(name):
        pass

    monkeypatch.setattr(mcp_client, "run_in_worker", start)
    monkeypatch.setattr(mcp_config, "forget_server", forget)


@pytest.fixture(autouse=True)
def _isolated_message_record(tmp_path, monkeypatch):
    """The message record lives beside the config; give every test its own, so
    anything the core records for a platform without history stays in the test."""
    from bananabot.platform import record

    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    record.reopen()
    record.close()
    yield
    record.reopen()
    record.close()


@pytest.fixture
def fresh_targets(monkeypatch):
    """model_targets with every binding at its default, and no network:
    catalog refreshes and reachability checks are stubbed out."""
    from bananabot.models import model_targets
    from bananabot.settings.config import config
    from bananabot.engines import get_engine, set_active_engine
    from bananabot.engines.llm_client import llm_client, set_llm_client

    saved_client = llm_client()
    targets = model_targets.targets
    saved = dict(targets._bindings)
    targets._bindings = {}
    targets._found.clear()
    targets._apply(reset_clients=False)
    set_active_engine(get_engine(config.chat.engine))
    monkeypatch.setattr(targets, "_refresh_catalogs", _no_refresh)
    monkeypatch.setattr(model_targets, "_reachability_note", _no_note)
    yield targets
    set_llm_client(saved_client)
    targets._bindings = saved
    targets._apply(reset_clients=False)
    set_active_engine(get_engine(config.chat.engine))


async def _no_refresh(kinds):
    return None


async def _no_note(kind):
    return ""


# ── Browser worker ────────────────────────────────────────────────────────────
# Tests that really render (charts, memes) need a Chromium, which lives in the
# browser worker. They skip unless one answers; to run them, start the worker
# with a port of its own and point the tests at it:
#   docker run --rm -p 127.0.0.1:3000:3000 bananabot-browser
#   uv run pytest --browser-worker ws://127.0.0.1:3000/

def pytest_addoption(parser):
    parser.addoption(
        "--browser-worker",
        default="",
        help="Playwright server URL for tests that render in a real browser.",
    )


@pytest.fixture
async def browser_worker(request):
    from bananabot.workers.services import is_reachable, set_service_url

    set_service_url("browser", request.config.getoption("--browser-worker"))
    if not await is_reachable("browser"):
        pytest.skip("no browser worker (see --browser-worker in conftest.py)")
    yield
    set_service_url("browser", "")
