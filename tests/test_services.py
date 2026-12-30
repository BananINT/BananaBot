"""
Tests for the worker addresses (services.py) and the browser connection.
"""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from bananabot.workers.services import SERVICES, get_service_url, is_default, is_reachable, set_service_url


@pytest.fixture(autouse=True)
def _defaults():
    for key in SERVICES:
        set_service_url(key, "")
    yield
    for key in SERVICES:
        set_service_url(key, "")


def test_defaults_are_the_compose_services():
    assert get_service_url("ocr") == "http://ocr:8000"
    assert get_service_url("browser") == "ws://browser:3000/"
    assert get_service_url("piper") == "http://piper:8000"
    assert all(is_default(key) for key in SERVICES)


def test_url_persists_and_clears_to_default():
    from bananabot.settings.persisted_state import load_dict

    set_service_url("ocr", " http://gpu-box:9000/ ")
    assert get_service_url("ocr") == "http://gpu-box:9000"
    assert not is_default("ocr")
    assert load_dict("service_urls") == {"ocr": "http://gpu-box:9000"}

    set_service_url("ocr", "")
    assert get_service_url("ocr") == "http://ocr:8000"
    assert load_dict("service_urls") == {}


def test_setting_the_default_stores_nothing():
    from bananabot.settings.persisted_state import load_dict

    set_service_url("piper", "http://piper:8000/")
    assert load_dict("service_urls") == {}


def test_browser_keeps_its_websocket_url_as_given():
    set_service_url("browser", "wss://render.example:443/pw/")
    assert get_service_url("browser") == "wss://render.example:443/pw/"


@pytest.mark.parametrize("key, value", [
    ("ocr", "ocr:8000"),
    ("ocr", "ws://ocr:8000"),
    ("browser", "http://browser:3000"),
    ("piper", "http://"),
])
def test_wrong_scheme_or_host_is_rejected(key, value):
    with pytest.raises(ValueError):
        set_service_url(key, value)
    assert is_default(key)


@pytest.mark.asyncio
async def test_is_reachable():
    server = await asyncio.start_server(lambda r, w: w.close(), "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with server:
        set_service_url("ocr", f"http://127.0.0.1:{port}")
        assert await is_reachable("ocr")
    server.close()
    await server.wait_closed()
    assert not await is_reachable("ocr")


@pytest.mark.asyncio
async def test_launch_browser_connects_to_the_worker():
    from bananabot.workers.browser import CHROMIUM_ARGS, launch_browser

    p = MagicMock()
    p.chromium.connect = AsyncMock(return_value="browser")
    assert await launch_browser(p) == "browser"

    assert p.chromium.connect.call_args.args[0] == "ws://browser:3000/"
    options = json.loads(p.chromium.connect.call_args.kwargs["headers"]["x-playwright-launch-options"])
    assert options == {"headless": True, "args": CHROMIUM_ARGS}


@pytest.mark.asyncio
async def test_launch_browser_names_the_worker_when_it_is_down():
    from bananabot.workers.browser import launch_browser

    p = MagicMock()
    p.chromium.connect = AsyncMock(side_effect=Exception("ECONNREFUSED"))
    with pytest.raises(RuntimeError, match="ws://browser:3000/"):
        await launch_browser(p)
