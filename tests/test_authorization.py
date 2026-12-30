"""
tests/test_authorization.py — Tests for the expandable real-time authorization system,
network security policies, reaction permissions, and sandbox in-flight interception.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
import pytest


from bananabot.platform.discord.adapter import discord_adapter_for
from bananabot.interfaces.authorization import AuthorizableAction, AuthorizationPolicy
from bananabot.access.authorization import AuthorizationManager, SandboxNetworkPolicy


def test_sandbox_network_policy_common_vs_uncommon() -> None:
    policy = SandboxNetworkPolicy()

    # Common hosts allowed automatically
    assert policy.is_automatically_allowed("github.com", {}) is True
    assert policy.is_automatically_allowed("api.github.com", {}) is True
    assert policy.is_automatically_allowed("raw.githubusercontent.com", {}) is True
    assert policy.is_automatically_allowed("https://pypi.org/simple", {}) is True
    assert policy.is_automatically_allowed("files.pythonhosted.org", {}) is True
    assert policy.is_automatically_allowed("registry.npmjs.org", {}) is True
    assert policy.is_automatically_allowed("deb.debian.org", {}) is True
    assert policy.is_automatically_allowed("127.0.0.1", {}) is True
    assert policy.is_automatically_allowed("1.1.1.1", {}) is True

    # Uncommon hosts require authorization
    assert policy.is_automatically_allowed("example.com", {}) is False
    assert policy.is_automatically_allowed("https://api.weatherapi.com/v1", {}) is False
    assert policy.is_automatically_allowed("httpbin.org", {}) is False
    assert policy.is_automatically_allowed("185.199.110.153", {}) is False


def test_sandbox_network_policy_request_scoped_expiration() -> None:
    policy = SandboxNetworkPolicy()
    uncommon = "api.custom-service.org"

    # Initially unauthorized
    assert policy.is_automatically_allowed(uncommon, {}) is False

    # Authorized during request
    policy.on_authorized(uncommon, {})
    assert policy.is_automatically_allowed(uncommon, {}) is True

    # When request completes, authorizations expire
    policy.clear_request_authorizations()
    assert policy.is_automatically_allowed(uncommon, {}) is False


@pytest.mark.asyncio
async def test_only_the_admin_approves_not_the_person_asking(link_admin) -> None:
    link_admin("discord:99999")
    manager = AuthorizationManager()

    mock_bot = MagicMock()
    mock_channel = AsyncMock()
    mock_message = AsyncMock()
    mock_message.id = 10101
    mock_channel.send.return_value = mock_message
    mock_bot.get_channel.return_value = mock_channel

    action = AuthorizableAction(
        category="sandbox_network",
        target="example.com",
        description="Outbound connection to example.com",
        requester_id=12345,
        requester_name="Alice",
        channel_id=777,
    )

    async def _react_soon() -> None:
        await asyncio.sleep(0.01)
        # Whoever asked cannot approve their own request.
        assert not await manager.handle_reaction(mock_bot, 10101, 12345, "✅")
        handled = await manager.handle_reaction(
            bot=mock_bot,
            message_id=10101,
            user_id=99999,
            emoji="✅",
        )
        assert handled is True

    react_task = asyncio.create_task(_react_soon())
    approved = await manager.authorize_action(adapter=discord_adapter_for(mock_bot), action=action, timeout=5.0)
    await react_task

    assert approved is True
    here, elsewhere = {"conversation": "discord:777"}, {"conversation": "discord:778"}
    assert manager.is_allowed("sandbox_network", "example.com", here) is True
    # Approved for the chat that asked, and nobody else's.
    assert manager.is_allowed("sandbox_network", "example.com", elsewhere) is False
    assert manager.get_authorized_hosts("discord:777") == ["example.com"]
    assert manager.get_authorized_hosts("discord:778") == []
    manager.clear_request_authorizations("discord:778")
    assert manager.get_authorized_hosts("discord:777") == ["example.com"]
    manager.clear_request_authorizations("discord:777")
    assert manager.get_authorized_hosts("discord:777") == []
    mock_message.add_reaction.assert_any_await("✅")
    mock_message.add_reaction.assert_any_await("❌")
    mock_message.edit.assert_awaited()
    mock_message.delete.assert_awaited_with(delay=3.0)


@pytest.mark.asyncio
async def test_authorization_manager_bystander_rejected(link_admin) -> None:
    link_admin("discord:99999")
    manager = AuthorizationManager()

    mock_bot = MagicMock()
    mock_channel = AsyncMock()
    mock_message = AsyncMock()
    mock_message.id = 30303
    mock_channel.send.return_value = mock_message
    mock_bot.get_channel.return_value = mock_channel

    action = AuthorizableAction(
        category="sandbox_network",
        target="untrusted-domain.com",
        description="Outbound connection",
        requester_id=12345,
        requester_name="Alice",
        channel_id=777,
    )

    async def _react_sequence() -> None:
        await asyncio.sleep(0.01)
        # Bystander (user 44444, not the admin) tries to approve
        bystander_handled = await manager.handle_reaction(
            bot=mock_bot,
            message_id=30303,
            user_id=44444,
            emoji="✅",
        )
        assert bystander_handled is False  # Rejected/ignored!

        # Then the admin reacts ❌ to deny
        deny_handled = await manager.handle_reaction(
            bot=mock_bot,
            message_id=30303,
            user_id=99999,
            emoji="❌",
        )
        assert deny_handled is True

    react_task = asyncio.create_task(_react_sequence())
    approved = await manager.authorize_action(adapter=discord_adapter_for(mock_bot), action=action, timeout=5.0)
    await react_task

    assert approved is False
    assert manager.is_allowed("sandbox_network", "untrusted-domain.com") is False
    mock_message.delete.assert_awaited_with(delay=3.0)


@pytest.mark.asyncio
async def test_authorization_manager_timeout() -> None:
    manager = AuthorizationManager()

    mock_bot = MagicMock()
    mock_channel = AsyncMock()
    mock_message = AsyncMock()
    mock_message.id = 40404
    mock_channel.send.return_value = mock_message
    mock_bot.get_channel.return_value = mock_channel

    action = AuthorizableAction(
        category="sandbox_network",
        target="slow-approval.com",
        description="Outbound connection",
        requester_id=12345,
        requester_name="Alice",
        channel_id=777,
    )

    approved = await manager.authorize_action(adapter=discord_adapter_for(mock_bot), action=action, timeout=0.05)
    assert approved is False
    assert manager.is_allowed("sandbox_network", "slow-approval.com") is False
    mock_message.edit.assert_awaited()
    mock_message.delete.assert_awaited_with(delay=3.0)


@pytest.mark.asyncio
async def test_authorization_manager_cancellation_and_pending_ids() -> None:
    manager = AuthorizationManager()

    mock_bot = MagicMock()
    mock_channel = AsyncMock()
    mock_message = AsyncMock()
    mock_message.id = 50505
    mock_channel.send.return_value = mock_message
    mock_bot.get_channel.return_value = mock_channel

    action = AuthorizableAction(
        category="sandbox_network",
        target="cancelled.com",
        description="Outbound connection to cancelled.com",
        requester_id=12345,
        requester_name="Alice",
        channel_id=888,
    )

    async def _cancel_soon() -> None:
        await asyncio.sleep(0.01)
        assert 50505 in manager.get_pending_message_ids()
        await manager.cancel_pending_authorizations(channel_id=888)
        assert 50505 not in manager.get_pending_message_ids()

    cancel_task = asyncio.create_task(_cancel_soon())
    approved = await manager.authorize_action(adapter=discord_adapter_for(mock_bot), action=action, timeout=5.0)
    await cancel_task

    assert approved is False
    mock_message.delete.assert_awaited()


@pytest.mark.asyncio
async def test_authorization_manager_timeout_deletes_even_when_clear_reactions_forbidden() -> None:
    """Verify that when clear_reactions fails (e.g. Missing MANAGE_MESSAGES permission),
    the message is still edited and delete(delay=3.0) is still called."""
    manager = AuthorizationManager()

    mock_bot = MagicMock()
    mock_channel = AsyncMock()
    mock_message = AsyncMock()
    mock_message.id = 60606
    # clear_reactions raises 403 Forbidden
    mock_message.clear_reactions.side_effect = Exception("403 Forbidden (error code: 50013): Missing Permissions")
    mock_channel.send.return_value = mock_message
    mock_bot.get_channel.return_value = mock_channel

    action = AuthorizableAction(
        category="sandbox_network",
        target="timeout-forbidden.com",
        description="Outbound connection",
        requester_id=12345,
        requester_name="Alice",
        channel_id=777,
    )

    approved = await manager.authorize_action(adapter=discord_adapter_for(mock_bot), action=action, timeout=0.05)
    assert approved is False
    mock_message.edit.assert_awaited()
    # delete must have been called despite clear_reactions throwing
    mock_message.delete.assert_awaited_with(delay=3.0)


@pytest.mark.asyncio
async def test_authorization_manager_approval_deletes_even_when_clear_reactions_forbidden(link_admin) -> None:
    """Verify that on approval, delete(delay=3.0) runs even if clear_reactions raises."""
    link_admin("discord:99999")
    manager = AuthorizationManager()

    mock_bot = MagicMock()
    mock_channel = AsyncMock()
    mock_message = AsyncMock()
    mock_message.id = 70707
    mock_message.clear_reactions.side_effect = Exception("403 Forbidden: Missing Permissions")
    mock_channel.send.return_value = mock_message
    mock_bot.get_channel.return_value = mock_channel

    action = AuthorizableAction(
        category="sandbox_network",
        target="approved-forbidden.com",
        description="Outbound connection",
        requester_id=12345,
        requester_name="Alice",
        channel_id=777,
    )

    async def _react_soon() -> None:
        await asyncio.sleep(0.01)
        handled = await manager.handle_reaction(
            bot=mock_bot,
            message_id=70707,
            user_id=99999,
            emoji="✅",
        )
        assert handled is True

    react_task = asyncio.create_task(_react_soon())
    approved = await manager.authorize_action(adapter=discord_adapter_for(mock_bot), action=action, timeout=5.0)
    await react_task

    assert approved is True
    mock_message.edit.assert_awaited()
    mock_message.delete.assert_awaited_with(delay=3.0)




def test_expandability_custom_policy() -> None:
    manager = AuthorizationManager()

    class CustomFilePolicy(AuthorizationPolicy):
        @property
        def category(self) -> str:
            return "file_mutation"

        def is_automatically_allowed(self, target: str, details: dict) -> bool:
            return not target.startswith("/etc/")

        def on_authorized(self, target: str, details: dict) -> None:
            pass

        def clear_request_authorizations(self) -> None:
            pass

    manager.register_policy(CustomFilePolicy())

    # Safe target allowed without prompt
    assert manager.is_allowed("file_mutation", "data/test.txt") is True

    # Sensitive target requires authorization
    assert manager.is_allowed("file_mutation", "/etc/passwd") is False


def test_security_proxy_logic_unit() -> None:
    from pathlib import Path
    import importlib.util

    _server_path = Path(__file__).parent.parent / "docker" / "sandbox" / "server.py"
    _spec = importlib.util.spec_from_file_location("sandbox_server", _server_path)
    server_module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(server_module)

    proxy = server_module.NetworkSecurityProxy(port=9999)

    # Common hosts allowed
    assert proxy.is_host_allowed("github.com") is True
    assert proxy.is_host_allowed("pypi.org") is True

    # Uncommon host blocked by default
    assert proxy.is_host_allowed("example.com") is False

    # Authorizing host
    proxy.authorize_host("example.com")
    assert proxy.is_host_allowed("example.com") is True

    # Reset clears authorization
    proxy.reset_session()
    assert proxy.is_host_allowed("example.com") is False


@pytest.mark.asyncio
@pytest.mark.parametrize("answers, expected", [
    (["93.184.216.34"], ["93.184.216.34"]),
    (["127.0.0.1"], []),  # the sandbox's own control API
    (["172.18.0.5"], []),
    (["169.254.169.254"], []),
    (["::1", "fd00::1", "::ffff:127.0.0.1", "0.0.0.0", "224.0.0.1"], []),
    (["10.0.0.1", "93.184.216.34"], ["93.184.216.34"]),
])
async def test_sandbox_proxy_only_reaches_public_addresses(answers, expected, monkeypatch) -> None:
    """Whatever the name was: any domain can point at a private address."""
    from pathlib import Path
    import importlib.util
    import sys

    monkeypatch.setitem(sys.modules, "pwd", MagicMock())  # Unix only, and not used here
    path = Path(__file__).parent.parent / "docker" / "sandbox" / "server.py"
    spec = importlib.util.spec_from_file_location("sandbox_server", path)
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)

    found = [(0, 0, 0, "", (address, 443)) for address in answers]
    with patch.object(asyncio.get_running_loop(), "getaddrinfo", AsyncMock(return_value=found)):
        assert await server.public_addresses("example.com", 443) == expected


@pytest.mark.asyncio
async def test_sandbox_client_streaming_execute_with_auth_request() -> None:
    from bananabot.workers.sandbox_client import SandboxClient

    client = SandboxClient(base_url="http://mock:8000")

    # Simulate ndjson response with auth_request followed by result
    def mock_post(url, json=None, headers=None):
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.headers = {"Content-Type": "application/x-ndjson"}

        lines = [
            b'{"type": "auth_request", "auth_id": "auth123", "host": "example.com"}\n',
            b'{"type": "result", "exit_code": 0, "stdout": "Success with example.com", "stderr": ""}\n',
        ]
        line_iter = iter(lines)

        async def readline():
            try:
                return next(line_iter)
            except StopIteration:
                return b""

        mock_resp.content.readline = AsyncMock(side_effect=readline)

        ctx_manager = AsyncMock()
        ctx_manager.__aenter__.return_value = mock_resp
        return ctx_manager

    auth_called = []

    async def mock_on_auth(auth_id: str, host: str) -> bool:
        auth_called.append((auth_id, host))
        return True

    with patch("aiohttp.ClientSession.post", side_effect=mock_post):
        with patch.object(client, "resolve_auth", new_callable=AsyncMock) as mock_resolve:
            mock_resolve.return_value = {"status": "ok"}
            result = await client.execute(
                command="python3 fetch.py",
                workspace="default",
                on_auth_request=mock_on_auth,
            )

            assert auth_called == [("auth123", "example.com")]
            mock_resolve.assert_awaited_once_with("auth123", True)
            assert result.get("exit_code") == 0
            assert result.get("stdout") == "Success with example.com"
