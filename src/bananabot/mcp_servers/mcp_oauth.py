"""Signing in to MCP servers with OAuth: the admin's sign-in, what it leaves in
config.json, and the tokens sent and renewed from there."""
from __future__ import annotations

import asyncio
import hmac
import time
from contextlib import aclosing
from typing import Any, AsyncGenerator, Callable
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx
from mcp import types as mcp_types
from mcp.client.auth import OAuthClientProvider
from mcp.client.auth.oauth2 import OAuthContext
from mcp.shared.auth import (
    OAuthClientInformationFull, OAuthClientMetadata, OAuthMetadata, OAuthToken, ProtectedResourceMetadata,
)
from pydantic import ValidationError

from bananabot.log import get_logger
from bananabot.network.network_safety import UnsafeURL, validate_public_url
from bananabot.settings.persisted_state import load_dict, modify_checked

log = get_logger(__name__)

_KEY = "mcp_sign_ins"

# How long the admin has to come back from the server's sign-in page.
SIGN_IN_SECONDS = 600.0
# How long a page of ours waits for the server to answer a step of it.
STEP_SECONDS = 30.0
# Renewed this long before they end, so that none ends on its way.
EXPIRY_MARGIN_SECONDS = 30


class SignInError(Exception):
    """Why a sign-in failed, for the admin."""


class SignInNeeded(Exception):
    """The server wants a sign-in that only the admin can do."""


# ── What is stored ────────────────────────────────────────────────────────────

def _stored(name: str, url: str) -> dict[str, Any]:
    """A server's sign-in, only for the address it was made for: its token must
    not follow the name to another server."""
    record = load_dict(_KEY).get(name)
    return record if isinstance(record, dict) and record.get("url") == url else {}


def _save(name: str, record: dict[str, Any]) -> None:
    modify_checked(_KEY, lambda stored: {**(stored if isinstance(stored, dict) else {}), name: record})


def is_signed_in(name: str, url: str) -> bool:
    return bool(_stored(name, url).get("tokens"))


def own_client_id(name: str, url: str) -> str:
    """The client ID the admin entered for this server, if any."""
    return _stored(name, url).get("own_client", {}).get("client_id", "")


def forget(name: str) -> None:
    """Drop a server's sign-in, finished or under way."""
    _cancel(name)
    if name in load_dict(_KEY):
        modify_checked(_KEY, lambda stored: {k: v for k, v in (stored or {}).items() if k != name})


# ── Addresses a server points to ──────────────────────────────────────────────

def _origin(url: str) -> tuple[str, str, int | None]:
    parts = urlsplit(url)
    return parts.scheme, parts.hostname or "", parts.port or {"http": 80, "https": 443}.get(parts.scheme)


async def _check_address(server_url: str, url: str) -> None:
    """A server names the addresses its sign-in uses. One on the internet must
    not point the bot at a service only the bot can reach, nor have secrets
    sent in the clear; one on the admin's own network may use that network."""
    if _origin(url) == _origin(server_url):
        return
    try:
        await validate_public_url(url)
        if urlsplit(url).scheme == "https":
            return
        reason = "it is not https"
    except UnsafeURL as exc:
        reason = str(exc)
    try:
        await validate_public_url(server_url)
    except UnsafeURL:
        return
    raise SignInError(f"its sign-in uses an address that is refused ({urlsplit(url).hostname}): {reason}")


# ── Using a sign-in ───────────────────────────────────────────────────────────

class StoredSignIn(httpx.Auth):
    """Sends the stored token with every request and renews it when it ends.

    Never starts a sign-in: when one is needed it calls `on_needed` with the
    reason and fails the request. A server that asks for none works as without it."""

    def __init__(self, name: str, url: str, on_needed: Callable[[str], None]) -> None:
        self._name, self._url, self._on_needed = name, url, on_needed
        self._record = _stored(name, url)
        try:
            self._context = self._restored()
        except (ValidationError, KeyError):  # not logged as is: its text quotes the tokens
            log.error(f"MCP server {name}: its saved sign-in cannot be read; it has to be made again")
            self._context = self._empty()

    def _empty(self) -> OAuthContext:
        return OAuthContext(self._url, OAuthClientMetadata.model_construct(), None, None, None)

    def _restored(self) -> OAuthContext:
        record, context = self._record, self._empty()
        if record.get("tokens"):
            context.current_tokens = OAuthToken.model_validate(record["tokens"])
            context.client_info = OAuthClientInformationFull.model_validate(record["client"])
            context.token_expiry_time = record.get("expires_at")
            if record.get("server"):
                context.oauth_metadata = OAuthMetadata.model_validate(record["server"])
            if record.get("resource"):
                context.protected_resource_metadata = ProtectedResourceMetadata.model_validate(record["resource"])
        return context

    async def async_auth_flow(self, request: httpx.Request) -> AsyncGenerator[httpx.Request, httpx.Response]:
        context = self._context
        refused = ""  # the token the server just turned down
        while True:
            # Held for the renewal only: a renewal token often works once, so two
            # requests must not both use it, but calls don't wait on one another.
            async with context.lock:
                token = context.current_tokens.access_token if context.current_tokens else ""
                if context.can_refresh_token() and (token == refused or not context.is_token_valid()):
                    renewal = await self._renewal()
                    answer = yield renewal
                    await self._renewed(answer)
                    token = context.current_tokens.access_token
            if token:
                request.headers["Authorization"] = f"Bearer {token}"
            response = yield request
            if response.status_code != 401:
                return
            if refused or not context.can_refresh_token():
                raise self._needed("its sign-in no longer works" if token else "it asks for a sign-in")
            refused = token

    def _needed(self, reason: str) -> SignInNeeded:
        message = f"{reason}; the admin can sign in to it on the Tools page"
        self._on_needed(message)
        return SignInNeeded(message)

    async def _renewal(self) -> httpx.Request:
        context = self._context
        if context.oauth_metadata:
            url = str(context.oauth_metadata.token_endpoint)
        else:
            url = urljoin(context.get_authorization_base_url(self._url), "/token")
        await _check_address(self._url, url)
        data = {
            "grant_type": "refresh_token",
            "refresh_token": context.current_tokens.refresh_token,
            "client_id": context.client_info.client_id,
        }
        if context.should_include_resource_param():
            data["resource"] = context.get_resource_url()
        data, headers = context.prepare_token_auth(data, {"Accept": "application/json"})
        return httpx.Request("POST", url, data=data, headers=headers)

    async def _renewed(self, response: httpx.Response) -> None:
        if response.status_code in (400, 401, 403):
            raise self._needed("its sign-in has ended")
        if response.status_code != 200:
            raise ConnectionError(f"the sign-in could not be renewed: its server answered {response.status_code}")
        try:
            tokens = OAuthToken.model_validate_json(await response.aread())
        except ValidationError:  # some servers report a refusal with a 200; its text may hold secrets
            raise self._needed("its sign-in has ended") from None
        # Left out when the one just used stays valid.
        tokens.refresh_token = tokens.refresh_token or self._context.current_tokens.refresh_token
        self._context.current_tokens = tokens
        self._context.token_expiry_time = _expiry(tokens)
        if not _stored(self._name, self._url):
            return  # forgotten meanwhile: don't bring it back
        self._record = {
            **self._record, "tokens": tokens.model_dump(mode="json", exclude_none=True),
            "expires_at": self._context.token_expiry_time,
        }
        try:
            _save(self._name, self._record)
        except Exception as exc:
            log.error(f"MCP server {self._name}: its renewed sign-in could not be saved, and may be lost on restart: {exc}")


def _expiry(tokens: OAuthToken) -> float | None:
    return None if tokens.expires_in is None else time.time() + max(0, tokens.expires_in - EXPIRY_MARGIN_SECONDS)


# ── Signing in ────────────────────────────────────────────────────────────────

class _Memory:
    """The SDK's token storage, kept in memory until the sign-in is complete."""

    def __init__(self, client: OAuthClientInformationFull | None) -> None:
        self.client = client
        self.tokens: OAuthToken | None = None

    async def get_tokens(self) -> OAuthToken | None:
        return self.tokens

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self.tokens = tokens

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        return self.client

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self.client = client_info


class _CheckedProvider(OAuthClientProvider):
    """The SDK's sign-in, with every address the server names checked first."""

    async def async_auth_flow(self, request: httpx.Request) -> AsyncGenerator[httpx.Request, httpx.Response]:
        async with aclosing(super().async_auth_flow(request)) as steps:
            step = await anext(steps)
            while True:
                if step is not request:
                    await _check_address(self.context.server_url, str(step.url))
                response = yield step
                try:
                    step = await steps.asend(response)
                except StopAsyncIteration:
                    return


class _SignIn:
    """One sign-in under way: a task that runs the SDK's flow and waits, in the
    middle of it, for what the admin brings back from the server's page."""

    def __init__(
        self, name: str, url: str, headers: dict[str, str], redirect_uri: str, own_client: dict[str, str],
    ) -> None:
        self.name, self._url, self._headers, self._own_client = name, url, headers, own_client
        loop = asyncio.get_running_loop()
        self.address: asyncio.Future[str] = loop.create_future()
        self._answer: asyncio.Future[tuple[str, str]] = loop.create_future()
        self.state = ""
        client = None
        if own_client:
            client = OAuthClientInformationFull(
                redirect_uris=[redirect_uri], client_id=own_client["client_id"],
                client_secret=own_client.get("client_secret") or None,
                token_endpoint_auth_method="client_secret_post" if own_client.get("client_secret") else "none",
            )
        self._memory = _Memory(client)
        self._provider = _CheckedProvider(
            url, OAuthClientMetadata(client_name="BananaBot", redirect_uris=[redirect_uri]), self._memory,
            self._show_address, self._wait_for_answer,
        )
        self.task = asyncio.create_task(self._run(), name=f"mcp-sign-in-{name}")
        self.task.add_done_callback(lambda t: t.cancelled() or t.exception())  # read even if nobody waits

    async def _show_address(self, address: str) -> None:
        # Opened in the admin's browser, so it must be a web address.
        if urlsplit(address).scheme not in ("http", "https"):
            raise SignInError("its sign-in page is not a web address")
        await _check_address(self._url, address)
        context = self._provider.context
        methods = context.oauth_metadata and context.oauth_metadata.token_endpoint_auth_methods_supported
        if self._own_client.get("client_secret") and methods and "client_secret_post" not in methods:
            context.client_info.token_endpoint_auth_method = "client_secret_basic"
        self.state = parse_qs(urlsplit(address).query)["state"][0]
        self.address.set_result(address)

    async def _wait_for_answer(self) -> tuple[str, str]:
        return await self._answer

    def answer(self, code: str) -> None:
        if not self._answer.done():
            self._answer.set_result((code, self.state))

    async def _run(self) -> None:
        from bananabot.mcp_servers.mcp_client import _http_client

        # What a connection would send first; the server's refusal starts the flow.
        if self._url.rstrip("/").endswith("/sse"):
            method, body, accept = "GET", None, "text/event-stream"
        else:
            method, accept = "POST", "application/json, text/event-stream"
            body = {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
                "protocolVersion": mcp_types.LATEST_PROTOCOL_VERSION, "capabilities": {},
                "clientInfo": {"name": "BananaBot", "version": "1"},
            }}
        async with asyncio.timeout(SIGN_IN_SECONDS):
            async with (
                _http_client(headers=self._headers, auth=self._provider) as http,
                http.stream(method, self._url, json=body, headers={"Accept": accept}) as response,
            ):
                status = response.status_code
        tokens = self._memory.tokens
        if tokens is None:
            raise SignInError(f"it did not ask for a sign-in (it answered {status})")
        context = self._provider.context

        def dump(model: Any) -> dict[str, Any] | None:
            return model.model_dump(mode="json", exclude_none=True) if model else None

        _save(self.name, {
            "url": self._url, "tokens": dump(tokens), "expires_at": _expiry(tokens),
            "client": dump(context.client_info), "own_client": self._own_client,
            "server": dump(context.oauth_metadata), "resource": dump(context.protected_resource_metadata),
        })
        log.info(f"Signed in to MCP server {self.name}.")


_under_way: dict[str, _SignIn] = {}


def _cancel(name: str) -> None:
    if (sign_in := _under_way.pop(name, None)) is not None:
        sign_in.task.cancel()


def page_address(name: str) -> str:
    """The server's sign-in page while it waits for the admin, else ""."""
    sign_in = _under_way.get(name)
    return sign_in.address.result() if sign_in and not sign_in.task.done() and sign_in.address.done() else ""


async def start(
    name: str, url: str, headers: dict[str, str], redirect_uri: str, client_id: str = "", client_secret: str = "",
) -> None:
    """Begin a sign-in, replacing one under way; `page_address` then has where
    the admin continues. Without a client ID the bot registers itself. Raises SignInError."""
    _cancel(name)
    own = _stored(name, url).get("own_client", {})
    if client_id:
        kept = own.get("client_secret", "") if own.get("client_id") == client_id else ""
        own = {"client_id": client_id, "client_secret": client_secret or kept}
    else:
        own = {}
    sign_in = _under_way[name] = _SignIn(name, url, headers, redirect_uri, own)
    await asyncio.wait({sign_in.task, sign_in.address}, timeout=STEP_SECONDS, return_when=asyncio.FIRST_COMPLETED)
    if sign_in.address.done():
        return
    try:
        if not sign_in.task.done():
            raise SignInError(f"it did not answer within {STEP_SECONDS:.0f} seconds")
        _raise_failure(sign_in.task)
    finally:
        if _under_way.get(name) is sign_in:
            _cancel(name)


async def finish(answer: str) -> str:
    """Complete the sign-in that `answer` belongs to: the address (or its query)
    that the server sent the admin back to. Returns the MCP server's name.
    Raises SignInError."""
    query = parse_qs(urlsplit(answer).query or answer)
    state, code = query.get("state", [""])[0], query.get("code", [""])[0]
    sign_in = next(
        (s for s in _under_way.values()
         if s.state and not s.task.done() and hmac.compare_digest(s.state.encode(), state.encode())), None,
    )
    if sign_in is None:
        raise SignInError("this address belongs to no sign-in under way; start again")
    try:
        if not code:
            reason = query.get("error_description", query.get("error", ["it gave no code"]))[0]
            raise SignInError(f"{sign_in.name} refused the sign-in: {reason[:300]}")
        sign_in.answer(code)
        await asyncio.wait({sign_in.task}, timeout=STEP_SECONDS)
        if not sign_in.task.done():
            raise SignInError(f"{sign_in.name} did not answer within {STEP_SECONDS:.0f} seconds")
        _raise_failure(sign_in.task)
    finally:
        if _under_way.get(sign_in.name) is sign_in:
            _cancel(sign_in.name)
    return sign_in.name


def _raise_failure(task: asyncio.Task) -> None:
    if task.cancelled():
        raise SignInError("it was started again or cancelled")
    exc = task.exception()
    if isinstance(exc, ValidationError):  # its text quotes the answer, tokens included
        raise SignInError("its sign-in server gave an answer that could not be read")
    if exc is not None:
        raise SignInError(str(exc) or type(exc).__name__) from exc
