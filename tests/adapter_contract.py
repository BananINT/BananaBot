"""
Checks every PlatformAdapter must pass. Not a test module itself: a platform's
test builds a `ContractEnv` for its adapter and `test_adapter_contract.py`
runs every check in `CHECKS` against it. A check the platform's test double
cannot support is listed in `ContractEnv.unsupported` with the reason, so the
gap is reported as a skip, never silently passed.
"""
from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from bananabot.interfaces.adapter import Content, PlatformAdapter
from bananabot.platform.capabilities import CAPABILITIES, capabilities_of
from bananabot.interfaces.capabilities import History
from bananabot.interfaces.messages import Conversation, Message, MessageRef, User, split_id
from bananabot.interfaces.reply import ReplySink


@dataclass
class ContractEnv:
    adapter: PlatformAdapter
    group: Conversation
    dm: Conversation
    # (conversation, text, mentioned user or None) -> an incoming Message, built
    # the way the platform builds them.
    make_message: Callable[[Conversation, str, User | None], Message]
    unsupported: dict[str, str] = field(default_factory=dict)
    # Only for a platform that truly cannot read one message back by reference.
    fetch_message_may_be_none: bool = False


def _namespaced(value: str, name: str) -> bool:
    try:
        return split_id(value)[0] == name
    except ValueError:
        return False


async def check_name_and_identity(env: ContractEnv) -> None:
    a = env.adapter
    assert a.name == a.name.lower() and a.name.isidentifier(), a.name
    assert _namespaced(a.self_user.id, a.name), a.self_user
    assert _namespaced(env.group.id, a.name) and _namespaced(env.dm.id, a.name)
    assert env.dm.kind == "dm"


async def check_limits(env: ContractEnv) -> None:
    limits = env.adapter.limits
    assert limits.max_message_len >= 100
    assert limits.max_upload_bytes >= 0  # 0: no files
    assert limits.markdown


async def check_is_addressed(env: ContractEnv) -> None:
    a = env.adapter
    assert a.is_addressed(env.make_message(env.dm, "hello", None)) is True
    assert a.is_addressed(env.make_message(env.group, "hello", a.self_user)) is True
    assert a.is_addressed(env.make_message(env.group, "just chatting", None)) is False


async def check_send(env: ContractEnv) -> None:
    ref = await env.adapter.send(env.group, Content(text="hello"))
    assert isinstance(ref, MessageRef)
    assert ref.conversation_id == env.group.id
    assert _namespaced(ref.id, env.adapter.name)


async def check_reply_sink(env: ContractEnv) -> None:
    a = env.adapter
    sink = a.reply_sink(env.make_message(env.group, "hi", a.self_user))
    assert isinstance(sink, ReplySink)
    assert sink.capabilities <= capabilities_of(a), sink.capabilities - capabilities_of(a)
    assert sink.limits.max_message_len > 0
    assert sink.conversation.id == env.group.id


async def check_history(env: ContractEnv) -> None:
    a = env.adapter
    if not isinstance(a, History):
        return  # nothing to check: the capability is optional
    first = await a.send(env.group, Content(text="one"))
    second = await a.send(env.group, Content(text="two"))
    history = await a.fetch_history(env.group, 10)
    ids = [m.id for m in history]
    assert second.id in ids and first.id in ids
    assert ids.index(second.id) < ids.index(first.id), "history must be newest first"
    assert len(await a.fetch_history(env.group, 1)) <= 1
    for ref in (first, second):
        got = await a.fetch_message(ref)
        if got is None:
            assert env.fetch_message_may_be_none, "fetch_message lost a message we just sent"
        else:
            assert got.id == ref.id


async def check_claimed_capabilities_have_their_methods(env: ContractEnv) -> None:
    """Every capability the adapter claims has each method the Protocol
    declares, and an `async def` there is a coroutine function here."""
    a = env.adapter
    for name in capabilities_of(a):
        for attr, declared in vars(CAPABILITIES[name]).items():
            if attr.startswith("_") or not inspect.isfunction(declared):
                continue
            impl = getattr(a, attr)
            assert callable(impl), f"{name}.{attr}"
            if inspect.iscoroutinefunction(declared):
                assert inspect.iscoroutinefunction(impl), f"{name}.{attr} must be async"


async def check_commands_registration(env: ContractEnv) -> None:
    """An adapter declaring `Commands` answers `register_commands` with the
    set of command names it serves natively, all of them real specs."""
    from bananabot.commands import builtin  # noqa: F401 — registers the neutral commands
    from bananabot.commands.spec import registered
    from bananabot.interfaces.capabilities import Commands

    a = env.adapter
    if not isinstance(a, Commands):
        return
    specs = registered()
    served = await a.register_commands(specs)
    assert isinstance(served, (set, frozenset)), f"register_commands returned {type(served).__name__}"
    assert all(isinstance(n, str) for n in served)
    assert served <= {s.name for s in specs}, "serving a command that was not offered"


async def check_declared_native_commands_cover_every_spec(env: ContractEnv) -> None:
    """An adapter that declares `native_commands` has decided about every
    neutral command: adding one to the registry fails here until it does."""
    from bananabot.commands import builtin  # noqa: F401
    from bananabot.commands.spec import registered

    declared = getattr(env.adapter, "native_commands", None)
    if declared is None:
        return
    missing = {s.name for s in registered()} - set(declared) - set(getattr(env.adapter, "text_commands", ()))
    assert not missing, f"{env.adapter.name} must serve (or not) {sorted(missing)}: add to native_commands or text_commands"


async def check_stop_ends_start(env: ContractEnv) -> None:
    a = env.adapter
    task = asyncio.ensure_future(a.start())
    await asyncio.sleep(0.01)
    await a.stop()
    await asyncio.wait_for(task, 5)  # start returns (or raises nothing) once stopped
    await a.stop()  # after start has ended
    await a.stop()  # and again


async def check_optional_properties(env: ContractEnv) -> None:
    a = env.adapter
    if hasattr(a, "connected"):
        assert isinstance(a.connected, bool)
    if hasattr(a, "mention"):
        assert isinstance(a.mention(a.self_user.id, a.self_user.name), str)


CHECKS: dict[str, Callable[[ContractEnv], Awaitable[None]]] = {
    fn.__name__.removeprefix("check_"): fn
    for fn in (
        check_name_and_identity,
        check_limits,
        check_is_addressed,
        check_send,
        check_reply_sink,
        check_history,
        check_claimed_capabilities_have_their_methods,
        check_commands_registration,
        check_declared_native_commands_cover_every_spec,
        check_stop_ends_start,
        check_optional_properties,
    )
}
