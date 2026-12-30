"""
contacts.py — finding who to write to, on any running platform.

A platform with a directory implements `find_contacts` and `open_contact` on
its adapter, and decides there what the person asking may reach. For any other
platform a contact is a person whose direct messages are on record: someone
who has written to the bot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from bananabot.platform import catalog, record, registry
from bananabot.interfaces.adapter import PlatformAdapter
from bananabot.interfaces.messages import Conversation


@dataclass(frozen=True)
class Contact:
    id: str  # the person's or channel's namespaced id
    name: str
    kind: Literal["person", "channel"]
    where: str  # the server or platform, to tell namesakes apart
    username: str = ""  # a second name it goes by, if any


def platform_label(name: str) -> str:
    spec = catalog.spec_for(name)
    return spec.label if spec is not None else name


async def _find_on(adapter: PlatformAdapter, query: str, requester_id: str) -> list[Contact]:
    find = getattr(adapter, "find_contacts", None)
    if find is not None:
        return await find(query, requester_id)
    return [
        Contact(c.id, c.name, "person", platform_label(adapter.name))
        for c in await record.direct_conversations(adapter.name)
        if query.lower() in c.name.lower() or query == c.id.partition(":")[2]
    ]


async def find(query: str, requester_id: str, platform: str = "") -> list[Contact]:
    """Contacts matching a name (`Bob`, `@bob`, `#general`) or a contact id, on
    `platform` or on every connected one. Exact matches win over partial ones."""
    named, sep, native = query.partition(":")
    if sep and registry.adapter_for(named) is not None:
        platform, query = named, native
    kind = "channel" if query.startswith("#") else ""
    query = query.strip().lstrip("@#").strip()
    if not query:
        return []
    found: list[Contact] = []
    for adapter in registry.adapters():
        if platform in ("", adapter.name) and registry.is_connected(adapter):
            found += [c for c in await _find_on(adapter, query, requester_id) if kind in ("", c.kind)]
    wanted = query.casefold()
    exact = [c for c in found if wanted in (c.name.casefold(), c.username.casefold(), c.id.partition(":")[2])]
    return exact or found


async def open_conversation(contact: Contact) -> tuple[PlatformAdapter, Conversation]:
    """Where to send for this contact."""
    adapter = registry.adapter_for(contact.id)
    if adapter is None:
        raise LookupError(f"{platform_label(contact.id.partition(':')[0])} is not running.")
    open_contact = getattr(adapter, "open_contact", None)
    if open_contact is not None:
        return adapter, await open_contact(contact)
    return adapter, Conversation(contact.id, "dm", name=contact.name)
