"""send_message and the contacts it can reach, across platforms."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from bananabot.platform import record, registry
from bananabot.interfaces.adapter import Limits
from bananabot.platform.discord.adapter import DiscordAdapter
from bananabot.interfaces.messages import Conversation, Message, MessageRef, User
from bananabot.interfaces.request import RequestContext, bind_request
from bananabot.tools.messaging_tools import send_message

ALICE = User("discord:1", "Alice")


@pytest.fixture(autouse=True)
def _record(tmp_path, monkeypatch):
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    record.close()
    monkeypatch.setattr(record, "db_path", lambda: str(tmp_path / "messages.db"))
    record.reopen()
    yield
    record.close()


class Insta:
    """No directory of its own: its contacts come from the record."""

    name = "instagram"
    limits = Limits(1000, 0)
    connected = True
    self_user = User("instagram:me", "banana", True)

    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    async def send(self, conversation, content, reply_to=None) -> MessageRef:
        self.sent.append((conversation.id, content.text))
        return MessageRef(f"instagram:s{len(self.sent)}", conversation.id)


class Channel:
    def __init__(self, cid, name="", guild=None, open_to=()):
        self.id, self.name, self.guild, self.open_to, self.sent = cid, name, guild, open_to, []

    def permissions_for(self, who):
        ok = who.id in self.open_to
        return SimpleNamespace(view_channel=ok, send_messages=ok)

    async def send(self, text, files=None, reference=None):
        self.sent.append(text)
        return SimpleNamespace(id=900, channel=self)


class Member:
    def __init__(self, uid, name, bot=False):
        self.id, self.name, self.display_name, self.bot = uid, name.lower(), name, bot
        self.dm_channel = Channel(5000 + uid)


EVERYONE = SimpleNamespace(id=0)


@pytest.fixture
def discord_world():
    alice, bob, bobby = Member(1, "Alice"), Member(2, "Bob"), Member(3, "Bobby")
    guild = SimpleNamespace(name="Home", default_role=EVERYONE, members=[alice, bob, bobby, Member(9, "BobBot", True)])
    general, staff = Channel(50, "general", guild, {0, 1}), Channel(51, "staff", guild, set())
    guild.text_channels = [general, staff]
    guild.get_member = lambda uid: next((m for m in guild.members if m.id == uid), None)
    other = SimpleNamespace(name="Elsewhere", default_role=EVERYONE, members=[Member(7, "Zoe")], text_channels=[], get_member=lambda uid: None)
    people = {m.id: m for g in (guild, other) for m in g.members}
    channels = {c.id: c for c in (general, staff, *(m.dm_channel for m in people.values()))}
    client = SimpleNamespace(
        guilds=[guild, other], get_user=people.get, get_channel=channels.get, user=SimpleNamespace(id=99, name="bot", display_name="bot", bot=True),
        is_ready=lambda: True, is_closed=lambda: False,
    )
    adapter = DiscordAdapter(client)
    registry.register(adapter)
    return SimpleNamespace(adapter=adapter, bob=bob, zoe=people[7], general=general, staff=staff)


@pytest.fixture
def insta():
    adapter = Insta()
    registry.register(adapter)
    return adapter


async def _heard_from(name, person):
    await record.record(Message(
        f"instagram:{name}-1", Conversation(f"instagram:{person}", "dm", name=name), User(f"instagram:{person}", name),
        "hello", datetime.now(timezone.utc),
    ))


def _as(user, conversation="discord:50"):
    return bind_request(RequestContext(conversation=Conversation(conversation, "group"), requester=user))


async def test_from_discord_to_instagram_and_back(discord_world, insta):
    await _heard_from("carol", "777")
    with _as(ALICE):
        assert (await send_message("@carol", "dinner at 8?")).startswith("Sent to carol")
    assert insta.sent == [("instagram:777", "Message from Alice on Discord:\ndinner at 8?")]
    # Ours is on record, so the bot has it as context when carol answers.
    assert (await record.recent("instagram:777", 5))[-1].text.endswith("dinner at 8?")
    with _as(User("instagram:777", "carol"), "instagram:777"):
        assert "Sent to Alice" in await send_message("Alice", "yes!", platform="Discord")
    sent = discord_world.adapter.client.get_channel(5001).sent
    assert sent == ["Message from carol on Instagram:\nyes!"]


async def test_an_exact_name_wins_and_several_matches_send_nothing(discord_world):
    with _as(ALICE):
        assert "Sent to Bob " in await send_message("bob", "hi")
        assert discord_world.bob.dm_channel.sent
        answer = await send_message("bo", "hi")
        assert "several match" in answer and "discord:2" in answer and "discord:3" in answer and "BobBot" not in answer
        assert len(discord_world.bob.dm_channel.sent) == 1
        assert "Sent to Bob " in await send_message("discord:2", "again")


async def test_nobody_reaches_further_than_they_could_themselves(discord_world, link_admin):
    outsider = User("instagram:777", "carol")
    with _as(ALICE, "discord:1234"):
        assert "Sent to general (channel, Home)" in await send_message("#general", "hi")
        assert "no contact" in await send_message("#staff", "hi")
        assert "no contact" in await send_message("discord:51", "hi")
        assert "no contact" in await send_message("Zoe", "hi")  # no server in common
    with _as(outsider, "instagram:777"):
        assert "Sent to general" in await send_message("#general", "hi")  # open to everyone
        assert "no contact" in await send_message("#staff", "hi")
    link_admin("instagram:777")
    with _as(outsider, "instagram:777"):
        assert "Sent to staff" in await send_message("#staff", "hi")


async def test_what_cannot_be_sent_says_why(discord_world, insta):
    with _as(ALICE):
        assert "just answer here" in (await send_message("#general", "hi")).lower()
        assert "empty" in await send_message("Bob", "  ")
        assert "not connected" in await send_message("Bob", "hi", platform="telegram")
        assert "must fit in" in await send_message("Bob", "x" * 2000)
        assert "no contact" in await send_message("#", "hi")

        async def refuse(*a, **k):
            raise RuntimeError("within 24 hours")

        await _heard_from("carol", "777")
        insta.send = refuse
        assert "not delivered to carol: within 24 hours" in await send_message("carol", "hi")
    assert "nobody asked" in await send_message("Bob", "hi")
    assert not discord_world.bob.dm_channel.sent


def test_the_bot_never_pings_everyone():
    from bananabot.platform.discord.bot import BananaBot

    assert "everyone" not in BananaBot().allowed_mentions.to_dict()["parse"]
