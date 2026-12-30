"""Tests for the neutral platform model, its Discord conversion, and the
namespaced-id boundary (rate limiter, admin check, request registry)."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from bananabot.pipeline import attachments
from bananabot.access import rate_limiter
from bananabot.settings.config import config
from bananabot.access.account import is_admin
from bananabot.interfaces.adapter import Content, Limits, PlatformAdapter
from bananabot.interfaces.capabilities import Editable
from bananabot.platform.capabilities import capabilities_of
from bananabot.platform.discord.convert import (
    to_attachment,
    to_conversation,
    to_message,
    to_user,
)
from bananabot.interfaces.messages import (
    Attachment,
    Conversation,
    MessageRef,
    User,
    ensure_id,
    make_id,
    native_int,
    split_id,
)


# ── ids ───────────────────────────────────────────────────────────────────────

def test_id_helpers_round_trip():
    pid = make_id("discord", 123)
    assert pid == "discord:123"
    assert split_id(pid) == ("discord", "123")
    assert native_int(pid) == 123


def test_split_id_rejects_bare_ids():
    with pytest.raises(ValueError):
        split_id("123")
    with pytest.raises(ValueError):
        native_int("matrix:!room")


def test_ensure_id_namespaces_ints_only():
    assert ensure_id(5) == "discord:5"
    assert ensure_id("discord:5") == "discord:5"
    assert ensure_id("matrix:abc") == "matrix:abc"


# ── conversion ────────────────────────────────────────────────────────────────

def fake_attachment(**kw):
    base = dict(id=42, filename="a.png", content_type="image/png", size=7, url="https://cdn/a.png")
    base.update(kw)
    return SimpleNamespace(**base)


def test_to_user():
    user = to_user(SimpleNamespace(id=1, display_name="Alice", bot=False))
    assert user == User("discord:1", "Alice", False)
    assert to_user(SimpleNamespace(id=2, name="Bot", bot=True)).is_bot


def test_to_conversation_kinds():
    assert to_conversation(SimpleNamespace(id=1, name="general", guild=object())).kind == "group"
    assert to_conversation(SimpleNamespace(id=2, guild=None)).kind == "dm"
    thread = to_conversation(
        SimpleNamespace(id=3, name="t", guild=object(), parent_id=1, owner_id=9)
    )
    assert thread == Conversation("discord:3", "thread", "discord:1", "t")


def test_to_attachment_maps_fields_and_voice():
    voice = fake_attachment(is_voice_message=lambda: True, duration=3.5)
    neutral = to_attachment(voice)
    assert (neutral.id, neutral.filename, neutral.content_type, neutral.size) == (
        "42", "a.png", "image/png", 7,
    )
    assert neutral.url == "https://cdn/a.png"
    assert neutral.is_voice and neutral.duration == 3.5
    assert neutral.raw is voice
    plain = to_attachment(fake_attachment(content_type=None))
    assert plain.content_type == "" and not plain.is_voice and plain.duration is None


def test_to_attachment_is_idempotent():
    neutral = to_attachment(fake_attachment())
    assert to_attachment(neutral) is neutral


async def test_attachment_fetch_uses_the_download_path(monkeypatch):
    seen = []

    async def fake_download(att):
        seen.append(att)
        return b"bytes"

    monkeypatch.setattr(attachments, "_download", fake_download)
    neutral = to_attachment(fake_attachment())
    assert await neutral.fetch() == b"bytes"
    assert seen == [neutral]


async def test_attachment_without_fetch_hook_raises():
    with pytest.raises(RuntimeError):
        await Attachment(id="1", filename="x").fetch()


def test_to_message():
    author = SimpleNamespace(id=1, display_name="Alice", bot=False)
    mentioned = SimpleNamespace(id=2, display_name="Bob", bot=True)
    created = datetime(2026, 1, 1, tzinfo=timezone.utc)
    raw = SimpleNamespace(
        id=10,
        author=author,
        channel=SimpleNamespace(id=5, name="general", guild=object()),
        content="hi <@2>",
        clean_content="hi @Bob",
        mentions=[mentioned],
        reference=SimpleNamespace(message_id=9),
        attachments=[fake_attachment()],
        created_at=created,
    )
    message = to_message(raw)
    assert message.id == "discord:10"
    assert message.text == "hi @Bob"
    assert message.reply_to == "discord:9"
    assert message.mentions == (User("discord:2", "Bob", True),)
    assert message.attachments[0].filename == "a.png"
    assert message.conversation.id == "discord:5"
    assert message.created_at == created
    assert message.raw is raw


# ── capabilities ──────────────────────────────────────────────────────────────

class MinimalAdapter:
    name = "minimal"
    limits = Limits(max_message_len=100, max_upload_bytes=0)
    self_user = User("minimal:1", "bot", True)

    async def start(self): ...
    async def stop(self): ...
    def is_addressed(self, message): return True
    def reply_sink(self, message): ...

    async def send(self, conversation, content, reply_to=None):
        return MessageRef("minimal:1", conversation.id)


class EditingAdapter(MinimalAdapter):
    async def edit(self, ref, content): ...
    async def delete(self, ref): ...


def test_minimal_adapter_satisfies_core_protocol_only():
    adapter = MinimalAdapter()
    assert isinstance(adapter, PlatformAdapter)
    assert capabilities_of(adapter) == frozenset()


def test_capabilities_of_reports_what_is_implemented():
    adapter = EditingAdapter()
    assert isinstance(adapter, Editable)
    assert capabilities_of(adapter) == frozenset({"Editable"})


def test_content_defaults():
    assert Content().text == "" and Content().files == ()


# ── namespaced keys ───────────────────────────────────────────────────────────

async def test_rate_limit_int_and_namespaced_share_a_bucket(monkeypatch):
    rate_limiter._buckets.clear()
    monkeypatch.setattr(config, "rate_limit_requests", 1, raising=False)
    monkeypatch.setattr(config, "rate_limit_window_seconds", 60, raising=False)
    assert (await rate_limiter.check_rate_limit(77))[0] is True
    assert (await rate_limiter.check_rate_limit("discord:77"))[0] is False
    # another platform's user 77 is a different person
    assert (await rate_limiter.check_rate_limit("matrix:77"))[0] is True
    rate_limiter._buckets.clear()


def test_is_admin_accepts_both_forms(link_admin):
    link_admin("discord:4242")
    assert is_admin(4242)
    assert is_admin("discord:4242")
    assert not is_admin(1)
    assert not is_admin("discord:1")
    assert not is_admin("matrix:4242")
    assert not is_admin("discord:abc")
    assert not is_admin("4242")


def test_request_registry_normalises_channel_ids():
    from bananabot.pipeline import generation

    manager = generation.RequestManager()
    assert manager.get_lock(5) is manager.get_lock("discord:5")
    assert manager.get_lock(5) is not manager.get_lock("matrix:5")

    op = generation.ActiveOp(requester_id=1, task=None)
    generation.active_ops["discord:5"] = op
    try:
        assert generation.active_op_for(5) is op
        assert generation.active_op_for("discord:5") is op
        assert generation.active_op_for(6) is None
        assert generation.active_op_for(None) is None
    finally:
        generation.active_ops.pop("discord:5", None)


# ── attachments accept the neutral model ──────────────────────────────────────

async def test_attachment_blobs_accept_neutral_and_discord(monkeypatch):
    async def fake_download(att):
        assert isinstance(att, Attachment)
        return b"hello"

    monkeypatch.setattr(attachments, "_download", fake_download)
    neutral = Attachment(id="9", filename="n.txt", content_type="text/plain", size=5)
    legacy = fake_attachment(id=10, filename="l.txt", content_type="text/plain")

    blobs = await attachments.attachment_blobs([neutral, legacy])
    assert [(b.name, b.ref) for b in blobs] == [("n.txt", "9"), ("l.txt", "10")]
    assert "hello" in blobs[0].text


async def test_download_cap_applies_to_neutral_attachments(monkeypatch):
    monkeypatch.setattr(config, "max_attachment_bytes", 1024, raising=False)
    big = Attachment(id="1", filename="big.txt", size=5000, url="https://x/y")
    with pytest.raises(attachments.AttachmentError, match="over the 1 KB limit"):
        await attachments._download(big)
    blobs = await attachments.process_attachment(big)
    assert blobs[0].ref == "1" and "over the 1 KB limit" in blobs[0].text
