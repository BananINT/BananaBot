"""The details card, "Reply details", and the `!name` forms of Discord's commands."""
import time
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import discord
import pytest

import bananabot.engines
from bananabot.pipeline import core, generation, reply_details
from bananabot.settings import flags
from bananabot.reminders import reminders
from bananabot.knowledge import skills
from bananabot.platform.discord.cogs.details import NOT_OURS, NOTHING_STORED, DetailsCog
from bananabot.commands.spec import registered
from bananabot.settings.config import config
from bananabot.rendering.details_card import card_lines, card_text
from bananabot.interfaces.engine import GenerationResult
from bananabot.platform.discord.bot import BananaBot
from bananabot.platform import record, registry
from bananabot.interfaces.adapter import Content
from bananabot.platform.discord.adapter import DiscordAdapter
from bananabot.platform.instagram.adapter import InstagramAdapter
from bananabot.interfaces.messages import Attachment, Conversation, Message, User
from bananabot.platform.reply_recording import recording
from bananabot.interfaces.reply_metadata import ReplyDetails

from fakes import ALICE, BOT, CONV, DM, FakeAdapter, NoHistoryAdapter, msg

BOB = User("fake:bob", "Bob")


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "message_record_per_conversation", 200)
    monkeypatch.setattr(config, "message_record_retention_days", 30)
    monkeypatch.setattr(config, "reminder_db_path", str(tmp_path / "reminders.db"))
    monkeypatch.setattr(core, "check_rate_limit", AsyncMock(return_value=(True, 0)))
    monkeypatch.setattr(
        "bananabot.access.authorization.authorization_manager.handle_text_reply", AsyncMock(return_value=False)
    )
    saved = flags.is_bot_replies_enabled()
    flags.set_bot_replies_enabled(False)
    yield
    flags.set_bot_replies_enabled(saved)


@pytest.fixture
def model(monkeypatch):
    """A model that answers "answer"; returns what each request was given."""
    asked = []

    async def respond(**kwargs):
        asked.append(kwargs)
        await kwargs["on_update"]("answer", "m1", "writing")
        details = ReplyDetails(requested_model="m1", output_tokens=7, rounds=1)
        return GenerationResult("answer", "m1", False, 7, 1.0, "", [], "stop", details)

    async def resolve(client=None):
        return "m1"

    monkeypatch.setattr(bananabot.engines.engine, "generate_response", respond)
    monkeypatch.setattr(generation, "resolve_model", resolve)
    return asked


async def send(adapter, message, **kwargs) -> AsyncMock:
    answer = AsyncMock()
    await core.handle_message(adapter, message, answer, **kwargs)
    return answer


async def history(conversation=CONV) -> list[str]:
    return [m.text for m in await record.recent(conversation.id, 50)]


def texts(adapter) -> list[str]:
    return [content.text for _, content in adapter.sent]


# ── The card ──────────────────────────────────────────────────────────────────

FULL = ReplyDetails(
    requested_model="org/asked-model-GGUF", served_model="org/other", backend="LM Studio",
    persona="Serious", persona_is_default=False, note="!recap", input_tokens=5210, cached_tokens=4096,
    thinking_tokens=610, output_tokens=838, queue_seconds=0.2, first_token_seconds=0.8,
    generation_seconds=19.0, total_seconds=24.2, rounds=3, context_limit=32768, dropped_messages=3,
    temperature=0.7, thinking_enabled=True, stop_reason="eosFound", used_vision=True, reasoned=True,
    tools=[
        {"name": "WebSearch", "seconds": 1.0, "failed": False},
        {"name": "Bash", "seconds": 0.3, "failed": False},
        {"name": "WebSearch", "seconds": 2.0, "failed": True},
    ],
)


def test_card_with_every_field():
    assert dict(card_lines(FULL)) == {
        "Model": "asked for org/asked-model-GGUF, answered by org/other · LM Studio",
        "Persona": "Serious",
        "Note": "!recap",
        "Tokens": "838 out = 610 thinking + 228 answer · 5,210 in, last round (4,096 cached)",
        "Speed": "44 tok/s, thinking included, tools and waiting excluded",
        "Time": "24s total; queue 0.2s, first token 0.8s, generating 19s, tools 3.3s",
        "Tools": "WebSearch ×2, 3.0s, 1 failed\nBash, 0.3s",
        "Context": "limit 32,768 tokens · 3 older messages left out to fit",
        "Run": "3 rounds · finished normally · thinking on · temperature 0.7 · used vision",
    }
    assert card_text(FULL).startswith("ℹ️ Reply details\nModel: ")
    assert "Tools:\nWebSearch ×2" in card_text(FULL)


def test_card_with_nothing_known():
    assert card_lines(ReplyDetails()) == [("Run", "thinking: model default")]


def test_card_estimates_and_reported_speed():
    lines = dict(card_lines(ReplyDetails(
        requested_model="m", served_model="m", output_tokens=100, output_estimated=True,
        thinking_tokens=40, thinking_estimated=True, input_tokens=9, rounds=1, generation_seconds=10.0,
        thinking_enabled=False, stop_reason="weird", persona="x", persona_is_default=True,
    )))
    assert lines["Model"] == "m" and lines["Persona"] == "x (default)"
    assert lines["Tokens"] == "~100 out = ~40 thinking + ~60 answer · 9 in"
    assert lines["Speed"] == "~10 tok/s, tools and waiting excluded"
    assert lines["Run"] == "1 round · stopped: weird · thinking off"
    reported = dict(card_lines(ReplyDetails(reported_tps=7.25, reasoned=True)))
    assert reported["Speed"] == "7.2 tok/s, as reported by the backend"


def test_card_with_hostile_names_and_very_many_tools():
    hostile = "@everyone <@1> `**" + "x" * 5000
    details = ReplyDetails(
        requested_model=hostile, backend=hostile, persona=hostile, note=hostile,
        tools=[{"name": f"{hostile}{i}" if i % 2 else f"t{i}", "seconds": 1, "failed": True} for i in range(60)],
    )
    from bananabot.platform.discord.cogs.details import details_embed

    embed = details_embed(details)
    assert len(embed) <= 6000 and all(len(f.value) <= 1024 for f in embed.fields)
    text = card_text(details)
    assert "@everyone" not in text and "<@" not in text and "`" not in text and "**" not in text
    assert "more tools (" in dict(card_lines(details))["Tools"]


def test_embed_escapes_markdown():
    from bananabot.platform.discord.cogs.details import details_embed

    embed = details_embed(ReplyDetails(requested_model="a__b__c"))
    assert embed.fields[0].value == r"a\_\_b\_\_c"


async def test_the_card_fits_instagrams_bytes():
    api = NS(send_text=AsyncMock(return_value="mid"))
    adapter = InstagramAdapter(api)
    many = ReplyDetails(**{**FULL.__dict__, "note": "é" * 300, "tools": [
        {"name": f"outil_très_précis_{i}", "seconds": 1, "failed": True} for i in range(40)
    ]})
    await adapter.send(Conversation("instagram:1", "dm"), Content(card_text(many)))
    pieces = [call.args[1] for call in api.send_text.await_args_list]
    assert len(pieces) > 1 and all(len(p.encode()) <= 1000 for p in pieces)


# ── !info and ℹ️ ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", ["!info", "ℹ️", "ℹ", "  ℹ️ \n"])
async def test_info_shows_the_latest_reply(text):
    await reply_details.save(["fake:a"], CONV.id, ReplyDetails(requested_model="older"))
    await reply_details.save(["fake:b"], CONV.id, ReplyDetails(requested_model="newer"))
    adapter = NoHistoryAdapter()
    answer = await send(adapter, msg(1, text))
    answer.assert_not_awaited()
    assert "Model: newer" in texts(adapter)[0]
    assert await history() == []


async def test_info_without_a_reply():
    adapter = NoHistoryAdapter()
    await send(adapter, msg(1, "!info"))
    assert texts(adapter) == ["I have no details for a reply here yet."]


@pytest.mark.parametrize("text", ["what is ℹ️ for?", "ℹ️ please", "ℹ️ℹ️", "! info"])
async def test_an_emoji_in_a_sentence_is_chat(text):
    adapter = NoHistoryAdapter()
    answer = await send(adapter, msg(1, text, conversation=DM))
    answer.assert_awaited_once()
    assert adapter.sent == [] and await history(DM) == [text]


async def test_the_emoji_with_a_file_is_chat():
    message = msg(1, "ℹ️", conversation=DM)
    message = Message(**{**message.__dict__, "attachments": (Attachment("1", "a.png"),)})
    (await send(NoHistoryAdapter(), message)).assert_awaited_once()


async def test_discord_does_not_run_them_as_text(model):
    adapter = DiscordAdapter(NS(user=NS(id=1000, display_name="bot", bot=True)))
    registry.register(adapter)
    adapter.send = AsyncMock()
    dm = Conversation("discord:5", "dm")
    for text in ("!info", "ℹ️", "!tldr", "!translate fr hi", "!reminders", "!roast x", "!summary x", "!help"):
        message = Message("discord:1", dm, User("discord:7", "u"), text, datetime.now(timezone.utc))
        answer = await send(adapter, message)
        answer.assert_awaited_once()  # a DM, so it stays chat, as before
    adapter.send.assert_not_awaited()
    assert not model


def test_discord_names_every_neutral_command():
    names = {spec.name for spec in registered()}
    assert names == DiscordAdapter.native_commands | DiscordAdapter.text_commands


# ── Model commands ────────────────────────────────────────────────────────────

async def test_translate_answers_without_tools_and_stays_out_of_history(model):
    adapter = NoHistoryAdapter()
    await send(adapter, msg(1, "!translate French hello there\nfriend"))
    request = model[0]
    assert request["system_prompt"].startswith("Translate the text into French.")
    assert request["messages"][0].content == "hello there\nfriend" and not request["tools"]
    assert adapter.sink.sent[-1].text.startswith("answer")
    assert await history() == []
    assert (await reply_details.latest(CONV.id)).output_tokens == 7
    info = NoHistoryAdapter()
    await send(info, msg(2, "!info"))
    assert "Model: m1" in texts(info)[0]


async def test_roast_takes_the_message_before(model):
    adapter = NoHistoryAdapter()
    await send(adapter, msg(1, "I love pineapple pizza", author=BOB))
    await send(adapter, msg(2, "!help"))
    await send(adapter, msg(3, "ℹ️"))
    await send(adapter, msg(4, "!roast"))
    assert model[0]["messages"][0].content == "I love pineapple pizza"
    assert "Roast the message" in model[0]["system_prompt"]
    assert await history() == ["I love pineapple pizza"]


async def test_summary_of_our_own_reply_comes_without_its_footer(model):
    adapter = FakeAdapter([msg(1, "the plan is soup\n-# \u200b\u2060\u200d\u200b💬 m • 3 tok", author=BOT)])
    await send(adapter, msg(2, "!summary"))
    assert model[0]["messages"][0].content == "the plan is soup"


@pytest.mark.parametrize("command", ["!roast", "!summary"])
async def test_nothing_to_work_on(model, command):
    adapter = NoHistoryAdapter()
    await send(adapter, msg(1, command))
    assert "no earlier message" in texts(adapter)[0] and not model


async def test_tldr(model):
    adapter = NoHistoryAdapter()
    for n, line in enumerate(["we meet at noon", "bring cake", "ok"]):
        await send(adapter, msg(n, line, author=BOB))
    await send(adapter, msg(5, "!tldr 2"))
    content = model[0]["messages"][0].content
    assert "Bob: bring cake\nBob: ok" in content and "noon" not in content and "tldr" not in content


async def test_tldr_needs_two_messages(model):
    adapter = NoHistoryAdapter()
    await send(adapter, msg(1, "!tldr"))
    assert texts(adapter) == ["⚠️ Not enough messages to summarize."] and not model


@pytest.mark.parametrize("text,expected", [
    ("!translate", "Usage: `!translate <language> <text>`"),
    ("!translate fr", "Usage: `!translate <language> <text>`"),
    ("!tldr ten", "`count` must be a number."),
    ("!tldr 1", "`count` must be between 2 and 50."),
    ("!tldr 51", "`count` must be between 2 and 50."),
    ("!tldr 5 more", "Usage: `!tldr [count]`"),
    ("!reminders soon", "`id` must be a number."),
    ("!info now", None),
])
async def test_wrong_arguments(model, text, expected):
    adapter = NoHistoryAdapter()
    await send(adapter, msg(1, text))
    if expected:
        assert texts(adapter) == [expected]
    assert not model and await history() == []


async def test_the_rate_limit_covers_model_commands_only(model, monkeypatch):
    limit = AsyncMock(return_value=(False, 30))
    monkeypatch.setattr(core, "check_rate_limit", limit)
    adapter = NoHistoryAdapter()
    for n, text in enumerate(["!roast x", "!summary x", "!translate fr x", "!tldr"]):
        await send(adapter, msg(n, text))
    assert len(texts(adapter)) == 4 and all("too fast" in t for t in texts(adapter))
    assert not model and limit.await_count == 4
    for n, text in enumerate(["!help", "!info", "!reminders", "!ftg", "!tldr ten"]):
        await send(adapter, msg(10 + n, text))
    assert limit.await_count == 4
    assert await history() == []


async def test_another_bot_needs_to_mention_us_to_run_the_model(model):
    flags.set_bot_replies_enabled(True)
    other = User("fake:other", "Other", True)
    await send(NoHistoryAdapter(), msg(1, "!roast x", author=other))
    assert not model and await history() == ["!roast x"]


async def test_lockdown(model, monkeypatch):
    monkeypatch.setattr(flags, "is_locked", lambda: True)
    adapter = NoHistoryAdapter()
    await send(adapter, msg(1, "!roast x"))
    assert not model and "locked down" in adapter.sink.private[0]


# ── History ───────────────────────────────────────────────────────────────────

async def test_what_is_and_is_not_recorded(monkeypatch):
    skills.save_skill("recap", "Sums up", "Be short.", new=True)
    adapter = NoHistoryAdapter()
    await send(adapter, msg(1, "!help"))
    await send(adapter, msg(2, "!recap this"))
    await send(adapter, msg(3, "!unknown"))
    await send(adapter, msg(4, "hello"))
    assert await history() == ["!recap this", "!unknown", "hello"]
    monkeypatch.setattr(
        "bananabot.access.authorization.authorization_manager.handle_text_reply", AsyncMock(return_value=True)
    )
    await send(adapter, msg(5, "yes"))
    assert "yes" not in await history()


async def test_a_command_stays_hidden_when_delivered_again():
    adapter = NoHistoryAdapter()
    command = msg(1, "!help")
    await send(adapter, command)
    await record.record_many([command])  # read again after a restart
    assert await history() == []


async def test_our_hidden_answer_stays_hidden_when_read_back_under_another_id():
    adapter = NoHistoryAdapter()
    await send(adapter, msg(1, "!help"))
    whole = texts(adapter)[0]

    def echo(n, text):
        return Message(f"fake:api{n}", CONV, BOT, text, datetime.now(timezone.utc), raw={"id": n})

    await record.record_many([echo(1, whole), echo(2, whole[10:60]), echo(3, "something else")])
    assert await history() == ["something else"]


async def test_a_streamed_hidden_reply_is_recorded_hidden(monkeypatch):
    monkeypatch.setattr("bananabot.platform.reply_recording.EDIT_WRITE_SECONDS", 0.01)
    adapter = NoHistoryAdapter()
    sink = recording(adapter.sink, adapter, hidden=True)
    await sink.send_first(Content("secret"))
    assert await history() == []


# ── Reminders ─────────────────────────────────────────────────────────────────

def remind(user, note="water the plants"):
    return reminders.schedule(
        channel_id=CONV.id, user_id=user.id, user_name=user.name, note=note, due_at=time.time() + 3600
    )


async def test_reminders_are_your_own():
    mine, theirs = remind(ALICE), remind(BOB, "bob's secret")
    adapter = NoHistoryAdapter()
    await send(adapter, msg(1, "!reminders"))
    listed = texts(adapter)[0]
    assert f"#{mine.id} " in listed and "water the plants" in listed and "UTC" in listed
    assert "secret" not in listed and "<t:" not in listed
    await send(adapter, msg(2, f"!reminders {theirs.id}"))
    assert "no pending reminder" in texts(adapter)[-1]
    assert [r.id for r in reminders.pending(user_id=BOB.id)] == [theirs.id]
    await send(adapter, msg(3, f"!reminders #{mine.id}"))
    assert "Cancelled" in texts(adapter)[-1] and not reminders.pending(user_id=ALICE.id)
    await send(adapter, msg(4, "!reminders"))
    assert texts(adapter)[-1] == "You have no reminders pending."


async def test_help_lists_the_new_commands():
    adapter = NoHistoryAdapter()
    await send(adapter, msg(1, "!help"))
    for name in ("info", "tldr", "translate", "reminders", "roast", "summary"):
        assert f"!{name}" in texts(adapter)[0]


@pytest.mark.parametrize("name", ["info", "tldr", "translate", "reminders", "roast", "summary", "help", "ftg", "link"])
def test_a_skill_cannot_take_a_command_name(name):
    with pytest.raises(Exception, match="is a command"):
        skills.save_skill(name, "d", "i", new=True)


# ── Discord ───────────────────────────────────────────────────────────────────

async def test_the_menu_loads_and_unloads():
    bot = BananaBot()
    await bot.load_extension("bananabot.platform.discord.cogs.details")
    menu = bot.tree.get_command("Reply details", type=discord.AppCommandType.message)
    payload = menu.to_dict(bot.tree)
    assert payload["contexts"] == [0, 1, 2] and payload["integration_types"] == [0, 1]
    await bot.unload_extension("bananabot.platform.discord.cogs.details")
    assert bot.tree.get_command("Reply details", type=discord.AppCommandType.message) is None


async def test_the_menu():
    cog = DetailsCog(NS(user=NS(id=1000)))

    async def show(message_id, author=1000):
        interaction = NS(response=NS(send_message=AsyncMock()))
        await cog.show(interaction, NS(id=message_id, author=NS(id=author)))
        call = interaction.response.send_message.await_args
        assert call.kwargs["ephemeral"] is True
        return call

    await reply_details.save(["discord:1", "discord:2"], "discord:5", ReplyDetails(requested_model="m"))
    for message_id in (1, 2):
        assert (await show(message_id)).kwargs["embed"].fields[0].value == "m"
    assert (await show(3)).args == (NOTHING_STORED,)
    assert (await show(1, author=7)).args == (NOT_OURS,)


def test_help_mentions_the_menu():
    from bananabot.platform.discord.cogs.help import _build_help_embed

    assert any("Reply details" in f.value for f in _build_help_embed().fields)


async def test_discord_does_not_look_for_prefix_commands(caplog):
    bot = BananaBot()
    bot.get_context = AsyncMock()
    await bot.on_message(NS(content="!info", author=NS(bot=False, id=1)))
    bot.get_context.assert_not_awaited()
