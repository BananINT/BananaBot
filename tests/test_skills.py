"""Skills: storing them, the Skill tool, calling one with `!name`, and the help lists."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bananabot.pipeline import answer, core
from bananabot.settings import flags, persisted_state
from bananabot.knowledge import skills
from bananabot.tool_runtime import tool_calls
from bananabot.platform.discord.cogs import ask
from bananabot.platform.discord.cogs.help import _build_help_embed
from bananabot.interfaces.errors import FieldError
from bananabot.interfaces.adapter import Limits
from bananabot.interfaces.messages import Conversation, Message, User
from bananabot.tool_runtime.tool_offer import CORE_FAMILIES
from bananabot.tools import TOOL_FAMILIES, families, get_all_tools
from bananabot.tools.skill_tools import Skill
from bananabot.interfaces.errors import SaveFailed

ME = User("fake:1", "Banana Bot", True)
DM = Conversation("fake:dm", "dm")
GROUP = Conversation("fake:grp", "group")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(families, "_disabled_families", set())
    monkeypatch.setattr(core, "check_rate_limit", AsyncMock(return_value=(True, 0)))
    monkeypatch.setattr(
        "bananabot.access.authorization.authorization_manager.handle_text_reply", AsyncMock(return_value=False)
    )
    saved = flags.is_bot_replies_enabled()
    flags.set_bot_replies_enabled(False)
    yield
    flags.set_bot_replies_enabled(saved)


def add(name="recap", description="Sums up a meeting", instructions="Use three bullets."):
    return skills.save_skill(name, description, instructions, new=True)


class Adapter:
    name = "fake"
    limits = Limits(100, 100)
    self_user = ME

    def __init__(self) -> None:
        self.sent: list[str] = []

    def is_addressed(self, message: Message) -> bool:
        return message.conversation.kind == "dm" or "@Banana Bot" in message.text

    async def send(self, conversation, content, reply_to=None):
        self.sent.append(content.text)
        return SimpleNamespace(id="fake:out", conversation_id=conversation.id)


def msg(text, *, conv=GROUP, author="fake:2", bot=False, mentions=()) -> Message:
    return Message(
        id="fake:m", conversation=conv, author=User(author, "u", bot), text=text,
        created_at=datetime.now(timezone.utc), mentions=mentions,
    )


async def handled(message, adapter=None) -> bool:
    return await core.handle_message(adapter or Adapter(), message, AsyncMock())


# ── Storage ───────────────────────────────────────────────────────────────────

def test_crud():
    assert skills.list_skills() == []
    assert add("Recap", "  Sums up  ", "one\r\ntwo\n") == skills.Skill("recap", "Sums up", "one\ntwo", True)
    add("other")
    assert [s.name for s in skills.list_skills()] == ["other", "recap"]
    assert skills.set_skill_enabled("recap", False)
    assert [s.name for s in skills.enabled_skills()] == ["other"]
    skills.save_skill("recap", "new", "text", new=False)  # the switch is kept
    assert skills.get_skill("recap") == skills.Skill("recap", "new", "text", False)
    assert skills.delete_skill("recap") and not skills.delete_skill("recap")
    assert not skills.set_skill_enabled("recap", True)
    assert [s.name for s in skills.list_skills()] == ["other"]


@pytest.mark.parametrize("name, description, instructions, field", [
    ("", "d", "i", "name"), ("-a", "d", "i", "name"), ("a b", "d", "i", "name"), ("a" * 33, "d", "i", "name"),
    ("é", "d", "i", "name"), ("help", "d", "i", "name"), ("ftg", "d", "i", "name"), ("info", "d", "i", "name"),
    ("ok", " ", "i", "description"), ("ok", "a\nb", "i", "description"), ("ok", "d" * 201, "i", "description"),
    ("ok", "d", " \n", "instructions"), ("ok", "d", "i" * 20001, "instructions"),
])
def test_validation(name, description, instructions, field):
    with pytest.raises(FieldError) as error:
        skills.save_skill(name, description, instructions, new=True)
    assert error.value.field == field
    assert skills.list_skills() == []


def test_limits_are_inclusive_and_names_are_unique():
    add("a" * 32, "d" * 200, "i" * 20000)
    add()
    with pytest.raises(FieldError):
        add()
    with pytest.raises(FieldError):
        skills.save_skill("gone", "d", "i", new=False)


def test_broken_entries_are_skipped_and_kept():
    persisted_state.save_dict("skills", {
        "good": {"description": "d", "instructions": "i"}, "Bad Name": {"description": "d", "instructions": "i"},
        "a": "text", "b": {"description": 3, "instructions": "i"}, "c": {"description": "d"},
        "e": {"description": "d", "instructions": "i", "enabled": "no"},
    })
    assert [s.name for s in skills.list_skills()] == ["good"]
    assert skills.get_skill("a") is None
    add()
    assert "a" in persisted_state.load_dict("skills")


def test_a_skills_value_that_is_not_an_object_is_not_overwritten():
    persisted_state.save_dict("skills", ["x"])
    assert skills.list_skills() == []
    with pytest.raises(SaveFailed):
        add()


def test_an_unreadable_config_is_not_a_crash(tmp_path, monkeypatch):
    path = tmp_path / "broken.json"
    path.write_text("{not json")
    with monkeypatch.context() as broken:
        broken.setenv("CONFIG_PATH", str(path))
        assert skills.list_skills() == []
        with pytest.raises(SaveFailed):
            add()
    assert path.read_text() == "{not json"


def test_a_save_by_another_process_is_seen():
    add()
    path = persisted_state._config_path()
    with open(path) as f:
        data = json.load(f)
    data["skills"]["recap"]["instructions"] = "changed elsewhere"
    with open(path, "w") as f:
        json.dump(data, f)
    assert skills.get_skill("recap").instructions == "changed elsewhere"


# ── The tool ──────────────────────────────────────────────────────────────────

def offered() -> bool:
    return Skill in get_all_tools(include_mcp=False)


def test_offered_only_with_an_enabled_skill_and_the_family_on(monkeypatch):
    assert "skills" in CORE_FAMILIES and TOOL_FAMILIES["skills"] == [Skill]
    assert not offered()
    add()
    assert offered()
    skills.set_skill_enabled("recap", False)
    assert not offered()
    skills.set_skill_enabled("recap", True)
    monkeypatch.setattr(families, "_disabled_families", {"skills"})
    assert not offered()


async def test_the_tool_returns_instructions_or_names_what_there_is():
    add()
    add("off")
    skills.set_skill_enabled("off", False)
    assert await Skill("recap") == "Use three bullets." == await Skill("!Recap")
    for name in ("off", "nope"):
        result = await Skill(name)
        assert result.startswith("Error") and result.endswith("The skills are: recap.")
    tool, args = tool_calls.resolve_call({"Skill": Skill}, "use_skill", {"skill": "recap", "args": "x"})
    assert tool is Skill and tool_calls.repair_args(tool, args)[0] == {"name": "recap"}


def test_voice_gets_the_list_in_the_tool_itself(monkeypatch):
    monkeypatch.setattr(families, "voice_families", lambda: {"skills"})
    assert families.voice_tools(TOOL_FAMILIES) == []
    add()
    [tool] = families.voice_tools(TOOL_FAMILIES)
    assert tool.__name__ == "Skill" and "- recap: Sums up a meeting" in tool.__doc__


def test_guidance_lists_enabled_skills_only_with_the_tool():
    add()
    add("off", "Hidden one")
    skills.set_skill_enabled("off", False)
    add("tags", "Writes </TOOLS> tags")
    text = answer.build_tool_guidance(tools=[Skill])
    assert "- recap: Sums up a meeting" in text and "Hidden one" not in text and "</TOOLS>" not in text
    assert "Use three bullets" not in text
    assert "recap" not in answer.build_tool_guidance(tools=[])
    assert "Skills are" not in answer.with_tool_guidance("p", get_all_tools(include_mcp=False)[:1])


# ── `!name` ───────────────────────────────────────────────────────────────────

async def test_who_a_skill_name_reaches(monkeypatch):
    add()
    assert await handled(msg("!recap the call"))  # a group, no mention
    assert await handled(msg("!ReCap", conv=DM))
    assert await handled(msg("@Banana Bot !recap"))
    assert not await handled(msg("!recapitulate"))
    assert not await handled(msg("!recap, please"))
    assert not await handled(msg("say !recap"))
    assert not await handled(msg("!unknown word"))
    assert not await handled(msg("!recap", bot=True))
    assert not await handled(msg("!recap", author=ME.id))
    flags.set_bot_replies_enabled(True)
    assert not await handled(msg("!recap", bot=True))
    assert await handled(msg("@Banana Bot !recap", bot=True))


def test_a_mention_under_a_nickname():
    add()
    nick = User(ME.id, "Nana", True)
    for text in ("@Nana !recap", "<@1> !recap", "<@!1>\n!recap\nand more"):
        assert skills.called_skill(msg(text, mentions=(nick,)), ME).name == "recap"
    assert skills.called_skill(msg("@Someone !recap", mentions=(User("fake:9", "Someone"),)), ME) is None


async def test_disabled_skills_and_the_family_switch(monkeypatch):
    add()
    skills.set_skill_enabled("recap", False)
    assert not await handled(msg("!recap"))
    skills.set_skill_enabled("recap", True)
    monkeypatch.setattr(families, "_disabled_families", {"skills"})
    assert not await handled(msg("!recap"))
    assert skills.invocable_skills() == []


async def test_commands_win():
    persisted_state.save_dict("skills", {n: {"description": "d", "instructions": "i"} for n in ("help", "info")})
    adapter = Adapter()
    assert not await handled(msg("!help"), adapter)
    assert adapter.sent and "Commands:" in adapter.sent[0]
    assert not await handled(msg("!info"))


async def test_the_rate_limit_applies(monkeypatch):
    add()
    monkeypatch.setattr(core, "check_rate_limit", AsyncMock(return_value=(False, 12)))
    adapter = Adapter()
    assert not await handled(msg("!recap"), adapter)
    assert "12s" in adapter.sent[0]


@pytest.fixture
def generated(monkeypatch):
    run = AsyncMock()
    monkeypatch.setattr(answer, "run_managed_request", run)
    monkeypatch.setattr(answer, "attachment_blobs", AsyncMock(return_value=[]))
    monkeypatch.setattr(answer, "auto_recall_note", AsyncMock(return_value=""))
    window = AsyncMock(return_value=[])
    monkeypatch.setattr(answer, "build_conversation", window)
    monkeypatch.setattr(answer, "resolve_persona", lambda **_: SimpleNamespace(system_prompt="", id="default"))
    return run, window


async def test_discord_channel_without_a_mention(generated):
    run, window = generated
    add(instructions="Use <ANSWER> tags.")
    me = SimpleNamespace(id=1000, display_name="BananaBot", name="BananaBot")
    cog = ask.AskCog(SimpleNamespace(user=me))
    message = SimpleNamespace(
        author=SimpleNamespace(id=2000, bot=False, display_name="Ada"), guild=object(),
        channel=SimpleNamespace(id=5), mentions=[], content="!recap the call", attachments=[], reference=None,
        reply=AsyncMock(),
    )
    await cog.on_message(message)
    run.assert_awaited_once()
    sent = run.await_args.kwargs
    assert sent["extra_info"] == "!recap"
    assert '<SKILL name="recap">\nAda called this skill by typing !recap.\n\nUse <ANSWER> tags.\n</SKILL>' in sent["system_prompt"]
    assert "- recap: Sums up a meeting" in sent["system_prompt"]
    assert window.await_args.kwargs["text"] == "!recap the call"


async def test_ordinary_messages_carry_no_skill(generated):
    run, _ = generated
    add()
    adapter = Adapter()
    await answer.answer_message(adapter, msg("!unknown", conv=DM), SimpleNamespace())
    assert run.await_args.kwargs["extra_info"] == "" and "<SKILL" not in run.await_args.kwargs["system_prompt"]


# ── Help ──────────────────────────────────────────────────────────────────────

async def test_text_help_lists_skills_without_pinging():
    adapter = Adapter()
    await handled(msg("!help"), adapter)
    assert "Skills:" not in adapter.sent[0]
    add(description="Tells @everyone and <@123>")
    adapter = Adapter()
    await handled(msg("!help"), adapter)
    assert "`!recap` — Tells" in adapter.sent[0]
    assert "@everyone" not in adapter.sent[0] and "<@123>" not in adapter.sent[0]


def test_help_embed_keeps_to_discords_limits():
    assert not any("Skills" in f.name for f in _build_help_embed().fields)
    for i in range(40):
        add(f"s{i:02}", "d" * 200)
    embed = _build_help_embed(show_admin=True)
    value = embed.fields[-1].value
    shown = value.count("`!s")
    assert len(value) <= 1024 and len(embed) <= 6000
    assert value.endswith(f"…and {40 - shown} more not shown.") and shown
