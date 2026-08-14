"""
Tests for mermaid rendering: what happens to a ```mermaid block on its way
into a Discord message.

The rendering itself is one HTTP call to somebody else's server and is stubbed
throughout — what needs pinning down is everything around it, because all of
it fails quietly:

  - the source block is *replaced*, so if the picture doesn't arrive the
    reader is left with a summary line and nothing to read;
  - the picture has to land on the page whose text mentions its source, which
    for a reply long enough to paginate is not the last page;
  - the bot reads its own messages back as history, and a `.png` recovered as
    if it were source text puts an empty `<CODE>` where the diagram was.
"""
from __future__ import annotations

import os

import pytest

# config.py exits the process on a missing variable, and it's imported
# transitively by nearly everything. Satisfy it before the first import.
os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.context import _SNIPPET, _language_for  # noqa: E402
from bananabot.diagrams import image_name, render_mermaid  # noqa: E402
from bananabot.live_view import CHUNK_LIMIT, LiveView, is_mermaid  # noqa: E402

DIAGRAM = "```mermaid\ngraph TD\n  A[User] --> B[Bot]\n```"
PNG = b"\x89PNG\r\n\x1a\n" + b"pretend this is a diagram"


class _FakeMessage:
    def __init__(self, content: str, files) -> None:
        self.content = content
        self.files: list = list(files or [])

    async def edit(self, content: str | None = None, **kwargs) -> None:
        if content is not None:
            self.content = content
        if "attachments" in kwargs:
            self.files = list(kwargs["attachments"])


class _Channel:
    def __init__(self) -> None:
        self.messages: list[_FakeMessage] = []

    async def send(self, content: str, files=None) -> _FakeMessage:
        message = _FakeMessage(content, files)
        self.messages.append(message)
        return message

    def filenames(self, page: int = 0) -> set[str]:
        return {f.filename for f in self.messages[page].files}


def _live(channel: _Channel) -> LiveView:
    return LiveView(
        send_first=channel.send,
        send_next=channel.send,
        status_line=lambda: "…",
        squeeze_threshold=1500,
    )


async def _render_into(live: LiveView, reply: str) -> None:
    """Stream a reply, then render its diagrams the way generation.py does."""
    await live.feed(reply)
    for diagram in live.take_diagrams():
        live.attach(image_name(diagram.source_name, PNG), PNG, near=diagram.source_name)


# ── Detection ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "lang, expected",
    [("mermaid", True), ("Mermaid", True), (" mermaid ", True),
     ("python", False), ("", False), ("mermaidjs", False)],
)
def test_only_a_mermaid_tag_counts(lang, expected):
    assert is_mermaid(lang) is expected


# ── What the message ends up holding ──────────────────────────────────────────

async def test_the_source_is_replaced_by_its_picture():
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, f"Here's the flow:\n\n{DIAGRAM}\n\nThat's it.")
    await live.finalize()

    text = channel.messages[0].content
    # The block is gone from the message, and what stands in its place names
    # the file the source went out as. (Its first line survives as the
    # summary's preview — that is render_code_squeeze's shape, and keeping it
    # is what lets context._ARTIFACTS strip this line back off when the bot
    # reads its own message as history.)
    assert "```mermaid" not in text
    assert "A[User] --> B[Bot]" not in text
    assert "`diagram-1.mmd`" in text
    # The prose around it is untouched.
    assert "Here's the flow:" in text and "That's it." in text
    # Both files ride along: the picture to look at, the source to edit.
    assert channel.filenames() == {"diagram-1.mmd", "diagram-1.png"}


async def test_a_short_diagram_is_squeezed_too():
    """Unlike a code block, which is only collapsed once it's too long to
    read comfortably. Four lines of mermaid are no more use to a reader than
    forty — the picture is the point either way."""
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, DIAGRAM)
    await live.finalize()

    assert len(DIAGRAM) < 1500  # well under the squeeze threshold
    assert "```mermaid" not in channel.messages[0].content
    assert "A[User] --> B[Bot]" not in channel.messages[0].content


async def test_the_source_survives_a_render_that_fails():
    """Nothing renders it, so nothing calls attach. The summary line still
    promises `diagram-1.mmd` and that file is still there — a diagram that
    won't draw must not also lose its source."""
    channel = _Channel()
    live = _live(channel)

    await live.feed(f"Diagram:\n\n{DIAGRAM}")
    live.take_diagrams()  # rendered nowhere, attached nothing
    await live.finalize()

    assert "`diagram-1.mmd`" in channel.messages[0].content
    assert channel.filenames() == {"diagram-1.mmd"}


async def test_the_picture_lands_beside_its_summary_line():
    """`near`, the whole reason it exists: nothing in the text mentions the
    picture, so without a hint it would default to the last page — which on a
    reply this long is not the page the diagram is on."""
    channel = _Channel()
    live = _live(channel)

    # A diagram early, then enough prose to push the reply onto a second page.
    await _render_into(live, f"{DIAGRAM}\n\n" + "word " * (CHUNK_LIMIT // 4))
    await live.finalize()

    assert len(channel.messages) > 1, "expected the reply to paginate"
    assert channel.filenames(0) == {"diagram-1.mmd", "diagram-1.png"}
    assert channel.filenames(-1) == set()


async def test_diagrams_are_numbered_apart_from_code_snippets():
    """Two files, two naming schemes, one reply. A `snippet-N` is text the
    reader may still want; a `diagram-N` is the source of a picture."""
    channel = _Channel()
    live = _live(channel)

    long_code = "```python\n" + "x = 1\n" * 400 + "```"
    await _render_into(live, f"{long_code}\n\n{DIAGRAM}")
    await live.finalize()

    assert channel.filenames(0) >= {"snippet-1.py"}
    assert "diagram-1.mmd" in set().union(*(channel.filenames(i) for i in range(len(channel.messages))))


async def test_taking_the_diagrams_twice_yields_them_once():
    """generation.py renders what it takes; a second caller must not be
    handed the same diagram to render and attach again."""
    channel = _Channel()
    live = _live(channel)

    await live.feed(DIAGRAM)
    assert len(live.take_diagrams()) == 1
    assert live.take_diagrams() == []


# ── Reading our own diagram back as history ───────────────────────────────────

def test_a_diagram_source_is_recovered_as_mermaid():
    match = _SNIPPET.match("diagram-1.mmd")
    assert match is not None
    assert _language_for(match.group(1)) == "mermaid"


@pytest.mark.parametrize("filename", ["diagram-1.png", "diagram-2.jpg"])
def test_the_rendered_picture_is_not_recovered_as_source(filename):
    """It matches the name shape, and recovering it would build a <CODE> blob
    out of an image — an empty one, since a picture has no text — leaving a
    hole exactly where the diagram's source used to be."""
    assert _SNIPPET.match(filename) is None


def test_a_code_snippet_still_recovers():
    """The rule this one was widened from, unbroken."""
    match = _SNIPPET.match("snippet-2.py")
    assert match is not None
    assert _language_for(match.group(1)) == "python"


# ── The renderer's own edges ──────────────────────────────────────────────────

@pytest.mark.parametrize(
    "data, expected",
    [(b"\x89PNG\r\n\x1a\n...", "diagram-1.png"), (b"\xff\xd8\xff\xe0...", "diagram-1.jpg")],
)
def test_the_picture_is_named_for_what_it_actually_is(data, expected):
    """mermaid.ink answers with a JPEG unless asked otherwise, and a picture
    named for a format it isn't is a picture Discord may decline to show."""
    assert image_name("diagram-1.mmd", data) == expected


async def test_an_empty_diagram_renders_nothing():
    """And never reaches the network to find that out."""
    assert await render_mermaid("   \n  ") is None
