"""
Tests for the blocks that become pictures — a ```mermaid diagram, a `$$…$$`
formula — on their way into a Discord message.

The rendering itself is one HTTP call to somebody else's server and is stubbed
throughout — what needs pinning down is everything around it, because all of
it fails quietly:

  - the source block is *replaced*, so if the picture doesn't arrive the
    reader is left with a summary line and nothing to read;
  - the picture has to land on the page whose text mentions its source, which
    for a reply long enough to paginate is not the last page, and it has to be
    the *last* thing on that page or it hangs below the text that follows it;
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

from bananabot.context import _SNIPPET, _language_for, clean_bot_message  # noqa: E402
from bananabot.diagrams import image_name, render_mermaid  # noqa: E402
from bananabot.helpers import render_math_squeeze  # noqa: E402
from bananabot.latex import render_latex  # noqa: E402
from bananabot.live_view import CHUNK_LIMIT, LiveView, render_kind  # noqa: E402

DIAGRAM = "```mermaid\ngraph TD\n  A[User] --> B[Bot]\n```"
FORMULA = "$$E = mc^2$$"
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
    """Stream a reply, then render its blocks the way generation.py does."""
    await live.feed(reply)
    await live.close()
    for block in live.take_renders():
        live.attach(image_name(block.source_name, PNG), PNG, near=block.source_name)


def _all_filenames(channel: _Channel) -> set[str]:
    return set().union(*(channel.filenames(i) for i in range(len(channel.messages))))


def _all_text(channel: _Channel) -> str:
    return "\n".join(m.content for m in channel.messages)


# ── Detection ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "lang, expected",
    [("mermaid", "mermaid"), ("Mermaid", "mermaid"), (" mermaid ", "mermaid"),
     ("math", "math"), ("python", ""), ("", ""), ("mermaidjs", "")],
)
def test_only_a_known_tag_counts(lang, expected):
    assert render_kind(lang) == expected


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
    # The prose before it is untouched; what follows moved to the next message
    # so the picture isn't pushed below it — see _take_split.
    assert "Here's the flow:" in text
    assert "That's it." in channel.messages[1].content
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
    live.take_renders()  # rendered nowhere, attached nothing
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
    assert "diagram-1.mmd" in _all_filenames(channel)


# ── Where the picture ends up ─────────────────────────────────────────────────

async def test_a_block_ends_its_message_so_the_picture_stays_put():
    """Discord hangs an attachment under the whole message. A diagram written
    halfway down a reply would otherwise show up below the paragraphs that came
    after it, which is the wrong place — so the message ends at the diagram."""
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, f"Before.\n\n{DIAGRAM}\n\nAfter.")
    await live.finalize()

    assert len(channel.messages) == 2
    assert channel.messages[0].content.startswith("Before.")
    assert channel.filenames(0) == {"diagram-1.mmd", "diagram-1.png"}
    # Nothing after the diagram is left sitting above its picture.
    assert "After." not in channel.messages[0].content
    assert channel.messages[1].content.strip() == "After."


async def test_a_reply_ending_on_its_diagram_gains_no_extra_message():
    """The split is lazy for this reason: taken eagerly when the block closed,
    a reply with nothing after it would trail a message holding only a
    footer."""
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, f"Here:\n\n{DIAGRAM}")
    await live.finalize(footer="\n-# footer")

    assert len(channel.messages) == 1
    assert channel.filenames(0) == {"diagram-1.mmd", "diagram-1.png"}


async def test_two_diagrams_get_a_message_each():
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, f"{DIAGRAM}\n\n{DIAGRAM}")
    await live.finalize()

    assert channel.filenames(0) == {"diagram-1.mmd", "diagram-1.png"}
    assert channel.filenames(1) == {"diagram-2.mmd", "diagram-2.png"}


# ── $$…$$ ─────────────────────────────────────────────────────────────────────

async def test_a_formula_becomes_a_picture():
    """Discord renders no maths at all, so the dollar signs must not survive
    into the message — they'd reach the channel as literal text."""
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, f"The famous one:\n\n{FORMULA}\n\nNeat.")
    await live.finalize()

    text = channel.messages[0].content
    # The delimiters are gone — Discord would have shown them literally. The
    # formula itself stays as the summary's preview, which is all a reader
    # gets if the render fails.
    assert "$$" not in text
    assert "`formula-1.tex`" in text
    assert channel.filenames(0) == {"formula-1.tex", "formula-1.png"}


async def test_a_formula_is_handed_over_as_latex():
    """kind is what generation.py dispatches on — a formula sent to
    render_mermaid draws nothing."""
    channel = _Channel()
    live = _live(channel)

    await live.feed(f"{DIAGRAM}\n\n{FORMULA}")
    await live.close()
    kinds = [(b.kind, b.source.strip()) for b in live.take_renders()]

    assert kinds[1] == ("math", "E = mc^2")
    assert kinds[0][0] == "mermaid"


async def test_dollars_inside_a_code_block_are_just_text():
    """Only the delimiter that opened a block closes it, so a shell prompt
    doesn't open a formula that swallows the rest of the reply."""
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, "```bash\necho $$ and $HOME\n```\n\nDone.")
    await live.finalize()

    assert live.take_renders() == []
    assert "Done." in _all_text(channel)
    assert not any(n.startswith("formula") for n in _all_filenames(channel))


async def test_a_formula_split_across_chunks_still_closes():
    """`$` is held back between chunks the way a backtick is — a delimiter
    arriving in two pieces must not read as one dollar of prose."""
    channel = _Channel()
    live = _live(channel)

    reply = "Math: $$a^2 + b^2$$ done."
    for i in range(1, len(reply) + 1):
        await live.feed(reply[:i])
    await live.close()

    assert [b.kind for b in live.take_renders()] == ["math"]


async def test_an_empty_formula_leaves_no_trace():
    channel = _Channel()
    live = _live(channel)

    await _render_into(live, "Nothing here: $$$$ see?")
    await live.finalize()

    assert live.take_renders() == []
    assert "$" not in _all_text(channel)
    assert _all_filenames(channel) == set()


async def test_taking_the_diagrams_twice_yields_them_once():
    """generation.py renders what it takes; a second caller must not be
    handed the same diagram to render and attach again."""
    channel = _Channel()
    live = _live(channel)

    await live.feed(DIAGRAM)
    assert len(live.take_renders()) == 1
    assert live.take_renders() == []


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


def test_a_formula_source_is_recovered_as_math():
    match = _SNIPPET.match("formula-1.tex")
    assert match is not None
    assert _language_for(match.group(1)) == "math"


def test_the_math_summary_line_is_stripped_from_history():
    """Left in, the model reads its own summary back as prose it wrote and
    writes another one next turn — instead of the formula."""
    line = render_math_squeeze("E = mc^2") + " — attached as `formula-1.tex`"
    assert clean_bot_message(f"Look:\n{line}\nNeat.") == "Look:\nNeat."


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


async def test_an_empty_formula_renders_nothing():
    assert await render_latex("   \n  ") is None
