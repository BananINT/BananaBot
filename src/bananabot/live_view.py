"""
live_view.py — the live Discord rendering of one streaming generation.

A LiveView owns the sequence of Discord messages ("pages") a single
generation writes into, and decides — once, at the moment a unit's final
shape becomes known — which page that unit lands in. Nothing is ever
re-split or re-rendered afterwards, so finalize only has to attach files
and append the footer.

The units are:

  - **plain text** — streams straight into the current page until it would
    pass CHUNK_LIMIT, then the overflow starts a new page. Never squeezed,
    never altered.
  - **a code block** — its fate is unknown while it's being written, so it
    is shown provisionally (raw, with a synthetic closing fence) but not
    committed. The moment its fate is known it is placed for good:
      * it crosses `squeeze_threshold` chars → it collapses to a one-line
        summary naming the `snippet-N.ext` it will be attached as, and the
        rest of the block streams progressively into that file's buffer.
      * it closes at or under the threshold → it stays raw.
    Either way, the thing being placed (summary line or whole raw block)
    goes at the end of the page that was open when the block started if it
    fits there, otherwise it starts a new page. A code block is never split
    across a page boundary.

Engine-agnostic: it only ever sees the model's own text plus the `animation`
signal. Nothing else is ever placed into a page — see the note on
generation.wrapped_on_update for why the harness no longer injects lines the
model didn't write.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Awaitable, Callable, NamedTuple

import discord

from bananabot.helpers import LANG_TO_EXT, render_code_squeeze
from bananabot.log import get_logger

log = get_logger(__name__)

# Discord's hard cap is 2000 characters; CHUNK_LIMIT is what a page is
# allowed to *commit*, leaving room for the trailing status line while
# streaming and for the footer at finalize.
CHUNK_LIMIT = 1900
HARD_LIMIT = 2000

# Discord's hard cap on attachments in one message. Past this the whole
# request is rejected — not just the extras — so _attach_files batches
# rather than trusting a page never accumulates more than this.
MAX_ATTACHMENTS_PER_MESSAGE = 10

# A squeezed block's summary keeps growing while the block does (its char
# and line counts climb), so its placement is decided with a little room to
# spare rather than against its length at the exact moment it squeezed.
_SUMMARY_GROWTH_MARGIN = 48

Sender = Callable[..., Awaitable[discord.Message]]


def is_mermaid(lang: str) -> bool:
    """Whether a fence's language tag says this block is a diagram.

    The tag and nothing else. A block that opens with `graph TD` under no tag
    at all is very likely mermaid too, and guessing at it was rejected on
    purpose: the cost of a false positive is a code block silently replaced by
    a broken-render summary line, which is worse than a diagram that stayed
    text.
    """
    return lang.strip().lower() == "mermaid"


class Diagram(NamedTuple):
    """One mermaid block, waiting to be rendered once the reply is written."""

    source_name: str  # diagram-N.mmd, as the message's summary line names it
    source: str


class _Attachment(NamedTuple):
    filename: str
    data: bytes
    # The filename the message text mentions, when it isn't this one's —
    # a rendered PNG rides to the page that names its `.mmd` source, since
    # nothing in the text mentions the picture.
    near: str = ""


@dataclass
class _Page:
    """One Discord message. `text` is content that has been placed for good;
    `displayed` is what Discord is currently showing (which may additionally
    carry the provisional tail and the status line)."""

    text: str = ""
    message: discord.Message | None = None
    displayed: str | None = None


class LiveView:
    def __init__(
        self,
        *,
        send_first: Sender,
        send_next: Sender,
        status_line: Callable[[], str],
        squeeze_threshold: int,
        header: str = "",
        opening_notice: str = "",
    ) -> None:
        self._send_first = send_first
        self._send_next = send_next
        self._status_line = status_line
        self._threshold = squeeze_threshold
        # What the very first message says at the moment it is *created* —
        # see _render. Empty means "no different from any other draw", which
        # is the old behaviour and what a caller with nothing to announce
        # should pass.
        self._opening_notice = opening_notice

        self._pages: list[_Page] = []
        if header:
            # Seeded as ordinary committed content, so it counts against the
            # first page's budget like anything else would.
            self._pages.append(_Page(text=f"{header.rstrip()}\n\n"))
        self._consumed = 0  # chars of the accumulated reply already ingested
        self._buf = ""  # held-back trailing backticks (possible partial fence)
        self._tail = ""  # plain text not yet committed to a page
        self._in_code = False
        self._code_body = ""  # everything after the opening fence
        self._squeezed = False
        self._code_file: io.StringIO | None = None
        self._code_filename = ""
        self._file_written = 0
        self._file_count = 0
        self._diagram_count = 0

        # In order. Bytes rather than text because these are no longer only
        # code snippets — a generated image arrives here too, and it has no
        # encoding to speak of.
        self._files: list[_Attachment] = []

        # Mermaid sources found while streaming, for the caller to render once
        # the reply is finished. Not rendered here: this class knows about
        # Discord messages and nothing else, and a render is a round trip to
        # a server that has no business being reached from the middle of a
        # stream.
        self._diagrams: list[Diagram] = []

    # ── Public API ────────────────────────────────────────────────────────

    @property
    def messages(self) -> list[discord.Message]:
        return [p.message for p in self._pages if p.message is not None]

    @property
    def started(self) -> bool:
        return any(p.message is not None for p in self._pages)

    def attach(self, filename: str, data: bytes, *, near: str = "") -> None:
        """Queue a file to go out with the finished reply.

        For content the harness produced rather than the model — a generated
        image, a rendered diagram. Nothing is sent until `finalize()`:
        attaching mid-stream would mean editing the same message again for
        every later token, and the reply is still growing.

        `near` is the filename the text *does* mention, for a file the text
        can't name itself: a rendered diagram belongs beside the summary line
        that stands where its source was, not on whichever page the reply
        happened to end on. Without it, and for a generated image where no
        line refers to anything, the file lands on the last page — which is
        where the reply ends up talking about it.
        """
        self._files.append(_Attachment(filename, data, near))

    def take_diagrams(self) -> list[Diagram]:
        """Hand over the mermaid blocks this reply wrote, and reset.

        Taken rather than read, so that a caller which renders them and calls
        `attach` can't be handed the same diagram twice.
        """
        diagrams, self._diagrams = self._diagrams, []
        return diagrams

    async def feed(self, full_reply: str) -> None:
        """Ingest the accumulated reply so far and refresh the live view."""
        new = full_reply[self._consumed:]
        self._consumed = len(full_reply)
        if new:
            await self._ingest(new)
        await self._render()

    async def animation(self) -> None:
        """Render the waiting animation — on its own if nothing has been
        written yet, otherwise trailing whatever is already on screen."""
        await self._render()

    async def mark_cancelled(self, marker: str = "🗑️ *Cancelled.*") -> None:
        """Mark the generation as cancelled at the end of what it managed to
        write. Everything already on screen is kept as-is — the marker is
        appended to the tail of the last message rather than replacing its
        content or costing a whole extra message."""
        await self.close()
        # A block that had already squeezed is showing an "attached as
        # snippet-N" mention; make good on it with whatever was written
        # before the cancellation rather than leaving the mention dangling.
        await self._attach_files()

        page = self._last()
        suffix = f"\n\n{marker}" if page.text else marker
        if len(page.text) + len(suffix) > HARD_LIMIT:
            page = self._new_page()
            page.text = marker
        else:
            page.text += suffix
        await self._flush(page)

    async def close(self) -> None:
        """Commit whatever is still in flight (an unterminated code block, or
        text that never overflowed) so every page holds its final content."""
        if self._in_code:
            await self._close_fence()
        self._commit_tail()
        for page in self._pages:
            if page.text or page.message is not None:
                await self._flush(page)

    async def finalize(
        self,
        *,
        footer: str = "",
        extra_blocks: list[str] | None = None,
    ) -> list[discord.Message]:
        """Close out the generation: append any inline blocks and the footer,
        then attach each snippet file to the page that mentions it. No page
        content is re-rendered — everything was already placed for good while
        streaming."""
        await self.close()

        for block in extra_blocks or []:
            await self._append_block(block)

        if footer:
            page = self._last()
            if page.text and len(page.text) + len(footer) > HARD_LIMIT - 20:
                page = self._new_page()
                page.text = footer.lstrip("\n")
            else:
                page.text += footer
            await self._flush(page)

        await self._attach_files()
        return self.messages

    # ── Ingestion ─────────────────────────────────────────────────────────

    async def _ingest(self, data: str) -> None:
        self._buf += data
        # A fence may be split across two streamed chunks — hold back a
        # trailing run of one or two backticks until we know what it is.
        hold = 0
        if self._buf.endswith("```"):
            hold = 0
        elif self._buf.endswith("``"):
            hold = 2
        elif self._buf.endswith("`"):
            hold = 1
        work = self._buf[: len(self._buf) - hold] if hold else self._buf
        self._buf = self._buf[len(work):]

        while work:
            idx = work.find("```")
            if idx == -1:
                await self._absorb(work)
                break
            await self._absorb(work[:idx])
            work = work[idx + 3:]
            if self._in_code:
                await self._close_fence()
            else:
                self._open_fence()

    async def _absorb(self, text: str) -> None:
        if not text:
            return
        if self._in_code:
            self._code_body += text
            await self._on_code_grew()
        else:
            self._tail += text
            await self._paginate_text()

    async def _paginate_text(self) -> None:
        """Plain text streams into the current page until it would pass
        CHUNK_LIMIT; the rest starts a new page."""
        while True:
            page = self._last()
            room = CHUNK_LIMIT - len(page.text)
            if len(self._tail) <= room:
                return
            if room <= 0:
                await self._flush(page)
                self._new_page()
                continue
            cut = self._tail.rfind("\n", 0, room)
            if cut <= 0:
                cut = room
            page.text += self._tail[:cut]
            self._tail = self._tail[cut:].lstrip("\n")
            await self._flush(page)
            self._new_page()

    # ── Code blocks ───────────────────────────────────────────────────────

    def _open_fence(self) -> None:
        # Nothing can be placed between here and the block's resolution, so
        # the text before the fence is final for this page.
        self._commit_tail()
        self._in_code = True
        self._code_body = ""
        self._squeezed = False
        self._code_file = None
        self._code_filename = ""
        self._file_written = 0

    async def _on_code_grew(self) -> None:
        lang, content = self._code_parts()
        if not self._squeezed:
            # A diagram squeezes at any size. The threshold asks "is this too
            # much text to put in a message?", which is the wrong question for
            # a block whose content is about to be replaced by a picture of
            # itself: four lines of mermaid are no more use to a reader than
            # forty.
            if not is_mermaid(lang) and len(content) <= self._threshold:
                return
            await self._begin_squeeze(lang, content)
        elif self._code_file is not None and len(content) > self._file_written:
            # Written straight through to the snippet file as it streams, so
            # the attachment is complete the moment the block closes.
            self._code_file.write(content[self._file_written:])
            self._file_written = len(content)

    async def _begin_squeeze(self, lang: str, content: str) -> None:
        """The block just crossed the threshold: name its file, place its
        summary line for good, and start streaming the block into the file."""
        self._squeezed = True
        if is_mermaid(lang):
            # Named apart from the snippets so a channel full of both can be
            # told apart at a glance, and so the rendered picture has an
            # obvious name of its own (Diagram.image_name).
            self._diagram_count += 1
            self._code_filename = f"diagram-{self._diagram_count}.mmd"
        else:
            self._file_count += 1
            ext = LANG_TO_EXT.get(lang.lower(), "txt")
            self._code_filename = f"snippet-{self._file_count}.{ext}"
        self._code_file = io.StringIO()
        self._code_file.write(content)
        self._file_written = len(content)

        page = self._last()
        line = self._squeeze_line()
        if page.text and len(page.text) + len(line) + _SUMMARY_GROWTH_MARGIN > CHUNK_LIMIT:
            # Doesn't fit where the block started — drop the provisional raw
            # rendering from that page and start the summary on a new one.
            await self._flush(page)
            self._new_page()

    async def _close_fence(self) -> None:
        lang, content = self._code_parts()
        page = self._last()

        if self._squeezed and self._code_file is not None:
            if len(content) > self._file_written:
                self._code_file.write(content[self._file_written:])
            source = self._code_file.getvalue()
            self._files.append(
                _Attachment(self._code_filename, source.encode("utf-8"))
            )
            if is_mermaid(lang):
                self._diagrams.append(Diagram(self._code_filename, source))
            # Placement was decided at squeeze time; the summary belongs to
            # whichever page was current then, which is still the last one.
            page.text += self._squeeze_line()
        else:
            block = f"```{lang}\n{content}```"
            if page.text and len(page.text) + len(block) > CHUNK_LIMIT:
                await self._flush(page)
                page = self._new_page()
                page.text = block
            else:
                page.text += block

        self._in_code = False
        self._code_body = ""
        self._squeezed = False
        self._code_file = None
        self._code_filename = ""
        self._file_written = 0

    def _code_parts(self) -> tuple[str, str]:
        body = self._code_body
        nl = body.find("\n")
        if nl == -1:
            return body.strip(), ""
        return body[:nl].strip(), body[nl + 1:]

    def _squeeze_line(self) -> str:
        lang, content = self._code_parts()
        line = render_code_squeeze(lang, content)
        if self._code_filename:
            line += f" — attached as `{self._code_filename}`"
        return line

    # ── Rendering ─────────────────────────────────────────────────────────

    def _tail_render(self) -> str:
        """The provisional rendering of whatever unit is still in flight."""
        if not self._in_code:
            return self._tail
        if self._squeezed:
            return self._squeeze_line()
        lang, content = self._code_parts()
        block = f"```{lang}\n{content}\n```"
        if len(self._last().text) + len(block) > CHUNK_LIMIT:
            # Too big for the page it started in; it'll get its own message
            # once it closes — showing a truncated half of it until then
            # would only be misleading.
            return ""
        return block

    async def _render(self) -> None:
        page = self._last()
        body = page.text + self._tail_render()

        # A Discord notification quotes a message as it was *created*: later
        # edits change the channel and never the notification, so whatever
        # goes out on the first send is what a person reads on their phone
        # and, often, the only version of this reply they ever read there.
        # A frame of the thinking animation — "✢ Ponder_i_ng.. 🐒" — is a poor
        # thing to be woken up by, and it is the frame, not the reply, that
        # gets quoted. So the first send says what is happening in words. The
        # animation takes over on the next draw, a second later, in the
        # channel where it can actually animate.
        #
        # Only the status line is substituted. The committed text goes out as
        # it stands, because the header is where a ping lives (reminders) and
        # a mention added by a later edit notifies nobody.
        first_send = not self.started and self._opening_notice
        status = self._opening_notice if first_send else self._status_line()
        # rstrip, so the one blank line between the reply and the status line
        # is one blank line: a header page already ends in a newline of its
        # own, which used to put four of them above the notice this send is
        # being read for.
        display = f"{body.rstrip()}\n\n{status}" if body.strip() else status
        if len(display) > HARD_LIMIT:
            display = body[:HARD_LIMIT]
        await self._show(page, display)

    async def _flush(self, page: _Page) -> None:
        """Write a page's final content — no status line, no provisional tail."""
        await self._show(page, page.text or "...")

    async def _show(self, page: _Page, content: str, files: list[discord.File] | None = None) -> None:
        if content == page.displayed and not files:
            return
        content = content[:HARD_LIMIT]
        if page.message is None:
            # The first message of a reply has to go out through the
            # interaction's original response; everything after it is a
            # followup. An empty leading page (nothing was ever committed to
            # it) never gets sent, so "first" means "first one actually sent".
            sender = self._send_next if self.started else self._send_first
            page.message = await sender(content, files)
        else:
            kwargs: dict = {"content": content}
            if files:
                # `attachments` defaults to a sentinel meaning "leave alone";
                # passing None/[] would clear whatever is already there.
                kwargs["attachments"] = files
            await page.message.edit(**kwargs)
        page.displayed = content

    # ── Pages ─────────────────────────────────────────────────────────────

    def _last(self) -> _Page:
        if not self._pages:
            self._pages.append(_Page())
        return self._pages[-1]

    def _new_page(self) -> _Page:
        page = _Page()
        self._pages.append(page)
        return page

    def _commit_tail(self) -> _Page:
        page = self._last()
        if self._tail:
            page.text += self._tail
            self._tail = ""
        return page

    async def _append_block(self, block: str) -> None:
        """Append a self-contained block (e.g. an inline tool-call trace) —
        at the end of the last page if it fits, otherwise on its own."""
        block = block.strip()
        if not block:
            return
        page = self._last()
        if page.text and len(page.text) + len(block) + 2 > CHUNK_LIMIT:
            await self._flush(page)
            page = self._new_page()
            page.text = block
        else:
            page.text += (f"\n\n{block}" if page.text else block)
        await self._flush(page)

    # ── Attachments ───────────────────────────────────────────────────────

    async def _attach_files(self) -> None:
        """Attach each snippet to the page whose text mentions it. If that
        page can't be edited to carry an attachment any more, fall back to
        the last message. Whatever doesn't fit even one message — Discord
        rejects the whole request past MAX_ATTACHMENTS_PER_MESSAGE, so a
        round with several image tool calls in it can't all land on one
        page — spills into extra plain messages, batched the same way."""
        if not self._files:
            return

        by_page: dict[int, list[_Attachment]] = {}
        for attachment in self._files:
            # `near` for a file the text can't name — a rendered diagram is
            # placed by the mention of the source it came from.
            marker = f"`{attachment.near or attachment.filename}`"
            target = next(
                (i for i, p in enumerate(self._pages) if marker in p.text),
                len(self._pages) - 1,
            )
            by_page.setdefault(target, []).append(attachment)

        def _build(pairs: list[_Attachment]) -> list[discord.File]:
            # A discord.File's buffer is consumed by the request it's sent
            # with, so each attempt needs freshly built objects.
            return [
                discord.File(io.BytesIO(a.data), filename=a.filename) for a in pairs
            ]

        overflow: list[_Attachment] = []
        for idx, pairs in by_page.items():
            page = self._pages[idx]
            batch = pairs[:MAX_ATTACHMENTS_PER_MESSAGE]
            overflow += pairs[MAX_ATTACHMENTS_PER_MESSAGE:]
            try:
                await self._show(page, page.text or "...", files=_build(batch))
                continue
            except Exception as exc:
                log.warning(
                    f"Could not attach {[a.filename for a in batch]} to its own "
                    f"message: {exc}"
                )

            last = self._last()
            try:
                await self._show(last, last.text or "...", files=_build(batch))
            except Exception as exc:
                log.warning(f"Could not attach snippet files to the last message either: {exc}")

        # Nothing in the reply names these specifically — there's no page
        # left to edit them onto — so each remaining batch goes out as its
        # own attachment-only follow-up.
        for start in range(0, len(overflow), MAX_ATTACHMENTS_PER_MESSAGE):
            batch = overflow[start : start + MAX_ATTACHMENTS_PER_MESSAGE]
            try:
                page = self._new_page()
                page.message = await self._send_next("", files=_build(batch))
                page.displayed = ""
            except Exception as exc:
                log.warning(
                    f"Could not send overflow attachments {[a.filename for a in batch]}: {exc}"
                )
