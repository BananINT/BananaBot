# Generation flow — intended behavior

## Where this lives

Implemented. The engine-agnostic orchestration this document describes
used to sit inside `lms.py`, alongside a thin API wrapper's worth of
work; it now lives in two modules:

- `generation.py` — request queuing, the `ActiveOp` registry,
  `run_managed_request`'s lifecycle, finalize, cancellation.
- `context.py` — what the model is *shown*: assembling a conversation
  from a channel, the `<tag>` markup every injected block uses, and the
  token budget that keeps it inside the window.
- `live_view.py` — the `LiveView`: everything about what the reply
  *looks like* while it streams (pagination, squeezing placement,
  snippet files, tool call summaries).

`lms.py` is gone. Each backend is now one `InferenceEngine` subclass in
its own module, over the abstract base class in `engines.py`:

- `openai_engine.py` — the generic OpenAI-compatible REST backend. Assumes
  nothing beyond the spec, and drops any optional field a server rejects
  (see its degrade ladder).
- `unsloth_engine.py` — `UnslothEngine(OpenAIEngine)`. Same wire format, so
  it inherits the whole streaming/tool path; what it overrides is what
  Unsloth has and the spec doesn't. Unsloth mounts one router at both
  `/api/inference` and `/v1`, so `POST /v1/load`, `POST /v1/unload` and
  `GET /v1/status` are real endpoints, and `POST /api/inference/cancel`
  stops a run by the `cancel_id` sent with the request.
- `lmstudio_engine.py` — the native LM Studio SDK.

The base class owns everything the backends do identically: accumulating
reply vs. reasoning text, throttling live updates, ordering the tool
trace, detecting a stalled stream, and reporting token counts. Provider
requests run once; errors are reported without replaying the generation or
its tools. A subclass implements only `_generate()`, which pumps its own SDK into the shared
`StreamAccumulator`.

Model positions — chat, image, embedding, transcription, speech — are
*targets* (`model_targets.py`). Each is bound to a provider and a model, and
that binding, persisted under `model_targets` in data/config.json, is the one
source of truth: `/admin load`, the admin panel and resolve-on-demand all
change it through `targets`, which writes the `config.*` endpoint mirrors
and swaps the chat engine. Each target gets a backend built on its own
provider's endpoint (`model_backends.py`), which is what lets images sit on a
different server — and a different engine family — from chat.

Capability differences are asked of the engine rather than branched on by
engine name. `list_loaded_models()` is the current example: it is the one
question model selection asks, and every engine can answer it, but they
mean different things by it. LM Studio and Unsloth report what is actually
in VRAM; a generic OpenAI-compatible server and Anthropic have no such
notion, so they report everything they serve — which is the honest answer
there, and the reason `resolve_model` needs no per-backend branching.

There used to be a `default_model()` beside it, letting an engine nominate
something to answer with before any admin had loaded anything. It was
removed: nominating a model the backend hadn't been asked to serve meant
LM Studio and Unsloth quietly loading one on the first request.

(Historical note: the modules were previously named `lms_engine.py` and
`openai_client.py`, and `engines.py` held a `Protocol` plus both concrete
classes. The sections below that predate the split still use the old
names.)

## Scope

The plain-text default reply path (`run_managed_request` → `LiveView`),
used by `/ask`, `@mention`, and DMs. The thinking-indicator rules also
apply to `/tldr`, `/translate`, and the 🍌/📝 reactions, which render it
through their own embed-based `on_update` callbacks.

## States

Every live update carries a `state`: `"animation"` (currently named
`"thinking"` in code — see rename note below), `"acting"`, or the
implicit `"writing"`. This is a plain internal Python argument — the
third positional parameter to `on_update(text, model_id, state)` —
passed only between our own functions (engine → `wrapped_on_update` →
`default_on_update`/cog callback). Discord never sees it; Discord only
ever receives a content string via a plain message edit. It's not a
formal state machine, just a flag saying what to render instead of the
normal reply body:

- **animation** — the model is emitting a separated reasoning channel,
  and we have nothing else worth showing yet, so the thinking indicator
  (see below) is all there is to render. This is just a waiting
  animation; it is not the reasoning content itself, which is never
  rendered live. The indicator is *not* exclusive to this state — it
  trails the reply text in the writing state too. What the state
  actually selects is the edit cadence and whether there's a body above
  it.
- **tool_call** — removed. It fired once per round, after that round's
  stream closed and before the collected tool call(s) ran, and rendered a
  summary line into the reply. See "Tool calls" below for why there is no
  longer any live signal there.
- **writing** — normal reply content. See "Code-block squeezing" and
  "Pagination" below.

Both engines throttle writing updates to 1.5s apart, and draw the animation
once per frame of a shared grid rather than on an interval of their own —
see "Cadence" below.

### Renames

Done. The state value `"thinking"` became `"animation"` and `"acting"`
became `"tool_call"`, everywhere they're set or compared — the latter has
since been removed entirely (see "Tool calls" below). The unrelated
"thinking" naming that refers to actual reasoning content —
`tool_events` entries typed `"thinking"`, the thread trace in
`helpers.py`, `THINKING_ACTS`/`THINKING_WORDS`/`thinking_status()` — is
correctly named and was left alone.

## Thinking indicator

- One `THINKING_ACTS` entry is picked at random **once per generation**
  (`pick_thinking_act()`) and held fixed for the entire generation — the
  animation must never switch acts mid-generation.
- Within that fixed act, the frame cycles every `FRAME_SECONDS` (0.5s).
- The word (from `THINKING_WORDS`) cycles every `WORD_SECONDS` (3.0s),
  independently of which act is showing. The frame is the moving part
  and the word is the caption under it, so the word is always the slower
  of the two — six frames to a word.
- The indicator is rendered in **both** states, not only while waiting:
  `_render()` appends it under whatever is on screen, and only the final
  `_flush()` drops it. It is on screen for the whole generation and gone
  the moment the reply is final.

### Cadence

The animation must always be moving, and a Discord edit is the only way
to move it. Message edits are rate-limited per channel, so the budget is
shared with the edits carrying the reply text itself — and the reply is
what the user is actually reading. Hence the split:

- **Nothing else is streaming** (reasoning phase, tool round, stalled
  stream): the animation owns the whole budget and runs at the frame
  rate, which is the only cadence at which an act plays as one thing
  moving rather than one arbitrary glyph per edit.
- **Text is streaming**: edits are already going out every 1.5s to carry
  it, and the indicator rides along on them. It never adds edits of its
  own here, so a fast animation can't push the answer behind a rate
  limit.

The animation half of that is a *grid*, not an interval, and the
difference is the whole reason frames used to be dropped. Both drivers —
`StreamAccumulator.push()` and the ticker below — decide whether to draw
by asking `helpers.frame_index()` which frame it is, and every moving
part of the line (glow included) is a function of that same index. So:

- Two draws inside one frame render the identical string, and the second
  one costs nothing — `LiveView._show` drops an edit that matches what is
  displayed. While the glow was positioned by the raw clock, the line was
  never twice the same and that check could never fire.
- Neither driver can drift. Measuring "one frame" from the last edit adds
  that edit's round trip to every period, so the phase slips a little
  each time until a whole frame falls between two draws — the act jumping
  two glyphs, which is the skip the eye catches.

### The ticker

Live updates are *pulled* by the engine as fragments arrive, so anything
that produces no fragments — a tool round, the gap between rounds, a
stream that has gone away — would otherwise leave the indicator frozen
mid-act, indistinguishable from a dead request. `_keep_animating()` in
`generation.py` covers exactly those gaps: it re-emits the last update on
the frame clock, and stands down whenever the live view changed within
the last two writing intervals (one missed edit is the stream being
between pushes; two is the stream being quiet).

- It sleeps to the next frame **boundary** (`seconds_to_next_frame()`),
  not for a flat frame's length, so a slow edit is absorbed by the next
  sleep instead of accumulating into a skipped frame. And it stands down
  if the frame it woke into has already been drawn by the engine.

- It starts on the **first** live update, not at the top of the request.
  Nothing is on screen before that — the engine gates its first push on
  the generation having produced something (`push()` returns early on
  empty text) — and ticking against a message that doesn't exist yet
  would send one early. A model with a slow first token therefore still
  shows nothing but the typing indicator until it produces something,
  which is deliberate and unchanged.
- It is cancelled on **every** exit — done, cancelled, failed
  (`_stop_animating()`). Each of those paths writes final content, and a
  tick landing afterwards would put a live status line back on top of it.
- Cog callbacks (tldr/translate/reactions) go through the same
  `wrapped_on_update`, so they are ticked too and their embeds animate on
  the same clock.

### Stalling

Looking alive whether or not anything is happening is the point while a
tool runs; it becomes a lie once that is all the indicator can honestly
claim. After `STALL_AFTER` (30s) with no *change* to what's on screen —
ticks don't count, only real content does — the line appends
`*(still going — 47s)*` and counts up. The act keeps playing underneath:
a stalled generation should not look like a dead one.

A tool round that runs long counts as a stall. We know work is happening
there and the user doesn't, but they can't tell that apart from a hang
either, so 30s of silence gets acknowledged regardless of cause.

Cogs that build their own status line (`tldr`, `translate`) call
`thinking_status(act)` without the second argument and so never show the
counter — they animate, they just don't degrade. Threading it through
would mean tracking last-content time in each cog; not done.

## Code-block squeezing (live, "writing" state)

Applies **only** to fenced code blocks. Plain text is always shown raw,
live, and unmodified — paragraphs are never squeezed.

For each code block in the accumulated reply so far:

- **Closed, ≤ `SQUEEZE_CODE_CHARS` (1500) chars** → shown exactly as
  generated, real fence untouched.
- **Still open (unterminated fence), ≤ `SQUEEZE_CODE_CHARS` chars** → shown raw, but with
  a synthetic closing fence appended for display, so it always renders as
  valid markdown while it's still being written.
- **Over `SQUEEZE_CODE_CHARS` chars, open or closed** → collapsed to one line:
  `💻 \`{lang}\` — {snippet}… *({chars} chars, {lines} lines)*`.

At most one code block can be "open" at a time, and it's always the most
recently started one.

## Tool calls (not live)

Nothing is shown while a tool runs. There used to be a one-line
`🔧 \`tool(args)\` — *running…*` summary placed like a squeezed code block;
it was removed because the line became part of the reply, and the reply is
read back as context the next time the channel is used as history. The model
could not distinguish that line from its own prose and began writing tool
calls as plain text — producing no call, then stalling until the idle
timeout. See `generation.wrapped_on_update`.

The gap is covered by the typing indicator, which `run_managed_request`
starts for every message-triggered request. Calls are still recorded via
`StreamAccumulator.record_calls` and shown afterwards: in the reasoning
thread, or as an inline block carrying calls *and* results when a thread
isn't possible and `show_tools` was set.

Anything the harness writes into a reply has to be stripped by
`context.clean_bot_message` before that reply re-enters the model's context.
That covers the footer, squeeze lines, cut-short and cancellation markers,
and the inline tool-event block.

It also covers a `BananaBot:` opener the model wrote for itself. Assembly adds
our name to our own turns, so one left in the message text gets prefixed again
on the next read (`BananaBot: BananaBot: …`) and the model copies the doubling
— the same feedback loop as the removed tool-call line, one turn slower.

## Pagination (live, "writing" state)

- The bot edits a single Discord message live as content streams in.
- Plain text (no code block in play) streams into the current message
  until it exceeds 1900 characters (`CHUNK_LIMIT`) — that's what
  triggers a new message with a `"..."` placeholder, same as always.
- A code block's placement is decided once, the moment its fate becomes
  known, and never revisited:
  - **It crosses `SQUEEZE_CODE_CHARS` (becomes a squeeze)** — the one-line squeeze
    summary (preview + "attached as `snippet-N.ext`") is the thing being
    placed. If it fits at the end of the message that was open when the
    block started (that message's length + the summary ≤ 1900), it goes
    there. Otherwise it's the first thing of a new message.
    - From that point on, the block's remaining streamed content is
      written progressively straight into the snippet file — the
      attachment is already fully built by the time the block closes,
      no separate extraction pass needed later.
    - The filename (`snippet-N.ext`) is assigned as soon as the block is
      decided to be a squeeze, and the live summary mentions it from
      then on — the filename mention isn't something that only appears
      at finalize.
  - **It closes at ≤ `SQUEEZE_CODE_CHARS` chars (stays raw)** — once closed, if the whole
    block fits in the message that was open when it started (that
    message's length + the full block ≤ 1900), it's appended there as
    real fenced text. Otherwise it's the first thing of a new message.
- A code block is never split across a message boundary. Because
  placement reflects the block's real, final size (squeeze summary or
  full raw block) rather than a provisional guess, nothing committed
  needs to be re-locked or re-split later during streaming.

## Finalize (generation complete)

- No full rewrite of message content — each message was already written
  accounting for the space actually available to it as generation
  proceeded.
- No separate pass to re-render code blocks — squeezed/raw rendering
  happened in place as each block resolved live.
- No change to tool call summary messages either — they stay exactly as
  shown live. The only tool-call-related addition at finalize is the
  thread containing the full tool calls and responses, if that option
  has been toggled on (see the footer bullet below).
- File attachment: same squeeze summary + filename mention used live.
  Attaching the file to whichever message holds its marker is preferred;
  if that message can't be edited to add an attachment at this point,
  fall back to attaching it to the last message instead.
- A footer (capability badges, model, token count, tokens/sec) is
  appended. If tool calls/reasoning trace are enabled and there's a
  guild, they go to a thread instead of inline; otherwise a `show_tools`
  request falls back to inline display.

## Cancellation (`/ftg`)

- Cancelling mid-generation marks the **end of the last live message**
  with a "Cancelled" notice, appended to whatever it had written. It
  costs no extra message and never replaces content already on screen.
  (Superseded the earlier "append a new message" rule — a public extra
  message was too noisy.)
- Paths with no live message of their own (`/tldr`, `/translate`) get an
  **ephemeral** notice instead: only the requester needs to see it.
- Must DM the requester (and the aborter, if different) — regardless of
  which inference engine or which live-message-tracking shape was active.
- Must work whether the cancellation raises a real
  `asyncio.CancelledError` (engines/paths with no cancellable stream
  handle) or an engine-specific abort exception (paths with one).
- Deregistering must be identity-checked: the cancelled request releases
  the channel lock while its own teardown is still awaiting, so the next
  queued request can register itself before the first one's `finally`
  runs. Popping `active_ops[channel_id]` blindly there deregisters *that*
  request instead, and `/ftg` then reports "no ongoing operation" for a
  request that is very much running.

## Timeout

- One clock, measuring **silence rather than total time**:
  `STREAM_IDLE_TIMEOUT_SECONDS` (default 60). It applies to opening the
  request and to every chunk of every round's stream. A generation that
  keeps producing tokens runs as long as it needs — there is deliberately
  no cap on total generation time. A generation that has gone quiet is
  abandoned promptly, because it holds its channel's lock (and a slot of
  `MAX_PARALLEL_REQUESTS`) until it lets go.
- Applies to both engines. LM Studio's `respond_stream` has to be
  iterated by hand for this: a deadline checked inside an `async for`
  body can only fire once the model resumes, which is exactly when it
  isn't needed.
- On timeout the request must be actively cancelled with the provider —
  not just have its local stream object closed (or left for GC). For
  OpenAI-compatible chat completions there is no cancel endpoint, so
  closing the HTTP response *is* the cancel signal; the close is shielded
  so it still happens when the surrounding task is being cancelled.

---

## Instructions for the implementing AI

1. Rename the `state` value `"thinking"` to `"animation"` everywhere it
   means "render the waiting animation" — `openai_client.py`,
   `lms_engine.py`, `lms.py`'s `default_on_update`, and the duplicated
   `state == "thinking"` checks in `cogs/reactions.py`,
   `cogs/translate.py`, and `cogs/tldr.py`. Do NOT rename the unrelated
   "thinking" naming that refers to actual reasoning content:
   `tool_events` entries typed `"thinking"`, `THINKING_ACTS`,
   `THINKING_WORDS`, and `thinking_status()` all stay as-is.

2. Rename the `state` value `"acting"` to `"tool_call"` everywhere it's
   set or compared — `openai_client.py`, `lms_engine.py`, `lms.py`, and
   the same three cogs.

3. Move the generation-flow orchestration (pagination, squeezing
   placement, tool call summary, finalize, cancellation handling —
   everything this document describes except the raw API call) out of
   `lms.py` into its own module. `lms.py` should end up as a thin
   LM-Studio API wrapper, the same shape as `openai_client.py` is for
   OpenAI-compatible endpoints. Update the three cogs' imports
   accordingly.

4. ~~Implement the tool call summary: on `"tool_call"`, render a one-line
   summary naming the tool and its arguments, placed using the same
   rule as a squeezed code block.~~ **Done, then reverted.** Any line the
   harness writes into a reply comes back as model-authored context on the
   next request; this one taught the model to fake tool calls in text. See
   "Tool calls" above.

5. Rewrite the pagination logic per the "Pagination" section: a code
   block's message placement is decided once, at the moment its fate
   (squeeze vs. stays-raw) becomes known, by checking whether it fits
   in the message that was already open when the block started;
   otherwise it starts a new message. It is never split across a
   message boundary and never re-locked/re-split afterward. The
   snippet file for a squeezed block is built progressively as its
   content streams in, with the filename assigned and mentioned live
   from the moment the squeeze decision is made — not reconstructed at
   finalize.

6. Simplify finalize accordingly: no full-content rewrite of messages,
   no re-rendering of code blocks or tool call summaries (they're
   already in their final form from steps 4-5) — only the
   file-attachment step (falling back to the last message if the
   original target message can't be edited to add an attachment), the
   tool-call-trace thread (if toggled on), and the footer append
   remain.

7. Fix cancellation so the "Cancelled" notice is appended as a new
   message at the end of the generation, never overwriting the last
   live message.

8. Simplify the timeout to a single overall generation-budget clock
   (`RESPONSE_TIMEOUT_MINUTES`, default 10) rather than separate
   request-creation/read-loop budgets, and make timeout actually cancel
   the in-flight request with the provider (not just close/GC the
   local stream object), so a timed-out generation doesn't keep
   running server-side.

9. Check `.env` for `RESPONSE_TIMEOUT_MINUTES` and set it to 10 if it's
   currently something else.

10. Report what you changed and why, file by file. If any part of this
    document is ambiguous or you had to make a judgment call, say so
    explicitly rather than silently picking an interpretation.

## Judgment calls made while implementing the above

- **Module layout (step 3).** `lms.py` couldn't "shrink down to the
  LM-Studio wrapper" because that wrapper already existed as
  `lms_engine.py`, and what was left in `lms.py` after the orchestration
  moved out (the request queue, `ActiveOp`, `ChatMessage`, `pick_model`)
  isn't LM-Studio-specific either. Resolved by deleting `lms.py`: the
  orchestration went to `generation.py`, the live rendering to
  `live_view.py`, and each backend kept exactly one wrapper. `LmsMessage`
  → `ChatMessage` and `LmsRequestManager` → `RequestManager` followed,
  since nothing about them is LM Studio's.
- **Inline tool results at finalize.** "Finalize adds nothing but the
  attachment, thread and footer" would have dropped tool *results*
  entirely for a `show_tools` request with no guild to put a thread in.
  The live one-line summaries stay untouched as specified; the inline
  result trace is appended after the reply as its own block instead of
  being prefixed to it as before.
- **Provider-side cancellation on timeout (step 8).** OpenAI-compatible
  chat completions have no cancel endpoint — closing the HTTP response
  *is* the cancel signal, and local backends stop generating when the
  client disconnects. The fix was therefore to make that close reliable
  (shielded, so it survives the task cancellation that /ftg raises)
  rather than to call some cancel API that doesn't exist.
- **"Written progressively into the snippet file."** The snippet is
  accumulated in an in-memory buffer as the block streams, not a file on
  disk — same effect (the attachment is complete the moment the block
  closes, no extraction pass at finalize) without temp-file cleanup.
- **Provisional rendering of an undecided code block.** While a block is
  open and still under the threshold its fate is unknown, so it's shown
  raw-with-synthetic-fence but not committed. If it wouldn't fit in the
  page it started in, nothing is shown for it until it resolves — better
  than displaying half a block that's about to move to another message.
