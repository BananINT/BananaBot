# Plan: reply details, `!` commands and skills

Three parts, one operator. The chat stays compact, details open on demand, and
`!name` works wherever slash commands, menus and reactions don't.

## 1. Reply details

| Layer | Holds |
|---|---|
| Footer | one line: badges, model, tools, tokens |
| Details card | every number and setting of the generation, never content |
| Trace thread | reasoning, tool arguments and results (unchanged) |

Footer: `💭 gemma-4-E4B • 🍌 BananaBot Default • 🧰 WebSearch ×3, Bash +1 • 838 tok (💭 610)`

- Tools in order of first use, repeats as `×N`, at most three names, then `+N`
  for the other distinct tools. `(N failed)` only when calls failed.
- `🧰` only when a tool was called; thinking and commentary don't count.
- `~` marks a number we estimated instead of one the backend reported.
- The persona follows the model, the default one too. Speed and time are in the card.

Collected per reply: model asked for and model that answered, backend, persona,
input / cached / thinking / output tokens, queue wait, time to first token,
generation time, time and failure of each tool, rounds, context limit and
messages dropped to fit it, temperature sent, thinking switch, stop reason.

- Speed is output tokens (thinking included) over generation time, without
  queueing or tools.
- A value the backend didn't give is left out, never shown as 0.
- Stored in `messages.db`, table `reply_details`, one row per sent message,
  under the same retention in days as messages. Metadata only.

## 2. Interactions that need a text fallback

`!name` is the fallback on a platform without slash commands, menus or
reactions (Instagram today). Discord keeps its native form.

| Interaction on Discord | Text form | Decision |
|---|---|---|
| Message menu: Reply details (new) | `!info`, or `ℹ️` alone | build |
| `/tldr` | `!tldr [count]` | build |
| `/translate` | `!translate <language> <text>` | build |
| `/reminders list`, `cancel` | `!reminders [id to cancel]` | build |
| 🍌 reaction | `!roast [text]` | build |
| 📝 reaction | `!summary [text]` | build |
| `/help`, `/ftg` | `!help`, `!ftg` | exists |
| ✅ / ❌ approval | `yes` / `no` | exists |
| `/ask` | send a message | exists; its options have no text form |
| `/knowledge`, `/workspace` | ask the bot, or use the dashboard | covered by tools |
| `/admin` | dashboard | covered |
| `/speak`, `/meme`, `/automeme` | none | platform can't send files |
| `/voice`, polls, `/dossier`, threads, 🗑️ | none | platform has no such feature |

`!info` is about the bot's latest reply: Instagram doesn't tell us which message
someone is answering. `!roast` and `!summary` without text use the message before.

A command, and its answer, stay out of the model's history.

## 3. Skills

A skill is a name, a description and instructions, written by the admin.

- **Dashboard**: a Skills card on the Tools page, beside tools and MCP: add,
  edit, delete, switch on and off.
- **Storage**: key `skills` in `data/config.json`.
- **Called by a person**: `!name anything else`, on every platform, without a
  mention. Built-in commands win, and the dashboard refuses their names.
- **Called by the model**: the `Skill` tool returns the instructions. The names
  and descriptions of enabled skills are listed with the tools, and neither the
  list nor the tool is there when no skill is enabled.
- `!help` and `/help` list the enabled skills.

A skill is text: it gives no access the bot doesn't already have. Approvals,
permissions and limits apply as usual.

## Order

1. Metadata, storage and footer; skills. Separate files, in parallel.
2. Details card, menu and text commands, on top of both.
3. Review, full test run, push.
