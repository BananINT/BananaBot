# Contributing

The code is laid out so that a reader, usually an AI agent, can learn how a part works from its contract and open an implementation only when the task is about that implementation.

## Where to look

1. Read the contract in `src/bananabot/interfaces/`. It has every type, method and guarantee that callers may rely on.
2. Open the package that implements it only to change or debug that behaviour.

| Folder in `src/bananabot/` | Holds |
|---|---|
| `interfaces/` | Contracts: abstract classes, protocols, and the data types they exchange. No behaviour. |
| `engines/` | Inference engines, one file per API |
| `models/` | Model catalogs, bindings and providers |
| `pipeline/` | From an incoming message to a finished reply: context, generation, delivery |
| `rendering/` | Turning model output into text and images: tables, LaTeX, diagrams, formatting |
| `tools/` | The tools offered to the model, one file per family. Those that only make sense on Discord are in `platform/discord/tools/`. |
| `tool_runtime/` | Choosing, checking and running tool calls |
| `mcp_servers/` | Connecting to MCP servers and wrapping their tools |
| `workers/` | Clients for the worker containers in `docker/` |
| `network/` | URL safety, proxies and remote file listings |
| `audio/` | Decoding, transcription and speech |
| `knowledge/` | Memory, skills and personas |
| `reminders/` | Reminder storage and scheduling |
| `access/` | Who may do what: the admin account, approvals, rate limits |
| `settings/` | Persisted configuration and its defaults |
| `commands/` | `!` commands, for any platform |
| `platform/` | What platforms share, then one subpackage per platform |
| `admin/` | The web admin page and its command line |

Only entry points and `log.py` sit directly in `src/bananabot/`.

## Rules

1. **Shared parts have a contract.** If something has several implementations, or callers shouldn't care which one they get, define an abstract class or a `Protocol` for it. Use an abstract class when implementations are ours and inherit from it, and a `Protocol` for an optional ability or an object we don't own.
2. **Contracts live in `interfaces/`, apart from the code.** A file there imports only the standard library and other files of `interfaces/`. Signatures are fully typed: a method that takes `Any` tells the reader nothing.
3. **Depend on the contract.** Shared code names the interface, never an implementation. No `getattr`/`hasattr` probing of our own objects, and no `if name == "..."` to pick behaviour: declare the ability in `interfaces/` and check it with `isinstance`, or override a method.
4. **One implementation per file**, in the package for its area. Platform SDKs stay out of shared code: anything that needs `discord` goes in `platform/discord/`.
5. **File names are unique and say what is inside**, so a search finds the right one without opening the others. An `__init__.py` re-exports nothing unless it is the package's registry.
6. **Don't abstract what isn't shared.** One implementation with no other in sight stays a plain function or class.

## Comments

Names, types and contracts explain the structure, so comments don't repeat it. Don't describe what a file contains, what a signature already says, or where things are.

Keep a comment for behaviour that the code can't show: why an order matters, what an outside service does wrong, which failure a line prevents, what a caller must guarantee. A guarantee every implementation must respect belongs in the contract's docstring.

The docstrings of the functions in `tools/` are sent to the model. They are behaviour, not comments: see [PHILOSOPHY.md](PHILOSOPHY.md) before changing one.

## Adding something

- **An engine, platform, speech backend or search provider**: implement its contract in a new file of its package, then add it to that package's registry. Shared code shouldn't need a change; if it does, the contract is missing something.
- **A tool**: a function in `tools/`, or in `platform/<name>/tools/` if it only makes sense there, listed in `tools/__init__.py`. Its timeout, needs and other metadata are declared as `interfaces/tools.py` describes.
- **A setting**: see the configuration rules in [AGENTS.md](../AGENTS.md).

`tests/test_architecture.py` checks the import rules. Run the tests before pushing:

```bash
uv run pytest
```
