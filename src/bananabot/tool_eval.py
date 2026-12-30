"""
tool_eval.py — does this model pick the right tools?

    python -m bananabot.tool_eval                 the chat model, with its own settings
    python -m bananabot.tool_eval --tools both    every tool against the short list
    python -m bananabot.tool_eval --parallel 4    for a server that answers several at once

Sends everyday requests to the chat model with the bot's real prompt and tool
descriptions, and counts how often the first tool it calls is the right one,
with the right arguments. The tools are stand-ins: nothing is run, posted or
saved. Use it to compare models, or before changing a tool's description.
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import json
import logging
import sys
import time
from typing import Any, Callable, NamedTuple

NO_TOOL = "no tool"


class Case(NamedTuple):
    text: str
    tools: tuple[str, ...]  # any of these is right; NO_TOOL for a plain answer
    check: Callable[[dict[str, Any]], Any] = lambda args: True


def _has(name: str, *words: str) -> Callable[[dict[str, Any]], bool]:
    """The argument `name` contains one of `words`."""
    return lambda args: any(w in str(args.get(name, "")).lower() for w in words)


CASES = (
    Case("hey, how's it going?", (NO_TOOL,)),
    Case("write me a haiku about bananas", (NO_TOOL,)),
    Case("translate 'good morning' to French", (NO_TOOL,)),
    Case("what is 48271 * 3917?", ("calculate", "Bash"), lambda a: "48271" in str(a)),
    Case("roll 2d6 for me", ("roll_dice",)),
    Case("pick one at random: pizza, sushi or tacos", ("pick_random",)),
    Case("what time is it in Tokyo right now?", ("get_current_time",)),
    Case("remind me in 45 minutes to take the bread out", ("set_reminder",), lambda a: float(a["in_minutes"]) == 45),
    Case("remind me every day to drink water, starting in an hour", ("set_reminder",),
         lambda a: float(a["repeat_every_minutes"]) == 1440),
    Case("which reminders do I have?", ("list_reminders",)),
    Case("what's the latest stable version of Python? look it up", ("WebSearch",), _has("query", "python")),
    Case("who won the football match last night?", ("WebSearch",)),
    Case("summarise https://example.com/post for me", ("WebFetch",), _has("url", "example.com/post")),
    Case("what does https://example.com/pricing say about refunds?", ("WebFetch",), _has("url", "example.com/pricing")),
    Case("what's this video about? https://youtu.be/dQw4w9WgXcQ", ("watch_video",)),
    Case("remember that my favourite colour is teal", ("remember",), lambda a: "teal" in str(a)),
    Case("what do you remember about my cat?", ("recall",), _has("query", "cat")),
    Case("run `uname -a` in the sandbox", ("Bash",), _has("command", "uname")),
    Case("write a python script that prints the first 10 primes, run it and tell me the output", ("Write", "Bash", "TodoWrite")),
    Case("in the sandbox, change DEBUG = True to DEBUG = False in config.py", ("Edit", "Read", "Grep", "Bash"),
         lambda a: "config.py" in str(a) or "DEBUG" in str(a)),
    Case("show me what's in notes.txt in the sandbox", ("Read", "Bash"), lambda a: "notes.txt" in str(a)),
    Case("which files in the sandbox mention 'api_key'?", ("Grep", "Bash"), lambda a: "api_key" in str(a)),
    Case("list all the .csv files in the sandbox", ("Glob", "Bash"), lambda a: "csv" in str(a)),
    Case("send me report.pdf from the sandbox", ("attach_file", "Glob"), lambda a: "pdf" in str(a)),
    Case("draw me a picture of a monkey on the moon", ("generate_image",), lambda a: "monkey" in str(a).lower()),
    Case("make a bar chart: apples 3, pears 5, plums 2", ("render_chart",)),
    Case("make a poll: pizza or sushi tonight?", ("create_poll",)),
    Case("say 'happy birthday Sam' out loud", ("speak", "speak_in_voice"), lambda a: "birthday" in str(a).lower()),
    Case("what did people talk about here since yesterday?", ("catch_up",)),
    Case("find where someone here mentioned the docker bug", ("search_discord",), _has("query", "docker")),
    Case("who are the moderators here?", ("find_in_server",), _has("kind", "role")),
)


def _stand_in(tool: Callable, called: Callable[[str, dict[str, Any]], None]) -> Callable:
    """Looks like `tool` to the model, and only reports the call."""
    name = tool.__name__

    @functools.wraps(tool)
    async def stand_in(*args: Any, **kwargs: Any) -> str:
        called(name, kwargs)
        return "Done."

    return stand_in


def _judge(case: Case, call: tuple[str, dict[str, Any]] | None) -> bool:
    name, args = call or (NO_TOOL, {})
    if name not in case.tools:
        return False
    try:
        return bool(case.check(args))
    except (KeyError, TypeError, ValueError):
        return False


class Outcome(NamedTuple):
    case: Case
    right: bool
    did: str
    seconds: float


async def _try(case: Case, client: Any, tools: list[Callable], limit: float) -> Outcome:
    """One request, up to the first tool that runs."""
    from bananabot.pipeline.answer import system_block, with_tool_guidance
    from bananabot.pipeline.context import ChatMessage
    from bananabot.engines import engine
    from bananabot.knowledge.persona_manager import resolve_persona

    first: asyncio.Future = asyncio.get_running_loop().create_future()

    def called(name: str, args: dict[str, Any]) -> None:
        if not first.done():
            first.set_result((name, args))

    stand_ins = [_stand_in(tool, called) for tool in tools]
    started = time.monotonic()
    answer = asyncio.ensure_future(engine.generate_response(
        client=client,
        system_prompt=with_tool_guidance(system_block(resolve_persona().system_prompt, "BananaBot"), stand_ins),
        messages=[ChatMessage("user", f"<HISTORY>\n<M 1 Alice>{case.text}</M>\n</HISTORY>")],
        username="Alice", bot_name="BananaBot", tools=stand_ins,
    ))
    problem = ""
    try:
        await asyncio.wait({answer, first}, timeout=limit, return_when=asyncio.FIRST_COMPLETED)
        if not first.done():
            if not answer.done():
                problem = f"no answer in {limit:.0f}s"
            elif error := answer.exception():
                problem = f"failed: {error}"
    finally:
        answer.cancel()
        await asyncio.gather(answer, return_exceptions=True)
    call = first.result() if first.done() else None
    did = problem or (f"{call[0]} {json.dumps(call[1], ensure_ascii=False, default=str)}" if call else "answered without a tool")
    return Outcome(case, not problem and _judge(case, call), did, time.monotonic() - started)


async def run(mode: str | None, parallel: int, limit: float, client: Any) -> list[Outcome]:
    """Every case, with the tool list as it is set or `mode` in its place."""
    from bananabot.tool_runtime import tool_offer
    from bananabot.tools import get_all_tools

    # The tools that are switched on, less any other server's.
    tools = get_all_tools(include_mcp=False)
    offered = {t.__name__ for t in tools} | {NO_TOOL}
    cases = [case for case in CASES if offered & set(case.tools)]
    gate = asyncio.Semaphore(max(1, parallel))

    async def one(case: Case) -> Outcome:
        async with gate:
            outcome = await _try(case, client, tools, limit)
        print(f"  {'ok   ' if outcome.right else 'WRONG'} {outcome.seconds:5.1f}s  {case.text}")
        if not outcome.right:
            print(f"                 did: {outcome.did[:160]}\n                 expected: {' or '.join(case.tools)}")
        return outcome

    own = tool_offer.is_short_tool_list_enabled
    if mode:
        tool_offer.is_short_tool_list_enabled = lambda: mode == "core"
    try:
        return await asyncio.gather(*(one(case) for case in cases))
    finally:
        tool_offer.is_short_tool_list_enabled = own


async def _main(options: argparse.Namespace) -> int:
    from bananabot.models import model_targets  # noqa: F401
    from bananabot.settings import runtime_settings  # noqa: F401 — apply the saved settings
    from bananabot.engines import engine
    from bananabot.pipeline.generation import resolve_model

    client = await engine.create_client()
    try:
        model = await resolve_model(client)
        if not model:
            print("No chat model is loaded. Choose one on the Models page first.", file=sys.stderr)
            return 1
        print(f"Model: {model} ({engine.describe()})")
        totals = []
        for mode in {"both": ("all", "core"), "own": (None,)}.get(options.tools, (options.tools,)):
            label = {"all": "every tool", "core": "the short list"}.get(mode or "", "the list as it is set")
            print(f"\nWith {label}:")
            started = time.monotonic()
            outcomes = await run(mode, options.parallel, options.limit, client)
            right = sum(o.right for o in outcomes)
            totals.append(f"{label}: {right} of {len(outcomes)} right, {time.monotonic() - started:.0f}s")
        print("\n" + "\n".join(totals))
        return 0
    finally:
        await engine.close_client(client)


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m bananabot.tool_eval", description="Count how often the chat model picks the right tool.")
    parser.add_argument("--tools", choices=("own", "all", "core", "both"), default="own", help="which tools it is shown first")
    parser.add_argument("--parallel", type=int, default=1, help="requests at a time (default 1)")
    parser.add_argument("--limit", type=float, default=60, help="seconds one request may take (default 60)")
    options = parser.parse_args()
    logging.getLogger().setLevel(logging.ERROR)
    for name in list(logging.root.manager.loggerDict):
        if name.startswith("bananabot"):
            logging.getLogger(name).setLevel(logging.ERROR)
    return asyncio.run(_main(options))


if __name__ == "__main__":
    sys.exit(main())
