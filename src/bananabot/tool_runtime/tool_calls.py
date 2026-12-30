"""
Understanding a tool call that is nearly right.

Models learn tool use from other agents' tools, and small ones reproduce those
from memory: `read_file(path=…)` when the tool on offer is `Read(file_path=…)`,
`"30"` for a number, a `description` no parameter exists for. The intent is
clear every time, so the call is carried out instead of costing a round trip,
or the whole answer.

`resolve_call` finds the tool a call means; `repair_args` makes its arguments
fit that tool's schema, and says what is missing when they can't.
Nothing here guesses between tools that do different things: a name that is
only *similar* to one on offer is suggested back (`unknown_tool`), not run.
"""
from __future__ import annotations

import ast
import difflib
import inspect
import json
import re
from typing import Any, Callable, Iterable

from bananabot.interfaces.tools import tool_metadata
from bananabot.log import get_logger

log = get_logger(__name__)


def _norm(name: str) -> str:
    """`read_file`, `readFile` and `Read-File` are one name."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


# ── Names ─────────────────────────────────────────────────────────────────────

# tool on offer → the names other agents (and this bot, before) have for it.
# A name under two tools goes to the one its arguments fit.
_OTHER_NAMES: dict[str, str] = {
    "Bash": "sandbox_run_bash run_bash shell run_shell_command run_command execute_command execute exec "
            "exec_command terminal run_terminal_cmd run_in_terminal local_shell sh",
    "Read": "sandbox_read_file read_file view view_file open_file cat",
    "Write": "sandbox_write_file write_file create_file save_file write_to_file",
    "Edit": "edit_file str_replace str_replace_editor str_replace_based_edit_tool replace replace_in_file "
            "search_replace apply_edit",
    "Glob": "sandbox_list_files list_files list_directory list_dir ls find_files glob_file_search file_search",
    "Grep": "grep_search search_files search_code search_file_content ripgrep rg",
    "WebSearch": "search search_web google google_search internet_search brave_web_search",
    "WebFetch": "fetch_webpage fetch fetch_url web_browse browse open_url visit read_url read_webpage "
                "read_web_page url_context",
    "TodoWrite": "write_todos update_plan todo todo_list update_todos",
    "attach_file": "sandbox_attach_file send_file upload_file share_file",
    "load_attachment": "sandbox_load_discord_file download_attachment import_attachment",
    "install_packages": "sandbox_install_packages apt_install apt_get",
    "open_workspace": "sandbox_create_project create_project create_workspace switch_workspace",
    "list_workspaces": "sandbox_list_workspaces",
    "recall_attachment": "reload_image read_file reload_file read_attachment view_attachment",
    "edit_memory": "edit update_memory",
    "remember": "save_memory add_memory store_memory memorize",
    "recall": "search_memory memory_search search_knowledge",
    "generate_image": "create_image image_gen image_generation draw_image text_to_image",
    "attach_images": "attach_image download_image download_images send_image fetch_image",
    "calculate": "calculator calc math",
    "find_in_server": "find_member find_channel find_role list_members list_channels list_roles",
    "load_tools": "tool_search search_tools list_tools get_tools",
    "Skill": "use_skill invoke_skill load_skill run_skill",
}

# Arguments a name implies.
_IMPLIED: dict[str, dict[str, Any]] = {
    "sandboxlistfiles": {"pattern": "*"},
    "listfiles": {"pattern": "*"},
    "listdirectory": {"pattern": "*"},
    "listdir": {"pattern": "*"},
    "ls": {"pattern": "*"},
    "findmember": {"kind": "member"},
    "listmembers": {"kind": "member"},
    "findchannel": {"kind": "channel"},
    "listchannels": {"kind": "channel"},
    "findrole": {"kind": "role"},
    "listroles": {"kind": "role"},
}

_CANDIDATES: dict[str, list[str]] = {}
for _tool, _names in _OTHER_NAMES.items():
    for _name in _names.split():
        _CANDIDATES.setdefault(_norm(_name), []).append(_tool)

# A model with Python as a tool sends source, not a shell command.
_PYTHON_NAMES = {"python", "runpython", "executepython", "pythoninterpreter", "codeinterpreter", "runcode", "executecode"}


def resolve_call(
    tools: dict[str, Callable], name: str, args: dict[str, Any]
) -> tuple[Callable | None, dict[str, Any]]:
    """The tool a call named `name` means, and its arguments with whatever the
    name implied added. `(None, args)` when nothing on offer matches."""
    if name in tools:
        return tools[name], args
    # "functions.Read", "default_api:Read"
    bare = _norm(re.split(r"[.:/]", str(name))[-1])
    by_norm = {_norm(n): n for n in tools}

    options = [n for n in _CANDIDATES.get(bare, ()) if n in tools]
    if bare in by_norm and by_norm[bare] not in options:
        options.insert(0, by_norm[bare])
    if options:
        args = {**_IMPLIED.get(bare, {}), **args}
        fits = [n for n in options if not _missing(tools[n], _rename(tools[n], args, guess=False))]
        chosen = (fits or options)[0]
        log.info(f"Model called '{name}'; running {chosen}.")
        return tools[chosen], args

    if bare in _PYTHON_NAMES and "Bash" in tools:
        code = next((v for v in args.values() if isinstance(v, str) and v.strip()), "")
        if code:
            return tools["Bash"], {"command": f"python3 - <<'PYTHON_END'\n{code}\nPYTHON_END"}
    return None, args


def unknown_tool(name: str, offered: Iterable[str]) -> str:
    """What to answer a call to a tool that isn't there."""
    names = list(offered)
    by_norm = {_norm(n): n for n in names}
    close = [by_norm[n] for n in difflib.get_close_matches(_norm(name), list(by_norm), n=3, cutoff=0.6)]
    if close:
        hint = f"Did you mean {' or '.join(close)}?"
    elif names:
        hint = f"The tools you have are: {', '.join(names)}."
    else:
        hint = "You have no tools for this reply: answer without one."
    return f"Tool '{name}' not found. {hint}"


# ── Arguments ─────────────────────────────────────────────────────────────────

# Words that mean the same argument. An argument the tool doesn't have takes
# the name of the one it does have from the same group, if that one is free.
_SAME_ARGUMENT: tuple[frozenset[str], ...] = tuple(
    frozenset(_norm(w) for w in words.split())
    for words in (
        "file_path path file filename target_file destination_path dest",
        "path directory dir folder root cwd",
        "command cmd script code shell_command input",
        "old_string old_str old_text old find search original",
        "new_string new_str new_text new replace replacement updated",
        "content contents text file_text body data",
        "pattern regex query search glob glob_pattern",
        "query q search_query search_term search keywords term question",
        "url link uri href page",
        "prompt focus question query instruction instructions",
        "attachment_id id file_id image_id attachment",
        "to recipient channel user target",
        "note reminder message text content",
        "in_minutes minutes delay delay_minutes",
        "ignore_case i case_insensitive",
        "context c a b context_lines",
        "limit head_limit max_lines max_results num_results count n",
        "name workspace project title skill skill_name",
        "expression expr formula equation",
        "todos items tasks plan list",
        "prompt description text",
    )
)

# Things other agents' tools take that change nothing here: dropped quietly.
_IGNORABLE = {_norm(w) for w in (
    "description explanation reason reasoning thought is_background run_in_background "
    "dangerously_disable_sandbox require_user_approval active_form"
).split()}


def _schema(tool: Callable) -> dict[str, Any]:
    from bananabot.engines.payloads import describe_tool

    return describe_tool(tool).parameters or {}


def _rename(tool: Callable, args: dict[str, Any], *, guess: bool = True) -> dict[str, Any]:
    """`args` under the parameter names `tool` uses, where the match is clear.
    `guess` allows the last resort at the end, once the tool itself is certain."""
    schema = _schema(tool)
    known = schema.get("properties") or {}
    # {"arguments": {…}}: the call wrapped in itself.
    if len(args) == 1:
        (key, value), = args.items()
        if isinstance(value, dict) and key not in known and _norm(key) in {"arguments", "args", "input", "parameters", "params"}:
            args = value

    out = {k: v for k, v in args.items() if k in known}
    unknown = {k: v for k, v in args.items() if k not in known}
    by_norm = {_norm(k): k for k in known}
    for key in list(unknown):
        target = by_norm.get(_norm(key))
        if target is None:
            for group in _SAME_ARGUMENT:
                if _norm(key) in group:
                    target = next((by_norm[n] for n in by_norm if n in group and by_norm[n] not in out), None)
                    if target:
                        break
        if target is not None and target not in out:
            out[target] = unknown.pop(key)

    # One thing asked for, one thing given, under a name nobody foresaw.
    missing = [k for k in schema.get("required") or [] if k not in out]
    spare = [k for k in unknown if _norm(k) not in _IGNORABLE]
    if guess and len(missing) == 1 and len(spare) == 1 and not isinstance(unknown[spare[0]], (dict, list)):
        out[missing[0]] = unknown.pop(spare[0])
    return {**out, **unknown}


def _takes_anything(tool: Callable) -> bool:
    try:
        parameters = inspect.signature(tool).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(p.kind is p.VAR_KEYWORD for p in parameters)


def _missing(tool: Callable, args: dict[str, Any]) -> list[str]:
    return [k for k in _schema(tool).get("required") or [] if args.get(k) is None]


def _coerce(value: Any, prop: dict[str, Any]) -> Any:
    """`value` as the type its schema asks for, or unchanged if it can't be."""
    kind = prop.get("type")
    options = prop.get("enum")
    if options and isinstance(value, str) and value not in options:
        return next((o for o in options if _norm(o) == _norm(value)), value)
    if isinstance(value, str) and kind in ("integer", "number", "boolean", "array", "object"):
        text = value.strip()
        if kind == "boolean":
            return {"true": True, "yes": True, "1": True, "false": False, "no": False, "0": False}.get(text.lower(), value)
        parsed = _loads(text)
        if kind == "integer" and isinstance(parsed, float) and parsed.is_integer():
            return int(parsed)
        wanted = {"integer": int, "number": (int, float), "array": list, "object": dict}[kind]
        if isinstance(parsed, wanted) and not isinstance(parsed, bool):
            return parsed
        if kind == "array" and text and (prop.get("items") or {}).get("type") == "string":
            return [text]
        return value
    if kind == "integer" and isinstance(value, float) and value.is_integer():
        return int(value)
    if kind == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if kind == "string" and isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if kind == "array" and isinstance(value, dict):
        return [value]
    return value


def repair_args(tool: Callable, args: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
    """`(arguments that fit, a note on what was ignored, an error)`.

    With an error the tool must not run: something it needs is missing.
    """
    schema = _schema(tool)
    known = schema.get("properties") or {}
    required = schema.get("required") or []
    args = _rename(tool, args)

    fixed: dict[str, Any] = {}
    ignored: list[str] = []
    # An MCP server decides itself what it accepts beyond its schema.
    is_mcp = tool_metadata(tool).mcp_server is not None or _takes_anything(tool)
    for key, value in args.items():
        if key not in known:
            if is_mcp:
                fixed[key] = value
            elif _norm(key) not in _IGNORABLE:
                ignored.append(key)
            continue
        if value is None and key not in required:
            continue  # an explicit null means "not given"
        prop = known[key]
        fixed[key] = _coerce(value, prop) if isinstance(prop, dict) else value

    missing = [k for k in required if k not in fixed or (fixed[k] is None and not is_mcp)]
    if missing:
        name = getattr(tool, "__name__", "tool")
        example = json.dumps({k: _placeholder(known.get(k) or {}) for k in required}, ensure_ascii=False)
        return fixed, "", (
            f"Error: {name} was not run: {', '.join(missing)} missing (or the arguments weren't valid JSON). "
            f"Call {name} again with arguments like {example}."
        )
    note = f"[Ignored, {getattr(tool, '__name__', 'this tool')} has no such argument: {', '.join(ignored)}]" if ignored else ""
    return fixed, note, ""


def _placeholder(prop: dict[str, Any]) -> Any:
    if prop.get("enum"):
        return prop["enum"][0]
    if prop.get("type") == "array" and (fields := (prop.get("items") or {}).get("properties")):
        return [{k: _placeholder(field) for k, field in fields.items()}]
    return {"integer": 1, "number": 1, "boolean": True, "array": ["…"], "object": {}}.get(prop.get("type", ""), "…")


# ── JSON ──────────────────────────────────────────────────────────────────────

def _loads(text: str) -> Any:
    """`text` as JSON, allowing the ways models get JSON wrong; None if hopeless.
    One that stops short is not completed: it would save half a file, or run
    half a command."""
    try:
        return json.loads(text, strict=False)  # real newlines inside strings, as in code
    except ValueError:
        pass
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    for candidate in (cleaned, re.sub(r",\s*([}\]])", r"\1", cleaned)):
        try:
            return json.loads(candidate, strict=False)
        except ValueError:
            continue
    try:
        return ast.literal_eval(cleaned)  # {'path': 'a.py', 'all': True}
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None


def parse_arguments(raw: Any) -> dict[str, Any]:
    """A streamed argument blob as a dict; empty when it can't be read, so the
    tool answers with what it needs instead of the generation failing."""
    if isinstance(raw, dict):
        return raw
    parsed = _loads(raw) if isinstance(raw, str) and raw.strip() else {}
    if isinstance(parsed, str):  # encoded twice
        parsed = _loads(parsed)
    return parsed if isinstance(parsed, dict) else {}
