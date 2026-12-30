"""
Commands and files in an isolated sandbox.

Named and shaped like the tools of Claude Code (Bash, Read, Write, Edit, Glob,
Grep), because that is what models have seen used: a tool that looks familiar
is called correctly far more often, by small models above all. Other agents'
names for the same things are understood too (tool_calls.py).

Files live in workspaces, folders that outlast restarts. Each conversation has
a current one (`open_workspace` changes it), so no call has to name it.
"""
import difflib
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from bananabot.interfaces.tools import set_tool_metadata
from bananabot.log import get_logger
from bananabot.platform.capabilities import only_on, sends_files
from bananabot.workers.sandbox_client import sandbox_client
from bananabot.tools.file_collector import AttachmentCollector, register_file_collector

log = get_logger(__name__)

READ_LINES = 2_000
MAX_LISTED = 100

# conversation id → the workspace it works in. Forgotten on a restart, when
# list_workspaces finds the others again.
_workspaces: dict[str, str] = {}


def _conversation() -> str:
    from bananabot.interfaces.request import current_request

    conversation = current_request().conversation
    return conversation.id if conversation is not None else ""


def current_workspace(conversation: str | None = None) -> str:
    """The workspace `conversation` (default: the one being answered) works in."""
    return _workspaces.get(_conversation() if conversation is None else conversation, "default")


def _relative(path: str) -> str:
    """`path` inside the workspace, also when written as the absolute path a
    command printed. The workspace is the home folder as well."""
    path = (path or "").strip().strip("\"'")
    path = re.sub(r"^/workspaces/[^/]+(?=/|$)|^(?:~|\$HOME|\$\{HOME\})(?=/|$)", "", path)
    return path.lstrip("/") or "."


@dataclass
class AttachedSandboxFile:
    filename: str
    data: bytes
    workspace: str
    path: str


_collector = AttachmentCollector[AttachedSandboxFile]("sandbox")
register_file_collector(_collector, order=20)


def start_collecting() -> None:
    """Open a fresh holding area for this request."""
    _collector.start()


def take_pending() -> list[AttachedSandboxFile]:
    """Hand over everything attached during this request, and reset."""
    return _collector.take()


def _hold_file(file: AttachedSandboxFile) -> None:
    _collector.hold(file)


def _auth_handler(workspace: str, command: str, refused: list[str] | None = None):
    """The callback that decides on an uncommon host the sandbox wants to reach:
    yes when its network is open, else the admin is asked, the way the adapter
    does it (reactions, a text reply). Hosts not approved go in `refused`."""
    from bananabot.settings import flags
    from bananabot.interfaces.authorization import AuthorizableAction
    from bananabot.access.authorization import authorization_manager
    from bananabot.interfaces.request import current_request

    async def _on_auth_request(auth_id: str, host: str) -> bool:
        approved = flags.is_sandbox_open_enabled() or await _ask(auth_id, host)
        if not approved and refused is not None and host not in refused:
            refused.append(host)
        return approved

    async def _ask(auth_id: str, host: str) -> bool:
        request = current_request()
        if request.adapter is None or request.conversation is None:
            log.warning(f"No platform context available to authorize network host '{host}'.")
            return False
        requester = request.requester
        action = AuthorizableAction(
            category="sandbox_network",
            target=host,
            description="Let the sandbox contact an uncommon host",
            requester_id=request.requester_id_str,
            requester_name=requester.name if requester is not None else "",
            channel_id=request.conversation.id,
            details={"workspace": workspace, "command": command, "auth_id": auth_id},
            conversation_id=request.conversation.id,
            requester_key=request.requester_id_str,
        )
        return await authorization_manager.authorize_action(
            action=action, adapter=request.adapter, conversation=request.conversation
        )

    return _on_auth_request


async def Bash(command: str, timeout: int = 30) -> str:
    """
    Run a bash command in an isolated Linux sandbox. Files are kept between calls;
    every command starts in the workspace folder, so a `cd` does not carry over.
    To change files use Edit or Write, to look at them Read, Glob and Grep.

    Installed: Python (numpy, pandas, matplotlib, scipy, requests, bs4, yt-dlp…),
    Node.js, git, curl, ffmpeg, imagemagick and build tools. You are an unprivileged
    user: `pip install` and `npm install -g` work, but system packages need
    install_packages. Public websites can be reached, though the
    admin may be asked about uncommon ones: don't retry one that was refused. The LAN is blocked.

    Images saved in the workspace's top folder are attached to your reply. Plots
    already use a dark theme.

    Args:
        command: The shell command to run (e.g. 'python3 main.py', 'pip install requests', 'git status').
        timeout: Most seconds the command may take (default 30, max 120).
    """
    from bananabot.access.authorization import authorization_manager
    from bananabot.tool_runtime.tool_runner import clip, result_limit

    workspace = current_workspace()
    # Other agents count this in milliseconds, and nobody waits 1000 seconds here.
    timeout = max(1, min(120, timeout // 1000 if timeout >= 1000 else timeout))

    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".svg", ".webp"}
    pre_files: dict[str, int] = {}
    try:
        pre_res = await sandbox_client.list_files(path=".", workspace=workspace, recursive=False)
        if isinstance(pre_res, dict) and "entries" in pre_res:
            for entry in pre_res["entries"]:
                if entry.get("type") != "directory":
                    file_path = entry.get("path") or entry.get("name")
                    if file_path:
                        pre_files[file_path] = entry.get("size", 0)
    except Exception as exc:
        log.debug(f"Pre-exec sandbox file snapshot failed: {exc}")

    allowed_hosts = authorization_manager.get_authorized_hosts(_conversation())
    refused: list[str] = []
    res = await sandbox_client.execute(
        command=command,
        workspace=workspace,
        timeout=timeout,
        allowed_hosts=allowed_hosts,
        on_auth_request=_auth_handler(workspace, command, refused),
    )
    exit_code = res.get("exit_code", -1)
    stdout = res.get("stdout", "").strip()
    stderr = res.get("stderr", "").strip()
    duration = res.get("duration", 0.0)
    timed_out = res.get("timed_out", False)

    auto_attached: list[str] = []
    try:
        post_res = await sandbox_client.list_files(path=".", workspace=workspace, recursive=False)
        if isinstance(post_res, dict) and "entries" in post_res:
            for entry in post_res["entries"]:
                if entry.get("type") != "directory":
                    file_path = entry.get("path") or entry.get("name")
                    if not file_path:
                        continue
                    ext = Path(file_path).suffix.lower()
                    if ext in IMAGE_EXTS:
                        sz = entry.get("size", 0)
                        if file_path not in pre_files or pre_files[file_path] != sz:
                            dl_bytes = await sandbox_client.download_file(path=file_path, workspace=workspace)
                            if dl_bytes:
                                filename = Path(file_path).name
                                _hold_file(
                                    AttachedSandboxFile(
                                        filename=filename,
                                        data=dl_bytes,
                                        workspace=workspace,
                                        path=file_path,
                                    )
                                )
                                auto_attached.append(filename)
    except Exception as exc:
        log.debug(f"Sandbox plot auto-attachment check failed: {exc}")

    status_line = f"[Workspace: '{workspace}' | Exit Code: {exit_code} | Duration: {duration:.2f}s]"
    if timed_out:
        status_line += " [TIMED OUT]"

    room = result_limit() * 2 // 5  # each of the two, leaving some for the rest
    output_parts = [status_line]
    if auto_attached:
        output_parts.append(f"[Auto-attached plot(s): {', '.join(f'`{f}`' for f in auto_attached)}]")
    if stdout:
        output_parts.append(f"STDOUT:\n{clip(stdout, room)}")
    if stderr:
        output_parts.append(f"STDERR:\n{clip(stderr, room)}")
    if not stdout and not stderr:
        output_parts.append("(Command produced no output)")
    if refused:
        # curl -s says nothing about it, and a script goes on with empty files.
        output_parts.append(
            f"[The sandbox was refused access to: {', '.join(refused)}. "
            "Only the sandbox has this limit: your other tools don't go through it.]"
        )

    return "\n\n".join(output_parts)


# The command itself, the wait for an approval, and for another chat's command
# to finish first (the sandbox runs one at a time).
set_tool_metadata(Bash, timeout=330.0)


async def install_packages(packages: list[str]) -> str:
    """
    Install Debian (apt) system packages in the sandbox, as root, for when sudo/apt-get fail.
    For Playwright's browser libraries, run `playwright install-deps --dry-run chromium`
    with Bash first and pass the package names it prints.

    Args:
        packages: Debian package names, e.g. ['libgtk-3-0', 'xvfb', 'tesseract-ocr'].
    """
    from bananabot.access.authorization import authorization_manager

    workspace = current_workspace()

    names = [str(p).strip() for p in (packages or []) if str(p).strip()]
    if not names:
        return "Error: give at least one package name."
    res = await sandbox_client.execute(
        command="",
        workspace=workspace,
        timeout=600,
        allowed_hosts=authorization_manager.get_authorized_hosts(_conversation()),
        on_auth_request=_auth_handler(workspace, "apt-get install " + " ".join(names)),
        apt_packages=names,
    )
    if "error" in res:
        return f"Error: {res['error']}"
    exit_code = res.get("exit_code", -1)
    stdout = (res.get("stdout") or "").strip()
    stderr = (res.get("stderr") or "").strip()
    if exit_code == 0:
        return (
            f"[Installed: {', '.join(names)} ({res.get('duration', 0.0):.0f}s); "
            "kept across sandbox restarts]"
        )
    tail = (stderr or stdout)[-4000:]
    status = " [TIMED OUT]" if res.get("timed_out") else ""
    return f"[apt-get failed, exit code {exit_code}{status}]\n{tail}"


# apt can take minutes on a big dependency set, plus time for a host approval.
set_tool_metadata(install_packages, timeout=900.0)


def _no_file(file_path: str, error: str) -> str:
    return f"Error: {file_path}: {error}. Use Glob to see which files there are."


async def Read(file_path: str, offset: int = 1, limit: int = READ_LINES) -> str:
    """
    Read a text file from the sandbox workspace. Each line comes with its number
    and a tab in front; those are not part of the file.

    Args:
        file_path: The file, relative to the workspace (e.g. 'main.py', 'data/results.csv').
        offset: The line to start from, for a long file (default 1).
        limit: How many lines to read (default 2000).
    """
    from bananabot.tool_runtime.tool_runner import result_limit

    path = _relative(file_path)
    res = await sandbox_client.read_file(
        path=path, workspace=current_workspace(), offset=max(1, offset), limit=max(1, limit),
        max_chars=result_limit() * 3 // 4,  # the rest is for the line numbers
    )
    if "error" in res:
        return _no_file(path, res["error"])
    content = res.get("content", "")
    if not content:
        return f"[{path} is empty]" if not res.get("size") else f"[{path} has no line {offset}]"
    lines = [line.rstrip("\r") for line in content.removesuffix("\n").split("\n")]
    numbered = "\n".join(f"{n}\t{line}" for n, line in enumerate(lines, max(1, offset)))
    if res.get("cut"):
        numbered += "\n[That line is longer than fits here and was cut. Use Bash to look further into it.]"
    if (more := res.get("next_offset")) is not None:
        numbered += f"\n[The file goes on: Read it with offset {more}.]"
    return numbered


async def Write(file_path: str, content: str, append: bool = False) -> str:
    """
    Create a file in the sandbox workspace, or replace all of an existing one.
    Folders are created as needed. To change part of a file use Edit.

    Args:
        file_path: The file, relative to the workspace (e.g. 'script.py').
        content: The whole text of the file.
        append: True adds the content to the end instead (default false).
    """
    path = _relative(file_path)
    res = await sandbox_client.write_file(path=path, content=content, workspace=current_workspace(), append=append)
    if "error" in res:
        return f"Error: could not write {path}: {res['error']}"
    return f"[{path} {'extended' if append else 'written'}: {res.get('bytes_written', len(content))} bytes]"


def _find_edit(text: str, old: str, new: str) -> tuple[str, str] | None:
    """What to replace, and with what, for an `old` that should be in `text`:
    as given, else past the two slips models make when copying it out."""
    if old in text:
        return old, new
    if "\r\n" in text:  # Read shows no \r
        old_crlf, new_crlf = (re.sub(r"\r?\n", "\r\n", part) for part in (old, new))
        if old_crlf in text:
            return old_crlf, new_crlf
    # Copied together with Read's line numbers.
    numbered = re.compile(r"^ *\d+\t")
    lines = old.splitlines()
    if lines and all(numbered.match(line) for line in lines):
        def bare(part: str) -> str:
            return "\n".join(numbered.sub("", line) for line in part.split("\n"))

        if bare(old) in text:
            return bare(old), bare(new)
    return None


def _closest(text: str, old: str) -> str:
    """The lines of `text` most like `old`, numbered, to copy from."""
    wanted = next((line.strip() for line in old.splitlines() if line.strip()), "")
    lines = text.splitlines()
    found = difflib.get_close_matches(wanted, [line.strip() for line in lines], n=1, cutoff=0.5)
    if not found:
        return ""
    at = next(i for i, line in enumerate(lines) if line.strip() == found[0])
    span = range(max(0, at - 1), min(len(lines), at + len(old.splitlines()) + 1))
    return "\nThe closest part of the file:\n" + "\n".join(f"{i + 1}\t{lines[i]}" for i in span)


async def Edit(file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
    """
    Change part of a file in the sandbox workspace: replaces old_string with
    new_string. Read the file first, and copy old_string from it exactly,
    spaces included, without the line numbers.

    Args:
        file_path: The file, relative to the workspace.
        old_string: The text to replace, with enough lines around it to occur only once.
        new_string: The text to put there instead.
        replace_all: True replaces every occurrence (default false).
    """
    path, workspace = _relative(file_path), current_workspace()
    data = await sandbox_client.download_file(path=path, workspace=workspace)
    if data is None:
        return _no_file(path, "can't be read, or doesn't exist (Write creates it)")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return f"Error: {path} is not a text file, so Edit can't change it."
    if not old_string:
        return f"Error: old_string is empty. Give the text to replace, or use Write to replace all of {path}."
    if old_string == new_string:
        return "Error: old_string and new_string are the same, so there is nothing to change."

    found = _find_edit(text, old_string, new_string)
    if found is None:
        return f"Error: old_string is not in {path}, so nothing was changed. Copy it exactly from the file.{_closest(text, old_string)}"
    old, new = found
    count = text.count(old)
    if count > 1 and not replace_all:
        return (
            f"Error: old_string occurs {count} times in {path}, so nothing was changed. "
            "Include more of the lines around it, or set replace_all to true."
        )
    line = text[: text.index(old)].count("\n") + 1
    res = await sandbox_client.upload_file(path=path, data=text.replace(old, new).encode("utf-8"), workspace=workspace)
    if "error" in res:
        return f"Error: could not write {path}: {res['error']}"
    return f"[{path} changed: {count} replacement{'s' if count != 1 else ''}, from line {line}]"


# Folders full of other people's files, only looked into when named, and the
# sandbox's own note about the workspace.
_SKIPPED = "-g '!/workspace.json' " + " ".join(f"-g '!**/{d}/**'" for d in ("node_modules", ".git", "__pycache__", ".venv", "venv", ".cache", ".npm-global", ".local"))


async def _ripgrep(arguments: str) -> tuple[list[str], str]:
    """The lines `rg` prints in the current workspace, and an error if it failed."""
    res = await sandbox_client.execute(command=f"rg {arguments}", workspace=current_workspace(), timeout=20)
    if res.get("exit_code") in (0, 1):  # 1: nothing found
        return res.get("stdout", "").splitlines(), ""
    return [], (res.get("stderr") or res.get("error") or "the search failed").strip()


def _listed(lines: list[str], limit: int, narrower: str) -> str:
    more = f"\n[{len(lines) - limit} more not shown: {narrower}]" if len(lines) > limit else ""
    return "\n".join(line.removeprefix("./") for line in lines[:limit]) + more


async def Glob(pattern: str, path: str = ".") -> str:
    """
    Find files in the sandbox workspace by name. Newest first.

    Args:
        pattern: What the names look like, e.g. '*.py', 'src/**/*.ts', or '*' for every file.
        path: The folder to look in (default: the whole workspace).
    """
    folder, wanted = _relative(path), _relative(pattern)
    if folder != ".":
        wanted = f"{folder}/**/{wanted}" if "/" not in wanted else f"{folder}/{wanted}"
    lines, error = await _ripgrep(f"--files --hidden --no-ignore --sortr modified -g {shlex.quote(wanted)} {_SKIPPED} ./")
    if error:
        return f"Error: {error}"
    return _listed(lines, MAX_LISTED, "use a narrower pattern") if lines else f"[No file matches {pattern}]"


async def Grep(
    pattern: str,
    path: str = ".",
    glob: str = "",
    output_mode: Literal["content", "files_with_matches", "count"] = "content",
    ignore_case: bool = False,
    context: int = 0,
    limit: int = MAX_LISTED,
) -> str:
    """
    Search the contents of files in the sandbox workspace.

    Args:
        pattern: The text or regular expression to look for.
        path: The file or folder to search (default: the whole workspace).
        glob: Only files with names like this, e.g. '*.py'.
        output_mode: 'content' shows the matching lines with their numbers,
            'files_with_matches' only the files, 'count' how many in each.
        ignore_case: True to match upper and lower case alike.
        context: Lines to show around each match.
        limit: Most lines to return (default 100).
    """
    options = {"files_with_matches": "-l", "count": "-c"}.get(
        output_mode, f"-n --no-heading -M 400 --max-columns-preview -C {max(0, min(20, context))}"
    )
    where = f"--hidden --no-ignore {f'-g {shlex.quote(glob)}' if glob else ''} {_SKIPPED} {'-i' if ignore_case else ''}"
    folder = _relative(path).removeprefix("./")
    target = shlex.quote("./" + ("" if folder == "." else folder))
    lines, error = await _ripgrep(f"{options} {where} -e {shlex.quote(pattern)} -- {target}")
    note = ""
    if "regex parse error" in error:  # plain text with brackets in it, most likely
        lines, error = await _ripgrep(f"-F {options} {where} -e {shlex.quote(pattern)} -- {target}")
        note = "[Not a valid regular expression, so searched for as plain text]\n"
    if error:
        return f"Error: {error}"
    if not lines:
        return f"{note}[Nothing matches {pattern}]"
    return note + _listed(lines, max(1, limit), "narrow the pattern, path or glob")


async def list_workspaces() -> str:
    """
    List the sandbox workspaces: folders that keep the files of earlier projects.
    Use open_workspace to go on with one of them.
    """
    workspaces = await sandbox_client.list_workspaces()
    if not workspaces:
        return "[No workspaces found]"

    lines = [f"Found {len(workspaces)} workspace(s); this conversation is in '{current_workspace()}':"]
    for ws in workspaces:
        count = ws.get("file_count", 0)
        desc = f" - {ws['description']}" if ws.get("description") else ""
        lines.append(f"  • {ws.get('name', 'unknown')} ({count} file{'s' if count != 1 else ''}){desc}")
    return "\n".join(lines)


async def open_workspace(name: str, description: str = "") -> str:
    """
    Work in another sandbox workspace from now on, in this conversation. Creates it
    if there is none by that name. Use one per project, to keep files apart.

    Args:
        name: Short name (e.g. 'reddit-bot', 'data-cleaning'); 'default' is where you start.
        description: For a new one, what it is for.
    """
    wanted = name.strip()
    existing = {ws.get("name") for ws in await sandbox_client.list_workspaces()}
    created = wanted not in existing
    if created:
        res = await sandbox_client.create_workspace(name=wanted, description=description)
        if "error" in res:
            return f"Error: could not create workspace '{wanted}': {res['error']}"
        wanted = res.get("workspace", wanted)
    _workspaces[_conversation()] = wanted
    return f"[Now in workspace '{wanted}'{', newly created' if created else ''}]"


@sends_files
async def attach_file(file_path: str, filename: str = "") -> str:
    """
    Attach a file from the sandbox workspace to your reply as a download.

    Use it for files the user asked for or should open themselves (pages, scripts, reports).

    Args:
        file_path: The file, relative to the workspace (e.g. 'index.html', 'output.csv').
        filename: Name to show, if different from its own.
    """
    path, workspace = _relative(file_path), current_workspace()
    data = await sandbox_client.download_file(path=path, workspace=workspace)
    if data is None:
        return _no_file(path, "can't be read, or doesn't exist")

    display_name = filename.strip() or Path(path).name
    _hold_file(AttachedSandboxFile(filename=display_name, data=data, workspace=workspace, path=path))
    log.info(f"Attached sandbox file '{display_name}' ({len(data)} bytes) from workspace '{workspace}'")
    return f"[File '{display_name}' attached to your reply]"


@only_on("discord")
async def load_attachment(attachment_id: str, file_path: str = "") -> str:
    """
    Copy an attachment (from this chat, or from a message a search showed you)
    into the sandbox workspace, for Bash and Read to work on. Any file type.

    Args:
        attachment_id: The id from the attachment's <FILE name id=…> or <IMAGE name id=…> tag. Filenames are not unique.
        file_path: Where to put it in the workspace (default: its own name).
    """
    from bananabot.pipeline.attachments import AttachmentError, download_attachment_bytes
    from bananabot.platform.discord.tools.attachment_lookup import find_attachment
    from bananabot.platform.discord.request import current_discord as current_discord_context

    found = await find_attachment(current_discord_context().channel, attachment_id)
    if isinstance(found, str):
        return found
    target_attachment = found.attachment

    try:
        data = await download_attachment_bytes(target_attachment, raise_errors=True)
    except AttachmentError as exc:
        return f"Error: could not import '{target_attachment.filename}' into sandbox: {exc}. No file was uploaded."
    if data is None:
        return f"Error: could not download attachment '{target_attachment.filename}'."

    workspace = current_workspace()
    dest = _relative(file_path) if file_path.strip() else target_attachment.filename
    res = await sandbox_client.upload_file(path=dest, data=data, workspace=workspace)
    if "error" in res:
        return f"Error writing file into workspace '{workspace}': {res['error']}"

    size_kb = len(data) / 1024
    log.info(f"Loaded Discord file '{target_attachment.filename}' ({len(data)} bytes) into workspace '{workspace}' at '{dest}'")
    return (
        f"[File '{target_attachment.filename}' ({size_kb:.1f} KB) loaded successfully "
        f"into sandbox workspace '{workspace}' at '{dest}']"
    )


SANDBOX_TOOLS = [
    Bash,
    Read,
    Edit,
    Write,
    Glob,
    Grep,
    load_attachment,
    attach_file,
    install_packages,
    list_workspaces,
    open_workspace,
]
