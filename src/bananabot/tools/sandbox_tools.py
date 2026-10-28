"""
tools/sandbox_tools.py — Persistent workspace & code execution tools for BananaBot.

Allows the bot to:
  - Execute bash / shell commands, python, node, and gcc in an isolated sandbox.
  - Read, write, and inspect project files.
  - Maintain and resume work in persistent workspace folders across restarts.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bananabot.log import get_logger
from bananabot.sandbox_client import sandbox_client
from bananabot.tools.file_collector import AttachmentCollector, register_collector_starter

log = get_logger(__name__)
MAX_SANDBOX_RESULT_CHARS = 20_000


@dataclass
class AttachedSandboxFile:
    filename: str
    data: bytes
    workspace: str
    path: str


_collector = AttachmentCollector[AttachedSandboxFile]("sandbox")
register_collector_starter(_collector.start)


def start_collecting() -> None:
    """Open a fresh holding area for this request."""
    _collector.start()


def take_pending() -> list[AttachedSandboxFile]:
    """Hand over everything attached during this request, and reset."""
    return _collector.take()


def _hold_file(file: AttachedSandboxFile) -> None:
    _collector.hold(file)


async def sandbox_run_bash(
    command: str,
    workspace: str = "default",
    timeout: int = 30,
) -> str:
    """
    Execute a bash command safely inside an isolated persistent workspace.
    The sandbox has Python, Node.js, bash, git, curl, and build tools installed.
    Data in the workspace persists across restarts. Private LAN access is blocked.
    Outbound connections to uncommon hosts require real-time Discord authorization.

    Any newly created or updated image/plot files (e.g. matplotlib or seaborn plots saved to .png, .jpg, .svg)
    are automatically extracted and attached directly to your Discord reply.

    Plot Styling (Discord Dark Theme):
    - Match Discord dark mode: figure background '#313338', axes background '#2b2d31', text/labels '#DBDEE1', ticks '#949BA4'.
    - For 3D plots (`projection='3d'`), style axes panes to eliminate white glare:
      `fig.patch.set_facecolor('#313338'); ax.set_facecolor('#313338')`
      `for p in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane): p.set_facecolor('#2b2d31'); p.set_edgecolor('#4e5058')`
      `ax.tick_params(colors='#DBDEE1')`

    Args:
        command: The shell command to run (e.g. 'python3 main.py', 'pip install requests', 'git status').
        workspace: Workspace folder name (e.g. 'default', 'my-project', 'scraper'). Defaults to 'default'.
        timeout: Maximum seconds to allow the command to run (default 30, max 120).
    """
    from bananabot.authorization import AuthorizableAction, authorization_manager
    from bananabot.tools.discord_context import current as current_discord_context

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

    async def _on_auth_request(auth_id: str, host: str) -> bool:
        ctx = current_discord_context()
        if not ctx.bot or not ctx.channel:
            log.warning(f"No Discord context available to authorize network host '{host}'.")
            return False

        action = AuthorizableAction(
            category="sandbox_network",
            target=host,
            description=f"Outbound network connection to `{host}`",
            requester_id=ctx.requester_id,
            requester_name=ctx.requester_name,
            channel_id=ctx.channel.id,
            details={"workspace": workspace, "command": command, "auth_id": auth_id},
        )
        return await authorization_manager.authorize_action(bot=ctx.bot, action=action)

    allowed_hosts = authorization_manager.get_authorized_hosts()
    res = await sandbox_client.execute(
        command=command,
        workspace=workspace,
        timeout=timeout,
        allowed_hosts=allowed_hosts,
        on_auth_request=_on_auth_request,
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

    output_parts = [status_line]
    if auto_attached:
        output_parts.append(f"[Auto-attached plot(s): {', '.join(f'`{f}`' for f in auto_attached)}]")
    if stdout:
        output_parts.append(f"STDOUT:\n{stdout[:MAX_SANDBOX_RESULT_CHARS]}")
    if stderr:
        output_parts.append(f"STDERR:\n{stderr[:MAX_SANDBOX_RESULT_CHARS]}")
    if not stdout and not stderr:
        output_parts.append("(Command produced no output)")

    return "\n\n".join(output_parts)


# Allocate generous tool timeout in tool_runner.py for shell executions and Discord reaction authorization
setattr(sandbox_run_bash, "__tool_timeout__", 150.0)


async def sandbox_read_file(
    path: str,
    workspace: str = "default",
    offset: int = 0,
    max_chars: int = 12_000,
) -> str:
    """
    Read the text content of a file inside a persistent workspace.

    Args:
        path: Relative path to the file within the workspace (e.g. 'main.py', 'data/results.csv').
        workspace: Workspace folder name. Defaults to 'default'.
        offset: Character offset for reading the next page.
        max_chars: Maximum characters to return (default 12000, max 30000).
    """
    try:
        start = max(0, int(offset))
        limit = min(30_000, max(100, int(max_chars)))
    except (TypeError, ValueError):
        start, limit = 0, 12_000
    res = await sandbox_client.read_file(path=path, workspace=workspace, offset=start, max_chars=limit)
    if "error" in res:
        return f"Error reading file '{path}': {res['error']}"

    content = res.get("content", "")
    size = res.get("size", len(content))
    next_offset = res.get("next_offset")
    suffix = f"\n\n[More available; call sandbox_read_file(path, offset={next_offset}).]" if next_offset is not None else ""
    return f"[File: '{path}' in workspace '{workspace}' | Size: {size} bytes]\n\n{content}{suffix}"


async def sandbox_write_file(
    path: str,
    content: str,
    workspace: str = "default",
    append: bool = False,
) -> str:
    """
    Create or overwrite a file in a persistent workspace.
    Directories are created automatically if they do not exist.

    Args:
        path: Relative path to the file (e.g. 'script.py', 'config.json').
        content: The text content to write into the file.
        workspace: Workspace folder name. Defaults to 'default'.
        append: If True, appends content to the file instead of overwriting. Default False.
    """
    res = await sandbox_client.write_file(path=path, content=content, workspace=workspace, append=append)
    if "error" in res:
        return f"Error writing file '{path}': {res['error']}"

    bytes_written = res.get("bytes_written", len(content))
    mode_str = "appended" if append else "written"
    return f"[File '{path}' {mode_str} ({bytes_written} bytes in workspace '{workspace}')]"


async def sandbox_list_files(
    path: str = ".",
    workspace: str = "default",
    recursive: bool = False,
) -> str:
    """
    List files and directories inside a persistent workspace.

    Args:
        path: Relative directory path to list (default '.').
        workspace: Workspace folder name. Defaults to 'default'.
        recursive: If True, lists all nested subdirectories. Default False.
    """
    res = await sandbox_client.list_files(path=path, workspace=workspace, recursive=recursive)
    if "error" in res:
        return f"Error listing files: {res['error']}"

    entries = res.get("entries", [])
    if not entries:
        return f"[Workspace '{workspace}' directory '{path}' is empty]"

    lines = [f"[Workspace: '{workspace}' | Directory: '{path}' | Total Entries: {len(entries)}]"]
    for e in entries:
        kind = "DIR " if e.get("type") == "directory" else "FILE"
        size = f"{e.get('size', 0):>8} B" if e.get("type") != "directory" else "        -"
        lines.append(f"  {kind} {size}  {e.get('path', e.get('name'))}")

    return "\n".join(lines)


async def sandbox_list_workspaces() -> str:
    """
    List all persistent workspaces currently available.
    Use this to see existing projects so you can resume work on them.
    """
    workspaces = await sandbox_client.list_workspaces()
    if not workspaces:
        return "[No workspaces found]"

    lines = [f"Found {len(workspaces)} persistent workspace(s):"]
    for ws in workspaces:
        name = ws.get("name", "unknown")
        desc = ws.get("description", "")
        count = ws.get("file_count", 0)
        desc_str = f" - {desc}" if desc else ""
        lines.append(f"  • {name} ({count} file{'s' if count != 1 else ''}){desc_str}")

    return "\n".join(lines)


async def sandbox_create_project(
    name: str,
    description: str = "",
) -> str:
    """
    Create a new persistent project workspace for organized work.

    Args:
        name: Short, descriptive name for the workspace (e.g. 'reddit-bot', 'data-cleaning').
        description: Brief explanation of what this workspace is for.
    """
    res = await sandbox_client.create_workspace(name=name, description=description)
    if "error" in res:
        return f"Error creating workspace '{name}': {res['error']}"

    ws_name = res.get("workspace", name)
    return f"[Workspace '{ws_name}' created]"


async def sandbox_attach_file(
    path: str,
    workspace: str = "default",
    filename: str = "",
) -> str:
    """
    Attach a file from a persistent sandbox workspace to your Discord reply as a downloadable attachment.

    Call this after creating or updating files (such as HTML pages/games, Python scripts, CSV reports, or diagrams) that the user requested or should inspect directly.

    Args:
        path: Relative path to the file inside the workspace (e.g. 'index.html', 'script.py', 'output.csv').
        workspace: Workspace name. Defaults to 'default'.
        filename: Optional custom filename for the Discord attachment. Defaults to the base name of the path.
    """
    data = await sandbox_client.download_file(path=path, workspace=workspace)
    if data is None:
        return f"Error: Could not read or download file '{path}' from workspace '{workspace}'."

    display_name = filename.strip() or Path(path).name
    _hold_file(AttachedSandboxFile(filename=display_name, data=data, workspace=workspace, path=path))
    log.info(f"Attached sandbox file '{display_name}' ({len(data)} bytes) from workspace '{workspace}'")
    return f"[File '{display_name}' attached to your reply]"


async def sandbox_load_discord_file(
    filename: str,
    destination_path: str = "",
    workspace: str = "default",
) -> str:
    """
    Download an attachment provided in Discord (current message or recent chat history)
    and load it directly into the sandbox workspace.

    Supports any file type: code files, CSVs, JSON, datasets, ZIP archives, images, binaries, etc.

    Args:
        filename: Name or partial name of the attached Discord file (e.g. 'dataset.csv', 'model.py', 'archive.zip').
        destination_path: Optional relative path/name inside the sandbox (defaults to original filename).
        workspace: Sandbox workspace to load the file into. Defaults to 'default'.
    """
    from bananabot.attachments import AttachmentError, download_attachment_bytes
    from bananabot.tools.discord_context import current as current_discord_context

    clean_name = filename.strip().strip("'\"`")
    if not clean_name:
        return "Error: no filename provided to load into sandbox."

    ctx = current_discord_context()
    if ctx.channel is None:
        return "Error: no active Discord channel found to locate attachments."

    target_attachment = None
    recent_names: list[str] = []
    clean_lower = clean_name.lower()
    clean_stem = Path(clean_lower).stem

    # 1. First check if the anchor trigger message has attachments
    if ctx.anchor_message_id and hasattr(ctx.channel, "fetch_message"):
        try:
            target_msg = await ctx.channel.fetch_message(ctx.anchor_message_id)
            for att in getattr(target_msg, "attachments", []):
                if att.filename not in recent_names and len(recent_names) < 10:
                    recent_names.append(att.filename)
                if att.filename.lower() == clean_lower:
                    target_attachment = att
                    break
        except Exception:
            pass

    # 2. If not found yet, scan recent channel history (up to 50 messages)
    if target_attachment is None and hasattr(ctx.channel, "history"):
        try:
            candidates: list[tuple[int, Any]] = []
            async for message in ctx.channel.history(limit=50):
                for att in message.attachments:
                    att_name = att.filename
                    if att_name not in recent_names and len(recent_names) < 10:
                        recent_names.append(att_name)

                    att_lower = att_name.lower()
                    att_stem = Path(att_lower).stem

                    if att_name == clean_name:
                        candidates.append((4, att))
                    elif att_lower == clean_lower:
                        candidates.append((3, att))
                    elif clean_stem and (att_stem == clean_stem or att_lower.startswith(clean_lower)):
                        candidates.append((2, att))
                    elif clean_lower in att_lower:
                        candidates.append((1, att))

                if candidates and any(score >= 3 for score, _ in candidates):
                    break

            if candidates:
                candidates.sort(key=lambda x: x[0], reverse=True)
                target_attachment = candidates[0][1]
        except Exception as exc:
            log.warning(f"sandbox_load_discord_file failed searching history: {exc}")

    if target_attachment is None:
        if recent_names:
            formatted = ", ".join(f"'{n}'" for n in recent_names)
            return (
                f"Error: no attachment matching '{clean_name}' found in recent Discord messages. "
                f"Available recent files: {formatted}."
            )
        return f"Error: no attachment named '{clean_name}' found in recent Discord messages."

    try:
        data = await download_attachment_bytes(target_attachment, raise_errors=True)
    except AttachmentError as exc:
        return f"Error: could not import '{target_attachment.filename}' into sandbox: {exc}. No file was uploaded."
    if data is None:
        return f"Error: could not download attachment '{target_attachment.filename}'."

    dest = destination_path.strip() or target_attachment.filename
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
    sandbox_run_bash,
    sandbox_read_file,
    sandbox_write_file,
    sandbox_load_discord_file,
    sandbox_list_files,
    sandbox_list_workspaces,
    sandbox_create_project,
    sandbox_attach_file,
]
