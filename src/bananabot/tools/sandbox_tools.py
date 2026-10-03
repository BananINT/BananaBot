"""
tools/sandbox_tools.py — Persistent workspace & code execution tools for BananaBot.

Allows the bot to:
  - Execute bash / shell commands, python, node, and gcc in an isolated sandbox.
  - Read, write, and inspect project files.
  - Maintain and resume work in persistent workspace folders across restarts.
"""
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from bananabot.log import get_logger
from bananabot.sandbox_client import sandbox_client

log = get_logger(__name__)


@dataclass
class AttachedSandboxFile:
    filename: str
    data: bytes
    workspace: str
    path: str


_pending_files: ContextVar[list[AttachedSandboxFile] | None] = ContextVar(
    "pending_sandbox_files", default=None
)


def start_collecting() -> None:
    """Open a fresh holding area for this request."""
    _pending_files.set([])


def take_pending() -> list[AttachedSandboxFile]:
    """Hand over everything attached during this request, and reset."""
    files = _pending_files.get() or []
    _pending_files.set([])
    return files


def _hold_file(file: AttachedSandboxFile) -> None:
    files = _pending_files.get()
    if files is None:
        log.warning("A sandbox file was attached with nothing collecting it; discarding.")
        return
    files.append(file)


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

    Args:
        command: The shell command to run (e.g. 'python3 main.py', 'pip install requests', 'git status').
        workspace: Workspace folder name (e.g. 'default', 'my-project', 'scraper'). Defaults to 'default'.
        timeout: Maximum seconds to allow the command to run (default 30, max 120).
    """
    from bananabot.authorization import AuthorizableAction, authorization_manager
    from bananabot.tools.discord_context import current as current_discord_context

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

    status_line = f"[Workspace: '{workspace}' | Exit Code: {exit_code} | Duration: {duration:.2f}s]"
    if timed_out:
        status_line += " [TIMED OUT]"

    output_parts = [status_line]
    if stdout:
        output_parts.append(f"STDOUT:\n{stdout}")
    if stderr:
        output_parts.append(f"STDERR:\n{stderr}")
    if not stdout and not stderr:
        output_parts.append("(Command produced no output)")

    return "\n\n".join(output_parts)


# Allocate generous tool timeout in tool_runner.py for shell executions and Discord reaction authorization
setattr(sandbox_run_bash, "__tool_timeout__", 150.0)


async def sandbox_read_file(
    path: str,
    workspace: str = "default",
) -> str:
    """
    Read the text content of a file inside a persistent workspace.

    Args:
        path: Relative path to the file within the workspace (e.g. 'main.py', 'data/results.csv').
        workspace: Workspace folder name. Defaults to 'default'.
    """
    res = await sandbox_client.read_file(path=path, workspace=workspace)
    if "error" in res:
        return f"Error reading file '{path}': {res['error']}"

    content = res.get("content", "")
    size = res.get("size", len(content))
    return f"[File: '{path}' in workspace '{workspace}' | Size: {size} bytes]\n\n{content}"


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
    return f"Successfully {mode_str} {bytes_written} bytes to '{path}' in workspace '{workspace}'."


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
        return f"Workspace '{workspace}' directory '{path}' is empty."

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
        return "No workspaces found. The default workspace will be created on first use."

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
    return f"Created persistent project workspace '{ws_name}'. You can now run commands and create files in it."


async def sandbox_attach_file(
    path: str,
    workspace: str = "default",
    filename: str = "",
) -> str:
    """
    Attach a file from a persistent sandbox workspace to your Discord reply
    so the user can download and open it directly (e.g. an HTML webpage/game,
    Python script, CSV data, SVG diagram, or document).

    Call this whenever you've created or updated a file in the sandbox that the user
    should receive. Never write `<FILE ...>` tags in your message text — call this tool instead.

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
    return f"Done — '{display_name}' is attached to your reply. Mention it naturally to the user."


SANDBOX_TOOLS = [
    sandbox_run_bash,
    sandbox_read_file,
    sandbox_write_file,
    sandbox_list_files,
    sandbox_list_workspaces,
    sandbox_create_project,
    sandbox_attach_file,
]
