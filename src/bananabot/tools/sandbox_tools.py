"""
tools/sandbox_tools.py — Persistent workspace & code execution tools for BananaBot.

Allows the bot to:
  - Execute bash / shell commands, python, node, and gcc in an isolated sandbox.
  - Read, write, and inspect project files.
  - Maintain and resume work in persistent workspace folders across restarts.
"""
from dataclasses import dataclass
from pathlib import Path

from bananabot.log import get_logger
from bananabot.platform.capabilities import only_on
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


def _auth_handler(workspace: str, command: str):
    """The callback that asks Discord to approve a host the sandbox wants to reach."""
    from bananabot.authorization import AuthorizableAction, authorization_manager
    from bananabot.platform.discord.request import current_discord as current_discord_context
    from bananabot.platform.request import current_request

    async def _on_auth_request(auth_id: str, host: str) -> bool:
        ctx = current_discord_context()
        request = current_request()
        requester = request.requester
        details = {"workspace": workspace, "command": command, "auth_id": auth_id}

        if ctx.bot and ctx.channel:
            action = AuthorizableAction(
                category="sandbox_network",
                target=host,
                description=f"Outbound network connection to `{host}`",
                requester_id=ctx.requester_id,
                requester_name=requester.name if requester is not None else "",
                channel_id=ctx.channel.id,
                details=details,
                conversation_id=request.conversation.id if request.conversation else "",
                requester_key=request.requester_id_str,
            )
            return await authorization_manager.authorize_action(bot=ctx.bot, action=action)

        if request.adapter is not None and request.conversation is not None:
            # Another platform: no reactions to rely on, so the manager asks
            # for a text reply through the adapter.
            action = AuthorizableAction(
                category="sandbox_network",
                target=host,
                description=f"Outbound network connection to `{host}`",
                requester_id=0,
                requester_name=requester.name if requester is not None else "",
                channel_id=0,
                details=details,
                conversation_id=request.conversation.id,
                requester_key=request.requester_id_str,
            )
            return await authorization_manager.authorize_action(
                action=action, adapter=request.adapter, conversation=request.conversation
            )

        log.warning(f"No Discord context available to authorize network host '{host}'.")
        return False

    return _on_auth_request


async def sandbox_run_bash(
    command: str,
    workspace: str = "default",
    timeout: int = 30,
) -> str:
    """
    Execute a bash command safely inside an isolated persistent workspace.
    The sandbox has Python (numpy, pandas, matplotlib, scipy, requests, bs4, yt-dlp…),
    Node.js, bash, git, curl, ffmpeg, imagemagick and build tools installed.
    You run as an unprivileged user: sudo and apt-get fail here. `pip install x`
    and `npm install -g x` install into the workspace; for system packages
    (libraries, GTK/X11, browser deps) call sandbox_install_packages. Installs persist.
    Data in the workspace persists across restarts. Private LAN access is blocked.
    Package registries (PyPI, npm, GitHub, crates, Hugging Face…) are open; other
    hosts require real-time Discord authorization, so don't retry one that was refused.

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
    from bananabot.authorization import authorization_manager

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

    allowed_hosts = authorization_manager.get_authorized_hosts()
    res = await sandbox_client.execute(
        command=command,
        workspace=workspace,
        timeout=timeout,
        allowed_hosts=allowed_hosts,
        on_auth_request=_auth_handler(workspace, command),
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


async def sandbox_install_packages(packages: list[str], workspace: str = "default") -> str:
    """
    Install Debian (apt) system packages in the sandbox, as root, for when sudo/apt-get fail.
    For Playwright's browser libraries, run `playwright install-deps --dry-run chromium`
    with sandbox_run_bash first and pass the package names it prints.

    Args:
        packages: Debian package names, e.g. ['libgtk-3-0', 'xvfb', 'tesseract-ocr'].
        workspace: Workspace whose network approvals apply. Defaults to 'default'.
    """
    from bananabot.authorization import authorization_manager

    names = [str(p).strip() for p in (packages or []) if str(p).strip()]
    if not names:
        return "Error: give at least one package name."
    res = await sandbox_client.execute(
        command="",
        workspace=workspace,
        timeout=600,
        allowed_hosts=authorization_manager.get_authorized_hosts(),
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
setattr(sandbox_install_packages, "__tool_timeout__", 700.0)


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


@only_on("discord")
async def sandbox_load_discord_file(
    attachment_id: str,
    destination_path: str = "",
    workspace: str = "default",
) -> str:
    """
    Download an attachment provided in Discord (current message, recent chat history, or
    a message a Discord search showed you) and load it directly into the sandbox workspace.

    Supports any file type: code files, CSVs, JSON, datasets, ZIP archives, images, binaries, etc.

    Args:
        attachment_id: The id from the attachment's <FILE name id=…> or <IMAGE name id=…> tag. Filenames are not unique.
        destination_path: Optional relative path/name inside the sandbox (defaults to original filename).
        workspace: Sandbox workspace to load the file into. Defaults to 'default'.
    """
    from bananabot.attachments import AttachmentError, download_attachment_bytes
    from bananabot.tools.attachment_lookup import find_attachment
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
    sandbox_install_packages,
    sandbox_read_file,
    sandbox_write_file,
    sandbox_load_discord_file,
    sandbox_list_files,
    sandbox_list_workspaces,
    sandbox_create_project,
    sandbox_attach_file,
]
