"""The layout rules of docs/CONTRIBUTING.md, checked on the source (never imported)."""
from __future__ import annotations

import ast
import sys
from collections import defaultdict
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "bananabot"

ROOT_FILES = {"__init__.py", "main.py", "bootstrap.py", "tool_eval.py", "log.py"}

# Basenames shared on purpose: the exact files, and why.
SHARED_BASENAMES = {
    "account.py": ({"access/account.py", "admin/web/account.py"}, "the admin account, and its web page"),
    "accounts.py": ({"platform/accounts.py", "admin/web/accounts.py"}, "platform accounts, and their web page"),
    "admin.py": ({"interfaces/admin.py", "platform/discord/cogs/admin.py"}, "contract, and the /admin cog"),
    "approvals.py": ({"interfaces/approvals.py", "platform/approvals.py"}, "contract and its implementation"),
    "authorization.py": ({"interfaces/authorization.py", "access/authorization.py"}, "contract and its implementation"),
    "capabilities.py": ({"interfaces/capabilities.py", "platform/capabilities.py"}, "protocols, and their registry"),
    "record.py": ({"platform/record.py", "platform/discord/cogs/record.py"}, "the message record, and its Discord cog"),
    "registry.py": ({"admin/registry.py", "platform/registry.py"}, "what the admin changes, and the running platforms"),
    "reminders.py": ({"reminders/reminders.py", "platform/discord/cogs/reminders.py"}, "storage, and its cog"),
    "request.py": ({"interfaces/request.py", "platform/request.py"}, "contract and its helpers"),
    "tools.py": ({"interfaces/tools.py", "admin/web/tools.py"}, "contract, and the web admin's Tools page"),
    "voice.py": ({"admin/web/voice.py", "platform/discord/cogs/voice.py"}, "the Voice page, and the voice cog"),
}

# Shared code that still imports `discord`. Only ever shrink this.
DISCORD_OFFENDERS = {
    "access/authorization.py",
    "pipeline/context.py",
    "rendering/helpers.py",
    "tools/attachment_lookup.py",
    "tools/history_tools.py",
    "tools/search_tools.py",
}


def _sources() -> dict[str, Path]:
    return {
        p.relative_to(SRC).as_posix(): p
        for p in SRC.rglob("*.py")
        if "vendor" not in p.relative_to(SRC).parts
    }


def _imports(path: Path) -> list[str]:
    """Every module `path` imports, wherever the statement sits. A relative
    import is returned with its leading dots."""
    names: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append("." * node.level + (node.module or ""))
    return names


def test_interfaces_import_only_the_standard_library_and_each_other() -> None:
    wrong = [
        f"{rel} imports {name}"
        for rel, path in _sources().items() if rel.startswith("interfaces/")
        for name in _imports(path)
        if not (name == "bananabot.interfaces" or name.startswith("bananabot.interfaces."))
        and name.split(".")[0] not in sys.stdlib_module_names
    ]
    assert not wrong, "\n".join(wrong)


def test_only_entry_points_and_log_sit_at_the_package_root() -> None:
    found = {p.name for p in SRC.iterdir() if p.is_file()}
    assert found <= ROOT_FILES, f"move into a package: {sorted(found - ROOT_FILES)}"


def test_file_names_are_unique() -> None:
    seen: defaultdict[str, set[str]] = defaultdict(set)
    for rel, path in _sources().items():
        parts = rel.split("/")
        # Every platform has its own adapter.py, spec.py and so on.
        per_platform = len(parts) == 3 and parts[0] == "platform"
        if path.name not in ("__init__.py", "__main__.py") and not per_platform:
            seen[path.name].add(rel)
    shared = {name: files for name, files in seen.items() if len(files) > 1}
    assert shared == {name: files for name, (files, _reason) in SHARED_BASENAMES.items()}


def test_discord_is_only_imported_by_the_discord_platform() -> None:
    found = {
        rel
        for rel, path in _sources().items() if not rel.startswith("platform/discord/")
        if any(name.split(".")[0] == "discord" for name in _imports(path))
    }
    assert not found - DISCORD_OFFENDERS, f"discord imported outside platform/discord/: {sorted(found - DISCORD_OFFENDERS)}"
    assert not DISCORD_OFFENDERS - found, f"drop from DISCORD_OFFENDERS: {sorted(DISCORD_OFFENDERS - found)}"
