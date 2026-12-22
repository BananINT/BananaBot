"""
persisted_state.py — one shared JSON file for every small admin toggle.

MCP servers, tool families, footer/banter/lockdown, and runtime_settings
each used to keep their own data/*.json file — six files for one admin's
worth of settings, none of them named where the others were. All of it
lives in data/config.json now, under one key per setting, so there's
exactly one file to look at (or back up) instead of six.

Each caller still keeps its own module-level cache and its own
domain-specific public API (is_mcp_server_enabled, set_family_enabled,
is_footer_enabled, …) — only the "read/write under a key, treat a missing
one as the default, warn and fall back on any other error" boilerplate is
shared here. A toggle a broken write left unreadable should default to on
rather than take down the request that checks it, which is why every read
here fails soft; a bad write to one key never touches the others, since the
whole file is read, patched at one key, and written back each time.
"""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
from typing import Callable, Iterator

try:  # POSIX only; elsewhere the write stays atomic, just not serialized.
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

from bananabot.log import get_logger

log = get_logger(__name__)


class SaveFailed(ValueError):
    """A change was not written to config.json (see the warning logged before)."""


# Bumped on every write by this process, so a cache keyed on `config_signature`
# notices a rewrite even when mtime, size and inode happen to repeat.
_writes = 0


def create_persisted_flag(
    key: str,
    default: bool = True,
    *,
    label: str = "",
    on_log: str | None = None,
    off_log: str | None = None,
) -> tuple[Callable[[], bool], Callable[[bool], None]]:
    """Create a pair of cached (getter, setter) functions bound to a persisted boolean flag."""
    cached: bool = load_flag(key, default=default)

    def is_enabled() -> bool:
        return cached

    def set_enabled(val: bool) -> None:
        """Applies at once, even when it can't be saved (a kill switch must);
        raises `SaveFailed` then, so whoever flipped it is told."""
        nonlocal cached
        cached = val
        try:
            save_checked(key, val)
        except SaveFailed as exc:
            raise SaveFailed(f"On for now only: {exc}" if val else f"Off for now only: {exc}") from exc
        if on_log is not None or off_log is not None:
            msg = on_log if val else off_log
            if msg:
                log.info(msg)
        elif label:
            log.info(f"{label} {'enabled' if val else 'disabled'} by admin.")

    return is_enabled, set_enabled

def _config_path() -> str:
    if "CONFIG_PATH" in os.environ:
        return os.environ["CONFIG_PATH"]
    if os.path.exists("/app/config"):
        return "/app/config/config.json"
    return "data/config.json"


def _load_all() -> dict:
    path = _config_path()
    try:
        with open(path, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}
    except Exception as exc:
        log.warning(f"Could not read {path}: {exc}")
        return {}


def config_unreadable() -> bool:
    """config.json is there but can't be read or parsed."""
    try:
        _read_for_update()
    except SaveFailed:
        return True
    return False


def _write_atomic(path: str, data: dict) -> None:
    """Write via a temp file and os.replace, so a concurrent reader (the admin
    CLI runs in another process) never sees a truncated file. The file is
    always written with mode 0600 (owner only): it can hold platform
    credentials."""
    global _writes
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=".config-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        _writes += 1
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_for_update() -> dict:
    """The whole file for a read-patch-write. A file that exists but cannot be
    parsed is never rewritten (that would drop everything else in it): this
    raises `SaveFailed` instead, while plain reads keep returning defaults."""
    path = _config_path()
    try:
        with open(path, "r") as f:
            raw = f.read()
        # An empty file (e.g. one made by `touch`) holds nothing to lose.
        data = json.loads(raw) if raw.strip() else {}
    except FileNotFoundError:
        return {}
    except Exception as exc:
        log.error(f"{path} cannot be parsed ({exc}); refusing to overwrite it.")
        raise SaveFailed(f"{path} exists but cannot be read; fix or remove it first.") from exc
    if not isinstance(data, dict):
        log.error(f"{path} does not hold a JSON object; refusing to overwrite it.")
        raise SaveFailed(f"{path} exists but cannot be read; fix or remove it first.")
    return data


@contextlib.contextmanager
def _write_lock(path: str) -> Iterator[None]:
    """Serialize read-patch-write across processes (the bot and the admin
    CLI), so two saves at the same moment cannot drop each other's key.
    The lock is a sidecar file: config.json itself is replaced on every
    write, so a lock on it would not outlive the first save."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if fcntl is None:
        yield
        return
    with open(path + ".lock", "a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def _save_key(key: str, value) -> None:
    path = _config_path()
    try:
        with _write_lock(path):
            data = _read_for_update()
            data[key] = value
            _write_atomic(path, data)
    except Exception as exc:
        log.warning(f"Could not persist '{key}' to {path}: {exc}")


def load_disabled_set(key: str) -> set[str]:
    """The list stored under `key`, as a set of names — empty if absent."""
    value = _load_all().get(key, [])
    return set(value) if isinstance(value, list) else set()


def save_disabled_set(key: str, disabled: set[str]) -> None:
    _save_key(key, sorted(disabled))


def load_flag(key: str, default: bool = True) -> bool:
    """The bool stored under `key`, `default` if absent or unreadable."""
    return bool(_load_all().get(key, default))


def save_flag(key: str, value: bool) -> None:
    _save_key(key, value)


def load_str(key: str, default: str = "") -> str:
    """The string stored under `key`, `default` if absent or unreadable."""
    val = _load_all().get(key, default)
    return str(val) if isinstance(val, str) else default


def save_str(key: str, value: str) -> None:
    _save_key(key, str(value))


def load_dict(key: str) -> dict:
    """The dict stored under `key`, empty if absent."""
    value = _load_all().get(key, {})
    return dict(value) if isinstance(value, dict) else {}


def save_dict(key: str, value: dict) -> None:
    _save_key(key, value)


def replace_keys(updates: dict, removed: tuple[str, ...] = ()) -> None:
    """Write several keys and drop others in one read-patch-write, for a
    migration that must not leave the file half old and half new."""
    path = _config_path()
    try:
        with _write_lock(path):
            data = _read_for_update()
            data.update(updates)
            for key in removed:
                data.pop(key, None)
            _write_atomic(path, data)
    except Exception as exc:
        log.warning(f"Could not persist {sorted(updates)} to {path}: {exc}")


def has_key(key: str) -> bool:
    return key in _load_all()


def config_signature() -> tuple:
    """Changes whenever config.json is rewritten, by this process or another;
    what a cache of a parsed snapshot is keyed on."""
    path = _config_path()
    try:
        st = os.stat(path)
        return (path, st.st_mtime_ns, st.st_size, st.st_ino, _writes)
    except OSError:
        return (path, None, None, None, _writes)


def modify_checked(key: str, change: Callable[[object], object]):
    """Read `key`, store `change(current)` and read it back, all under the write
    lock, so two writers cannot interleave and the result is verified. Whatever
    `change` raises (a `ValueError` for a refused edit) propagates and nothing
    is written; a write that did not land raises `SaveFailed`. Returns the new
    value."""
    path = _config_path()
    try:
        with _write_lock(path):
            data = _read_for_update()
            new = change(data.get(key))
            data[key] = new
            _write_atomic(path, data)
    except ValueError:
        raise
    except Exception as exc:
        log.warning(f"Could not persist '{key}' to {path}: {exc}")
        raise SaveFailed("The change could not be saved to config.json.") from exc
    if _load_all().get(key) != new:
        raise SaveFailed("The change could not be saved to config.json.")
    return new


def save_checked(key: str, value) -> None:
    """Save `value` under `key` and verify it landed (see `modify_checked`)."""
    modify_checked(key, lambda _current: value)


def remove_checked(key: str) -> None:
    """Drop `key` (restoring its code default), verified like `save_checked`."""
    path = _config_path()
    try:
        with _write_lock(path):
            data = _read_for_update()
            if key not in data:
                return
            data.pop(key)
            _write_atomic(path, data)
    except SaveFailed:
        raise
    except Exception as exc:
        log.warning(f"Could not remove {key} from {path}: {exc}")
        raise SaveFailed("The change could not be saved to config.json.") from exc
    if key in _read_for_update():
        raise SaveFailed("The change could not be saved to config.json.")
