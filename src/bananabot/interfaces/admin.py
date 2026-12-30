"""What the admin can change, as the front-ends see it."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Protocol, Sequence

from bananabot.interfaces.adapter import Limits


class Switch(NamedTuple):
    key: str
    label: str
    description: str
    getter: Callable[[], bool]
    setter: Callable[[bool], object]
    # Platform capabilities (keys of `CAPABILITIES`) the
    # setting only has an effect with. Build via `make_switch` to validate them.
    requires: frozenset[str] = frozenset()


class SettingsSection(NamedTuple):
    label: str
    keys: tuple[str, ...]
    advanced: bool = False  # rarely worth changing: the Settings page folds these away


class SettingView(NamedTuple):
    key: str
    label: str
    help: str
    minimum: float
    maximum: float
    current: int | float | None  # None when unset (context_length's "auto")
    default: int | float | None


class CapabilityInfo(NamedTuple):
    label: str
    icon: str
    enables: str
    fallback: str  # what happens on a platform without it; "" when nothing needs saying


@dataclass(frozen=True)
class PlatformStatus:
    name: str  # stable key, e.g. "discord"
    label: str  # display name
    connected: bool
    status: str  # one line: "Connected as X" / "Not connected"
    limits: Limits
    capabilities: frozenset[str]


class VoiceCall(Protocol):
    guild: object  # printed by name
    channel: object
    now_playing: str | None


class AdminProcess(Protocol):
    """What the web admin reads from, and asks of, the running process."""

    start_time: float

    def llm_client(self) -> Any:
        """The active engine's client."""
        ...

    def platforms(self) -> list[PlatformStatus]:
        """Every platform this process runs, connected or not."""
        ...

    def latency(self) -> float | None:
        """Gateway latency in seconds of the first platform that reports one."""
        ...

    def voice_sessions(self) -> Sequence[VoiceCall]: ...

    def can_restart(self) -> bool:
        """Whether something starts the bot again when it stops."""
        ...

    def restart(self) -> None:
        """Stop cleanly a moment from now, so that the answer still goes out."""
        ...

    async def leave_all_voice(self) -> int:
        """Leave every voice call; returns how many were left."""
        ...
