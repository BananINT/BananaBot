"""What the admin can change, as the front-ends see it."""
from __future__ import annotations

from typing import Any, NamedTuple


class Switch(NamedTuple):
    key: str
    label: str
    description: str
    getter: Any
    setter: Any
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
    current: Any  # None when unset (context_length's "auto")
    default: Any


class CapabilityInfo(NamedTuple):
    label: str
    icon: str
    enables: str
    fallback: str  # what happens on a platform without it; "" when nothing needs saying
