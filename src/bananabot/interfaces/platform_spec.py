"""
How a platform describes itself: its adapter factory, its credentials and, for
one that runs as a chosen account, how an account is connected.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Awaitable, Callable

from bananabot.interfaces.adapter import PlatformAdapter


@dataclass(frozen=True)
class AccountInfo:
    """Who a secret belongs to, as the platform itself reports it."""

    id: str  # native id, stable across renames
    name: str


@dataclass(frozen=True)
class SetupStep:
    """One thing the operator does on the platform's side before connecting."""

    title: str
    text: str
    link: str = ""  # an https URL, opened in a new tab
    link_label: str = ""


@dataclass(frozen=True)
class AccountSetup:
    # Asks the platform whose secret this is and whether it can be used; raises
    # ValueError with a message for the operator when it cannot.
    verify: Callable[[str], Awaitable[AccountInfo]]
    secret_label: str = "Access token"
    steps: tuple[SetupStep, ...] = ()
    notes: tuple[str, ...] = ()  # what the platform will not let the bot do


@dataclass(frozen=True)
class Account:
    """A connected account, without its secret."""

    id: str
    name: str
    added_at: float
    renewed_at: float
    active: bool


@dataclass(frozen=True)
class CredentialSpec:
    key: str  # stable name inside the platform, e.g. "token"
    label: str  # shown on the admin page
    required: bool = True  # the platform cannot start without it


@dataclass(frozen=True)
class PlatformSpec:
    name: str
    label: str
    factory: Callable[[], PlatformAdapter]
    credentials: tuple[CredentialSpec, ...] = ()
    # For a platform where the bot runs as a chosen account:
    # how one is connected. The admin page draws its onboarding from this.
    accounts: AccountSetup | None = None
    # An adapter that is never started: what the platform can do (limits,
    # capabilities) is read from it when the platform is not running.
    describe: Callable[[], PlatformAdapter] | None = None
