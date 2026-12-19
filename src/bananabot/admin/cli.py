"""
cli.py — command line access to the web admin page.

    python -m bananabot.admin                 show status, URL and login token
    python -m bananabot.admin --reset         make a new token (signs everyone out)
    python -m bananabot.admin --set-password  choose a password that also signs in
    python -m bananabot.admin --clear-password
    python -m bananabot.admin --enable / --disable

It runs in its own process, beside the bot, and edits the same data/config.json
through web_settings; the running bot notices the change within a few seconds.
The password is read with getpass and never printed.
"""
from __future__ import annotations

import argparse
import getpass
import logging
import os
import sys

from bananabot.admin import web_settings
from bananabot.config import _is_container


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bananabot.admin",
        description="Show or change how to sign in to the BananaBot web admin page.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reset", action="store_true", help="generate a new login token and print it")
    group.add_argument("--set-password", action="store_true", help="set a password (prompted twice)")
    group.add_argument("--clear-password", action="store_true", help="remove the password")
    group.add_argument("--enable", action="store_true", help="turn the web admin page on")
    group.add_argument("--disable", action="store_true", help="turn the web admin page off")
    return parser


def _error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


def _print_status() -> None:
    port = web_settings.port()
    print(f"Web admin: {'enabled' if web_settings.is_enabled() else 'disabled'}")
    print(f"Port:      {port}")
    if _is_container():
        print(f"URL:       http://<this machine's LAN address>:{port}")
        print("           (the address of the machine running Docker; the port is published by compose.yaml)")
    else:
        print(f"URL:       http://localhost:{port}")
    print(f"Token:     {web_settings.get_token()}")
    print(f"Password:  {'set' if web_settings.has_password() else 'not set'}")
    if warning := web_settings.port_warning():
        print(f"warning: {warning}", file=sys.stderr)


def _saved(check) -> bool:
    """Re-read config.json and check the change really landed: a failed save
    is only logged by persisted_state, and the CLI must not report success
    (or print a token that does not work) when nothing was written."""
    web_settings.reset_cache()
    return bool(check())


_NOT_SAVED = "the change could not be saved to config.json (see the warning above)."


def _prompt_password() -> str | int:
    first = getpass.getpass("New password: ")
    if len(first) < web_settings.PASSWORD_MIN_LENGTH:
        return _error(f"the password must be at least {web_settings.PASSWORD_MIN_LENGTH} characters.")
    if first != getpass.getpass("Repeat password: "):
        return _error("the passwords do not match.")
    return first


def _logs_to_stderr() -> None:
    """The bot logs to stdout; here stdout is the answer (`--reset` prints
    just the token, so `TOKEN=$(... --reset)` works), so logs go to stderr."""
    for handler in logging.getLogger().handlers:
        if isinstance(handler, logging.StreamHandler) and getattr(handler, "stream", None) is sys.stdout:
            handler.setStream(sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    _logs_to_stderr()

    if _is_container() and hasattr(os, "geteuid") and os.geteuid() == 0:
        # root would leave config.json owned by root, which the bot then
        # cannot write to.
        return _error(
            "refusing to run as root inside the container. Use: "
            "docker compose exec -u bananabot bananabot python -m bananabot.admin"
        )

    if args.reset:
        token = web_settings.regenerate_token()
        if not _saved(lambda: web_settings.get_token() == token):
            return _error(_NOT_SAVED)
        print(token)
    elif args.set_password:
        password = _prompt_password()
        if isinstance(password, int):
            return password
        web_settings.set_password(password)
        if not _saved(lambda: web_settings.verify_password(password)):
            return _error(_NOT_SAVED)
        print("Password set. Every browser was signed out.")
    elif args.clear_password:
        web_settings.clear_password()
        if not _saved(lambda: not web_settings.has_password()):
            return _error(_NOT_SAVED)
        print("Password cleared.")
    elif args.enable or args.disable:
        web_settings.set_enabled(bool(args.enable))
        if not _saved(lambda: web_settings.is_enabled() == bool(args.enable)):
            return _error(_NOT_SAVED)
        print(f"Web admin {'enabled' if args.enable else 'disabled'}.")
    else:
        _print_status()
    return 0


if __name__ == "__main__":
    sys.exit(main())
