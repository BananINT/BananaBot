"""
cli.py — command line access to the web admin page.

    python -m bananabot.admin                 show status, URL and, until the
                                              admin account exists, its setup code
    python -m bananabot.admin --reset         forgot the password: remove it and print
                                              a new setup code (signs everyone out)
    python -m bananabot.admin --port 8090     change the port
    python -m bananabot.admin --enable / --disable

It runs in its own process, beside the bot, and edits the same data/config.json;
the running bot notices the change within a few seconds.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

from bananabot.settings import persisted_state, runtime_settings
from bananabot.access import account
from bananabot.admin import web_settings
from bananabot.settings.config import _is_container
from bananabot.interfaces.errors import SaveFailed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bananabot.admin",
        description="Show or change how to sign in to the BananaBot web admin page.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reset", action="store_true", help="remove the password and print a new setup code")
    group.add_argument("--port", metavar="PORT", help="listen on another port ('default' to restore it)")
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
    if account.exists():
        print(f"Admin:     {account.name()} (forgot the password? run this with --reset)")
    else:
        print("Admin:     no account yet; open the URL to create it")
        print(f"Setup code: {account.setup_code()}")
    if warning := web_settings.port_warning():
        print(f"warning: {warning}", file=sys.stderr)


def _logs_to_stderr() -> None:
    """The bot logs to stdout; here stdout is the answer (`--reset` prints
    just the setup code), so logs go to stderr."""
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

    try:
        if args.reset:
            print(account.reset())
        elif args.port is not None:
            if error := runtime_settings.set_setting("web_admin_port", args.port):
                return _error(error)
            persisted_state.save_checked("runtime_settings", persisted_state.load_dict("runtime_settings"))
            print(f"Web admin port set to {web_settings.port()}. Restart the bot to apply it.")
        elif args.enable or args.disable:
            web_settings.set_enabled(bool(args.enable))
            print(f"Web admin {'enabled' if args.enable else 'disabled'}.")
        else:
            _print_status()
    except SaveFailed as exc:
        return _error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
