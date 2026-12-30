"""
main.py — BananaBot entry point. `bootstrap` runs the enabled platforms.
"""
from __future__ import annotations

from bananabot.settings import runtime_settings  # noqa: F401 — overlays persisted overrides onto `config`
from bananabot.models import model_targets  # noqa: F401 — applies persisted provider/model bindings onto `config`


def main() -> None:
    from bananabot.bootstrap import main as bootstrap_main

    bootstrap_main()


if __name__ == "__main__":
    main()
