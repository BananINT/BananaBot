"""
bootstrap.py — configure the engine and start the enabled platform adapters.

Discord is the only adapter, and its runner (`main.run_discord`) blocks on the
client's own event loop, so exactly one adapter can run today. Starting
several would mean sharing one asyncio loop between runners; that is the work
to do when a second platform arrives, and `run_adapters` refuses rather than
pretend. A new platform plugs in by running its client here and calling
`platform.registry.register(adapter)` once it can serve (and `unregister` when
it stops); the rest of the bot finds it through the registry.
"""
from __future__ import annotations

ENABLED_ADAPTERS: tuple[str, ...] = ("discord",)


def run_adapters(names: tuple[str, ...] = ENABLED_ADAPTERS) -> None:
    if names != ("discord",):
        raise NotImplementedError(
            f"only the discord adapter can run today, got {names}; "
            "a new platform runs its client here and registers its adapter in "
            "bananabot.platform.registry"
        )
    from bananabot.main import run_discord

    run_discord()


def main() -> None:
    from bananabot.engines import engine

    engine.configure()
    run_adapters()
