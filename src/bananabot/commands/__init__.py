"""
commands — platform-neutral commands.

Discord keeps its own `app_commands` (their definitions are registered with
Discord and must not change). A `CommandSpec` is the neutral twin for
platforms that have no command registry: the core parses `!name args` out of
ordinary text and runs the handler. Only commands that make sense without
Discord are specced today (`ftg`, `help`); `ask`, `tldr`, `translate` and
reminders get specs when a second platform exists to need them.
"""
