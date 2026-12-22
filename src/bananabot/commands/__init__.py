"""
commands — platform-neutral commands.

Discord keeps its own `app_commands` (their definitions are registered with
Discord and must not change). A `CommandSpec` is the neutral twin for
platforms that have no command registry: the core parses `!name args` out of
ordinary text and runs the handler.
"""
