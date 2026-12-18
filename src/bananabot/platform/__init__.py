"""
platform — what the bot's core needs from a chat platform, and nothing more.

The core (context assembly, generation, tools, approvals) used to speak
`discord.Message` directly. This package is the neutral vocabulary it will
speak instead: plain dataclasses for what was said (`model`), the minimum
every platform must do (`adapter`), and optional extras a platform may or may
not offer (`capabilities`). Anything platform-specific lives in a subpackage
(`platform.discord`), which is the only place allowed to import the SDK.

Named `platform` on purpose, and always imported as `bananabot.platform`; it
never shadows the standard library module because imports here are absolute.
"""
