"""
The process-wide inference client.

The client for the active engine used to travel on the Discord bot object
(`bot.client`), so anything that wanted to call the model needed a Discord
bot in hand. It is one long-lived object per process, so it lives here
instead: main.py sets it where it creates it, the chat-engine switch replaces
it, and platform-neutral code reads it with `llm_client()`.
"""
from __future__ import annotations

from bananabot.interfaces.engine import ChatClient

_client: ChatClient = None


def set_llm_client(client: ChatClient) -> None:
    global _client
    _client = client


def llm_client() -> ChatClient:
    return _client
