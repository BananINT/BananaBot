"""field_error.py — a refused value, and which field of the input it was.

The modules that own a rule (providers, MCP servers, proxies...) raise it, so
every front-end applies the same rule and a form can show the message beside
the field."""
from __future__ import annotations


class FieldError(ValueError):
    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field
