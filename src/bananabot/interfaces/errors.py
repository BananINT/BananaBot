"""Refusals every front-end shows the same way."""
from __future__ import annotations


class FieldError(ValueError):
    """A refused value, and which field of the input it was, so a form can show
    the message beside the field."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


class SaveFailed(ValueError):
    """A change was not written to config.json (see the warning logged before)."""
