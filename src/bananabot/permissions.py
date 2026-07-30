"""
permissions.py — Role checks.

Currently a single admin, set via ADMIN_USER_ID. The admin is the only user
allowed to load/unload models — everyone else just uses whatever is loaded.
"""
from __future__ import annotations

from bananabot.config import config


def is_admin(user_id: int) -> bool:
    return user_id == config.admin_user_id
