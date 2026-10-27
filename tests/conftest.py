"""
Pytest global fixtures and environment setup for BananaBot tests.
"""
import os

os.environ.setdefault("DISCORD_TOKEN", "mock_token")
os.environ.setdefault("ADMIN_USER_ID", "1")
os.environ.setdefault("LOG_LEVEL", "INFO")
