"""Which hosts the sandbox may reach without asking."""
from __future__ import annotations

import fnmatch
from typing import Any
from urllib.parse import urlparse

from bananabot.interfaces.authorization import AuthorizationPolicy
from bananabot.log import get_logger

log = get_logger(__name__)


class SandboxNetworkPolicy(AuthorizationPolicy):
    """Policy for sandbox outbound network requests.

    Common developer hosts (GitHub, PyPI, NPM, distro repositories, CDNs, DNS)
    are permitted automatically. All other hosts require real-time authorization.
    Authorizations persist only for the duration of the active response execution.
    """

    DEFAULT_COMMON_HOSTS = {
        # GitHub & Git repos
        "github.com",
        "*.github.com",
        "raw.githubusercontent.com",
        "*.githubusercontent.com",
        "gist.github.com",
        "gist.githubusercontent.com",
        "gitlab.com",
        "*.gitlab.com",
        # PyPI / Python
        "pypi.org",
        "*.pypi.org",
        "pythonhosted.org",
        "*.pythonhosted.org",
        "files.pythonhosted.org",
        "pypi.python.org",
        # NPM / Node / JavaScript
        "npmjs.org",
        "*.npmjs.org",
        "npmjs.com",
        "*.npmjs.com",
        "registry.npmjs.org",
        "registry.yarnpkg.com",
        "yarnpkg.com",
        # Linux distros (apt-get packages)
        "deb.debian.org",
        "*.debian.org",
        "security.debian.org",
        "archive.ubuntu.com",
        "security.ubuntu.com",
        # Common web asset CDNs
        "cdnjs.cloudflare.com",
        "cdn.jsdelivr.net",
        "unpkg.com",
        # Rust / Cargo / Go
        "crates.io",
        "*.crates.io",
        "proxy.golang.org",
        "sum.golang.org",
        # DNS servers & localhost
        "127.0.0.11",
        "1.1.1.1",
        "1.0.0.1",
        "8.8.8.8",
        "8.8.4.4",
        "9.9.9.9",
        "localhost",
        "127.0.0.1",
    }

    def __init__(self, extra_common_hosts: list[str] | None = None) -> None:
        self.common_hosts: set[str] = set(self.DEFAULT_COMMON_HOSTS)
        if extra_common_hosts:
            self.common_hosts.update(extra_common_hosts)
        # Hosts approved for the response being written, by conversation: a yes
        # in one chat says nothing about the others.
        self.request_authorized_hosts: dict[str, set[str]] = {}

    @property
    def category(self) -> str:
        return "sandbox_network"

    def normalize_host(self, host_or_url: str) -> str:
        cleaned = host_or_url.strip().lower()
        if "://" in cleaned:
            parsed = urlparse(cleaned)
            cleaned = parsed.netloc or parsed.path
        if ":" in cleaned:
            cleaned = cleaned.split(":")[0]
        return cleaned.strip("/.")

    def is_automatically_allowed(self, target: str, details: dict[str, Any]) -> bool:
        host = self.normalize_host(target)
        if not host:
            return True

        if host in self.request_authorized_hosts.get(details.get("conversation", ""), ()):
            return True

        for pattern in self.common_hosts:
            if pattern == host or fnmatch.fnmatch(host, pattern):
                return True

        return False

    def on_authorized(self, target: str, details: dict[str, Any]) -> None:
        host = self.normalize_host(target)
        if host:
            self.request_authorized_hosts.setdefault(details.get("conversation", ""), set()).add(host)
            log.info(f"Sandbox network host authorized for current response: '{host}'")

    def granted_targets(self, conversation: str) -> list[str]:
        return sorted(self.request_authorized_hosts.get(conversation, ()))

    def clear_request_authorizations(self, conversation: str | None = None) -> None:
        if conversation is None:
            self.request_authorized_hosts.clear()
        else:
            self.request_authorized_hosts.pop(conversation, None)
