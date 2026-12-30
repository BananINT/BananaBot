"""Data types of tools, tool images and MCP servers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional


class ToolSchema(NamedTuple):
    """A tool, in the form both APIs agree on."""

    name: str
    description: str
    parameters: dict[str, Any]


class PreparedImage(NamedTuple):
    media_type: str
    data: str  # base64, no data: prefix


@dataclass
class McpServerConfig:
    command: Optional[str] = None
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    url: Optional[str] = None
    headers: Dict[str, str] = field(default_factory=dict)
    admin_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "args": self.args,
            "env": self.env,
            "url": self.url,
            "headers": self.headers,
            "adminOnly": self.admin_only,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> McpServerConfig:
        return cls(
            command=data.get("command"),
            args=data.get("args", []),
            env=data.get("env", {}),
            url=data.get("url"),
            headers=data.get("headers", {}),
            admin_only=bool(data.get("adminOnly", data.get("admin_only", False))),
        )
