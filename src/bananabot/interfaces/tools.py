"""What a tool is, and the data types of tools, tool images and MCP servers."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Dict, List, NamedTuple, Optional, Protocol, TypeVar, Union


class ToolSchema(NamedTuple):
    """A tool, in the form both APIs agree on."""

    name: str
    description: str
    parameters: dict[str, Any]


class Tool(Protocol):
    """A function offered to the model. `__name__`, the docstring and the
    signature are what the model is shown; anything else the harness needs to
    know about it is its `ToolMetadata`."""

    __name__: str

    def __call__(self, *args: Any, **kwargs: Any) -> Union[str, Awaitable[str]]: ...


@dataclass(frozen=True)
class ToolMetadata:
    # Capability names (interfaces/capabilities.py) the platform must implement.
    requires: frozenset[str] = frozenset()
    # Platforms the tool works on; empty means all.
    platforms: frozenset[str] = frozenset()
    # The whole result is a file on the reply.
    sends_files: bool = False
    # Seconds the call may take; None is the configured default. A callable is
    # asked at call time, so an admin change applies without a restart.
    timeout: Union[float, Callable[[], float], None] = None
    # Calling it changes nothing.
    read_only: bool = False
    # The MCP server the tool comes from; None for a built-in.
    mcp_server: Optional[str] = None
    # The server's own schema (name, description, parameters), used instead of
    # one derived from the signature.
    json_schema: Optional[dict[str, Any]] = None


_METADATA = "__tool_metadata__"
_NO_METADATA = ToolMetadata()
_T = TypeVar("_T", bound=Callable[..., Any])


def tool_metadata(tool: object) -> ToolMetadata:
    return getattr(tool, _METADATA, _NO_METADATA)


def set_tool_metadata(tool: _T, **changes: Any) -> _T:
    """Change some of `tool`'s metadata. The function itself is returned, not a
    wrapper, which could change what the model sees."""
    setattr(tool, _METADATA, replace(tool_metadata(tool), **changes))
    return tool


class PendingFile(Protocol):
    """A file a tool made, waiting to go out with the reply."""

    filename: str
    data: bytes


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


class McpServerInfo(NamedTuple):
    name: str
    enabled: bool  # by the admin, i.e. the default for every request
    admin_only: bool  # users may not override it for their own request
    tool_count: int


class McpSelectionError(ValueError):
    """A /ask caller named a server that doesn't exist or isn't theirs to set."""
