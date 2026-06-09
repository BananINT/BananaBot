"""
mcp_client.py — Model Context Protocol (MCP) client implementation.
Handles connecting to MCP servers, discovering tools, and executing them.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from bananabot.log import get_logger

log = get_logger(__name__)

@dataclass
class McpServerConfig:
    command: str
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)

class McpManager:
    def __init__(self):
        self.sessions: Dict[str, ClientSession] = {}
        self.tool_map: Dict[str, tuple[str, Any]] = {} # tool_name -> (server_name, mcp_tool_obj)
        self._exit_stack = None

    async def connect_to_server(self, name: str, config: McpServerConfig):
        """Connect to an MCP server and discover its tools."""
        log.info(f"Connecting to MCP server: {name}")
        
        server_params = StdioServerParameters(
            command=config.command,
            args=config.args,
            env={**os.environ, **config.env}
        )

        try:
            # We use a long-lived connection
            transport_ctx = stdio_client(server_params)
            read, write = await transport_ctx.__aenter__()
            session = ClientSession(read, write)
            await session.initialize()
            
            self.sessions[name] = session
            
            # Discover tools
            tools_result = await session.list_tools()
            for tool in tools_result.tools:
                # Store tool and which server it belongs to
                # We might need to handle name collisions if multiple servers have same tool name
                unique_name = f"{name}_{tool.name}" if tool.name in self.tool_map else tool.name
                self.tool_map[unique_name] = (name, tool)
                log.debug(f"Discovered MCP tool: {unique_name} from {name}")
                
        except Exception as e:
            log.error(f"Failed to connect to MCP server {name}: {e}")

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Execute an MCP tool."""
        if tool_name not in self.tool_map:
            raise ValueError(f"Tool {tool_name} not found in MCP registry")
            
        server_name, tool_obj = self.tool_map[tool_name]
        session = self.sessions.get(server_name)
        
        if not session:
            raise RuntimeError(f"Session for server {server_name} is not active")
            
        log.info(f"Calling MCP tool {tool_name} on server {server_name}")
        result = await session.call_tool(tool_obj.name, arguments)
        
        # Check for error in result
        prefix = "⚠️ MCP Tool Error: " if getattr(result, "isError", False) else ""
        
        # MCP results can have multiple content items (Text, Image, or Resource)
        text_parts = []
        for item in result.content:
            if hasattr(item, "text"):
                text_parts.append(item.text)
            elif hasattr(item, "data"):
                text_parts.append(f"[Binary Data ({getattr(item, 'mimeType', 'unknown')})]")
            elif hasattr(item, "uri"):
                text_parts.append(f"[Resource: {item.uri}]")
        
        return prefix + "\n".join(text_parts)

    async def shutdown(self):
        """Shutdown all MCP sessions."""
        for name, session in self.sessions.items():
            log.info(f"Closing MCP session: {name}")
            # ClientSession doesn't have an explicit close, the transport context handles it.
            # But we should probably cleanup if we were using a real ExitStack.
            # For now, we'll just clear the sessions.
        self.sessions.clear()

# Global singleton
mcp_manager = McpManager()

def wrap_mcp_tool(unique_name: str, mcp_tool_obj: Any) -> Callable:
    """
    Wrap an MCP tool into a Python function that model_handle.act() can understand.
    It needs to have a docstring and type hints (or at least looks like it).
    """
    # We use a closure to capture the tool name
    async def wrapper(**kwargs):
        return await mcp_manager.call_tool(unique_name, kwargs)

    # Set metadata for the LLM
    wrapper.__name__ = unique_name
    wrapper.__doc__ = mcp_tool_obj.description or f"MCP tool: {unique_name}"
    # In a more advanced version, we could reconstruct the signature from tool_obj.inputSchema
    
    return wrapper

async def init_mcp(config_path: str = "mcp_servers.json"):
    """Load MCP config and connect to servers."""
    if not os.path.exists(config_path):
        log.debug(f"No MCP config found at {config_path}")
        return

    try:
        with open(config_path, "r") as f:
            data = json.load(f)
            servers = data.get("mcpServers", {})
            
            for name, srv_data in servers.items():
                config = McpServerConfig(
                    command=srv_data.get("command"),
                    args=srv_data.get("args", []),
                    env=srv_data.get("env", {})
                )
                await mcp_manager.connect_to_server(name, config)
    except Exception as e:
        log.error(f"Error initializing MCP: {e}")

def get_mcp_tools() -> List[Callable]:
    """Return wrapped tools from all active MCP servers."""
    wrapped = []
    for unique_name, (server_name, tool_obj) in mcp_manager.tool_map.items():
        wrapped.append(wrap_mcp_tool(unique_name, tool_obj))
    return wrapped
