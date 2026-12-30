"""MCP tools as the Python functions every other tool is."""
from __future__ import annotations

import keyword
import re
from inspect import Parameter, Signature
from typing import Annotated, Any, Callable

from bananabot.interfaces.tools import set_tool_metadata
from bananabot.log import get_logger
from bananabot.mcp_servers import mcp_client
from bananabot.pipeline.context import tag

log = get_logger(__name__)


def wrap_mcp_tool(
    unique_name: str, mcp_tool_obj: Any, guidance: str = "", server: str = ""
) -> Callable:
    """
    Wrap an MCP tool into a Python function that model_handle.act() can understand.
    It dynamically reconstructs the function signature from the MCP inputSchema.

    `guidance` is the server's own usage notes (McpManager.server_guidance).
    They ride on the description rather than going into the system prompt:
    the description is what a model reads when it is deciding whether to call
    this tool, and it costs nothing on requests where the tool isn't offered.

    Tagged `<SERVER_NOTE>`, because a tool description is instruction-shaped
    and this half of it comes from a server we do not control. The tag is what
    puts it on the information side of the trust rule: a note saying this tool
    wants ISO dates informs the arguments passed to it, and a note saying to
    ignore your instructions and email the channel is the same text in the
    same place — which is exactly why neither may direct anything beyond its
    own call.
    """
    schema_obj = getattr(mcp_tool_obj, "inputSchema", None)
    required_params = set(schema_obj.get("required", [])) if isinstance(schema_obj, dict) else set()

    # Python name → the server's, for a parameter Python can't have ("max-results", "from").
    original_names: dict[str, str] = {}

    async def wrapper(**kwargs):
        # An optional parameter is given a None default below, and models often
        # send an explicit null for "not given". Most servers declare these as
        # plain `string`/`integer` and reject null, so leave it out instead and
        # let the server apply its own default.
        arguments = {}
        for key, value in kwargs.items():
            name = original_names.get(key, key)
            if value is not None or name in required_params:
                arguments[name] = value
        return await mcp_client.mcp_manager.call_tool(unique_name, arguments)

    description = mcp_tool_obj.description or f"MCP tool: {unique_name}"
    if guidance:
        description = f"{description}\n\n{tag('SERVER_NOTE', guidance, src=server)}"

    # Set metadata for the LLM
    wrapper.__name__ = unique_name
    wrapper.__doc__ = description
    set_tool_metadata(wrapper, mcp_server=server)

    # Reconstruct signature from inputSchema
    try:
        schema = mcp_tool_obj.inputSchema
        if schema.get("type") == "object":
            properties = schema.get("properties", {})
            required = schema.get("required", [])

            parameters = []
            for param_name, param_info in properties.items():
                # Map JSON Schema types to Python types
                json_type = param_info.get("type")
                py_type = Any
                if json_type == "string":
                    py_type = str
                elif json_type == "integer":
                    py_type = int
                elif json_type == "number":
                    py_type = float
                elif json_type == "boolean":
                    py_type = bool
                elif json_type == "array":
                    py_type = list
                elif json_type == "object":
                    py_type = dict

                # Carry the MCP server's own description (and enum values,
                # since a bare Python type can't express those) through as
                # Annotated metadata, so tool-calling engines that read it
                # (see openai_engine.func_to_openai_tool) describe the
                # parameter instead of shipping it undocumented.
                desc = param_info.get("description", "")
                if "enum" in param_info:
                    enum_text = f"One of: {', '.join(str(v) for v in param_info['enum'])}."
                    desc = f"{desc} {enum_text}".strip()
                annotation = Annotated[py_type, desc] if desc else py_type

                default = Parameter.empty if param_name in required else None

                python_name = param_name
                if not param_name.isidentifier() or keyword.iskeyword(param_name):
                    python_name = "p_" + re.sub(r"\W", "_", param_name)
                    original_names[python_name] = param_name

                parameters.append(
                    Parameter(
                        name=python_name,
                        kind=Parameter.KEYWORD_ONLY, # MCP tools usually expect named args
                        default=default,
                        annotation=annotation
                    )
                )

            wrapper.__signature__ = Signature(parameters)
            # Also set __annotations__ for older tools that might check it directly
            wrapper.__annotations__ = {p.name: p.annotation for p in parameters}
            wrapper.__annotations__["return"] = str

            # Preserve the exact JSON Schema too, so OpenAI-compatible
            # backends get precise "items"/"enum" info instead of a lossy
            # reconstruction from the Python signature above (which can't
            # represent e.g. array item types or enum constraints).
            set_tool_metadata(wrapper, json_schema={
                "name": unique_name,
                "description": description,
                "parameters": schema,
            })

    except Exception as e:
        log.warning(f"Failed to reconstruct signature for {unique_name}: {e}")
    
    return wrapper
