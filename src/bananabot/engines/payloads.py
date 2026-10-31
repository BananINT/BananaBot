"""
engine_payloads.py — turning bot-side objects into wire-format pieces.

Two conversions that every HTTP backend needs and that are identical across
them, even though the envelope they get wrapped in is not:

  - **Tool definitions.** A Python callable becomes a name, a description and
    a JSON Schema for its parameters. OpenAI wraps that triple as
    `{"type": "function", "function": {...}}` and Anthropic as
    `{"name", "description", "input_schema"}`, but the schema itself is the
    same JSON Schema in both — so it is derived once, here.

  - **Images.** Both APIs want base64 plus a media type; only the shape
    differs (a `data:` URL vs. a `source` object).

Kept out of any one engine module so neither has to import the other's
internals to reuse them.
"""
from __future__ import annotations

import base64
import enum
import inspect
import io
import re
import types
from typing import (
    Annotated,
    Any,
    Callable,
    Literal,
    NamedTuple,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)

from bananabot.log import get_logger

log = get_logger(__name__)


# ── Tool schemas ──────────────────────────────────────────────────────────────

_TYPE_TO_JSON_TYPE = {
    int: "integer",
    float: "number",
    bool: "boolean",
    str: "string",
    list: "array",
    dict: "object",
}


class ToolSchema(NamedTuple):
    """A tool, in the form both APIs agree on."""

    name: str
    description: str
    parameters: dict[str, Any]


def json_schema_for_annotation(annotation: Any) -> dict[str, Any]:
    """Best-effort mapping from a Python type annotation to a JSON Schema
    fragment. Handles bare types, Literals, Enums, Optional unions, and simple
    generics like list[str], and always fills "items" for arrays — some backends
    reject an "array" schema that's missing it."""
    origin = get_origin(annotation)

    # Unwrap Optional / UnionType (e.g. str | None) if there is a single non-None type
    if origin in (types.UnionType, Union):
        non_none = [a for a in get_args(annotation) if a not in (type(None), None)]
        if len(non_none) == 1:
            return json_schema_for_annotation(non_none[0])

    # Handle typing.Literal (e.g. Literal["general", "it", "news"])
    if origin is Literal:
        args = get_args(annotation)
        item_type = type(args[0]) if args else str
        json_type = _TYPE_TO_JSON_TYPE.get(item_type, "string")
        return {"type": json_type, "enum": list(args)}

    # Handle Python enum.Enum subclasses
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        members = list(annotation)
        item_type = type(members[0].value) if members else str
        json_type = _TYPE_TO_JSON_TYPE.get(item_type, "string")
        return {"type": json_type, "enum": [m.value for m in members]}

    # A TypedDict is an object with named, typed fields — what an array of
    # structured items (create_meme's [{"slot", "text"}]) needs, and what a
    # bare dict can't say. Field descriptions come from Annotated metadata.
    if is_typeddict(annotation):
        hints = get_type_hints(annotation, include_extras=True)
        properties: dict[str, Any] = {}
        for field_name, field_type in hints.items():
            field_desc = None
            if get_origin(field_type) is Annotated:
                field_type, *meta = get_args(field_type)
                field_desc = next((m for m in meta if isinstance(m, str)), None)
            prop = json_schema_for_annotation(field_type)
            if field_desc:
                prop["description"] = field_desc
            properties[field_name] = prop
        return {
            "type": "object",
            "properties": properties,
            "required": [k for k in hints if k in annotation.__required_keys__],
        }

    base = origin if origin in (list, dict) else annotation

    json_type = _TYPE_TO_JSON_TYPE.get(base, "string")
    schema: dict[str, Any] = {"type": json_type}

    if json_type == "array":
        args = get_args(annotation)
        schema["items"] = (
            json_schema_for_annotation(args[0]) if args else {"type": "string"}
        )

    return schema


# The "Args:" heading, on its own line. Google-style, which is what
# bananabot/tools/*.py uses throughout.
_ARGS_HEADING = re.compile(r"(?m)^[ \t]*(?:Args|Arguments)[ \t]*:[ \t]*$")


def strip_args_section(doc: str) -> str:
    """A docstring with its `Args:` block removed.

    That block's contents already reach the model, one entry at a time, as the
    `description` on each parameter in the schema below — so leaving it in the
    tool's own description sends every parameter twice. Across the standing
    toolset that was ~165 tokens of pure restatement on every request that
    offers tools.

    The shape costs more than the tokens, though: `description` is the one
    field a model reads as prose, and a Python `Args:` block sitting in it is a
    demonstration of calls written as source text — which is exactly what a
    small model does with it instead of emitting a tool call.
    """
    match = _ARGS_HEADING.search(doc)
    return doc[: match.start()].rstrip() if match else doc


def parse_docstring_args(doc: str) -> dict[str, str]:
    """Best-effort extraction of per-parameter descriptions from a
    Google-style "Args:" docstring section — the convention used across
    bananabot/tools/*.py. `inspect.getdoc` dedents the docstring first, so
    "Args:"/"Returns:" sit at column 0 and each parameter line is indented
    one level under it."""
    descriptions: dict[str, str] = {}
    in_args = False
    current: str | None = None
    for line in doc.splitlines():
        if not in_args:
            if line.strip() == "Args:":
                in_args = True
            continue
        if not line.strip():
            continue
        if not line[:1].isspace():
            break  # left the Args: section (e.g. hit "Returns:")
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if indent <= 4 and ":" in stripped:
            param_name, _, text = stripped.partition(":")
            param_name = param_name.strip()
            if param_name.isidentifier():
                current = param_name
                descriptions[current] = text.strip()
                continue
        if current:
            descriptions[current] = f"{descriptions[current]} {stripped}".strip()
    return descriptions


def describe_tool(func: Callable) -> ToolSchema:
    """What one tool says about itself on the wire.

    Memoised on the callable, because a tool's schema is fixed for the life of
    the object and deriving it is not cheap: `inspect.signature`,
    `get_type_hints` and a docstring parse, per tool. Every request paid that
    at least twice — once for the context budget (`context._estimate_tool_
    tokens`) and once building the payload — across a dozen-odd tools.

    Keyed on the function object rather than its name, so nothing has to be
    invalidated: an MCP server that reconnects builds new wrappers
    (`mcp_client.wrap_mcp_tool`) and the old schemas go with the old objects.
    Not every callable can hold an attribute — `functools.partial` has no
    `__dict__` — and for those, deriving it again is slow, not wrong.
    """
    cached = getattr(func, "__tool_schema__", None)
    if cached is not None:
        return cached

    schema = _derive_tool_schema(func)
    try:
        func.__tool_schema__ = schema
    except (AttributeError, TypeError):
        pass
    return schema


def _derive_tool_schema(func: Callable) -> ToolSchema:
    """Read name/description/parameter-schema off one tool callable."""
    # MCP tools carry their original JSON Schema (see mcp_client.wrap_mcp_tool)
    # — use it directly rather than re-deriving one from the reconstructed
    # Python signature below, which can't represent "items"/"enum" precisely.
    raw_schema = getattr(func, "__tool_json_schema__", None)
    if raw_schema:
        return ToolSchema(
            name=raw_schema.get("name", getattr(func, "__name__", "tool")),
            description=raw_schema.get("description", ""),
            parameters=raw_schema.get("parameters")
            or {"type": "object", "properties": {}},
        )

    name = getattr(func, "__name__", "tool")
    doc = inspect.getdoc(func) or ""
    # What the tool does and when to reach for it — the `Args:` block is read
    # separately and shipped as the parameter descriptions, not as prose.
    description = strip_args_section(doc) or f"Tool: {name}"
    arg_descriptions = parse_docstring_args(doc)

    # A signature may have been attached explicitly (MCP tools, custom wrappers).
    sig = getattr(func, "__signature__", None)
    if sig is None:
        try:
            sig = inspect.signature(func)
        except Exception:
            sig = None

    try:
        type_hints = get_type_hints(func, include_extras=True)
    except Exception:
        type_hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    if sig:
        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue
            if param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue

            annotation = type_hints.get(param_name, param.annotation)
            annotated_desc = None
            if get_origin(annotation) is Annotated:
                args = get_args(annotation)
                annotation = args[0]
                annotated_desc = next((m for m in args[1:] if isinstance(m, str)), None)

            prop = json_schema_for_annotation(annotation)
            # Only when there is something to say. The old fallback wrote
            # "Parameter query", which says nothing the key doesn't and reads
            # as though the parameter had been documented — a model weighing
            # two tools can't tell that apart from a real description.
            described = annotated_desc or arg_descriptions.get(param_name)
            if described:
                prop["description"] = described
            properties[param_name] = prop

            if param.default is inspect.Parameter.empty:
                required.append(param_name)

    return ToolSchema(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": properties,
            "required": required,
        },
    )


# ── Images ────────────────────────────────────────────────────────────────────


class PreparedImage(NamedTuple):
    media_type: str
    data: str  # base64, no data: prefix


def prepare_image(b64: str) -> PreparedImage | None:
    """Re-encode an image to a format every backend can actually decode, or
    None for one that can't be read at all.

    Local servers in particular are fussy — llama.cpp's stb_image-based
    loader can't handle WebP, animated GIF, CMYK JPEG or 16-bit PNG, so
    passing the original bytes through (correctly labeled or not) can still
    fail to load. Re-encoding to PNG (when alpha matters) or JPEG sidesteps
    all of it, and also normalises the media type, which both APIs require
    to be accurate.

    None rather than the original bytes when Pillow can't open them, because
    "sent as-is" is not a fallback here: anything Pillow declines (an SVG, a
    HEIC, a half-downloaded JPEG) is precisely what a backend's own decoder
    declines too, and it declines it by rejecting the whole request —
    llama.cpp answers `Failed to load image or audio file`, which costs the
    user the entire reply rather than one picture. Dropping the part leaves
    the `<IMAGE name></IMAGE>` tags around it, which already say there is
    something here the model wasn't given.
    """
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(base64.b64decode(b64)))
        img.load()

        buf = io.BytesIO()
        if img.mode in ("RGBA", "LA") or (
            img.mode == "P" and "transparency" in img.info
        ):
            img.convert("RGBA").save(buf, format="PNG")
            media_type = "image/png"
        else:
            img.convert("RGB").save(buf, format="JPEG", quality=92)
            media_type = "image/jpeg"
        return PreparedImage(
            media_type, base64.b64encode(buf.getvalue()).decode("utf-8")
        )
    except Exception as exc:
        log.warning(f"Unreadable image, leaving it out of the prompt: {exc}")
        return None
