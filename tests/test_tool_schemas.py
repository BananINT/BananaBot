"""
Tests for engine_payloads.describe_tool — what a tool *says about itself* on
the wire.

This is prompt, on every request that offers tools, and it is the only thing
the model has to decide between a dozen of them. Nothing else checks it: a
description that says a parameter twice, or that documents a parameter with
its own name, costs tokens and picks the wrong tool, and both look fine from
the outside.
"""
from __future__ import annotations

import functools
import json
import os
from typing import Annotated

# config.py exits the process on a missing variable, and it's imported
# transitively by nearly everything. Satisfy it before the first import.
os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("ADMIN_USER_ID", "1")

from bananabot.context import _estimate_tool_tokens, estimate_tokens  # noqa: E402
from bananabot.engines.payloads import describe_tool, strip_args_section  # noqa: E402


def documented(query: str, max_results: int = 3) -> str:
    """
    Search the store.

    Args:
        query: What to look for, in natural language.
        max_results: How many entries to return. Defaults to 3; -1 returns
            every entry in the store.
    """
    return ""


def undocumented_params(expression: str) -> str:
    """
    Evaluates a mathematical expression.
    Example: "2 + 2".
    """
    return ""


def annotated(text: Annotated[str, "The text to mangle"]) -> str:
    """Mangles text."""
    return ""


# ── The Args: block belongs to the schema, not to the prose ───────────────────

def test_description_stops_at_the_args_block():
    schema = describe_tool(documented)
    assert schema.description == "Search the store."
    assert "Args:" not in schema.description
    # And nothing was lost — it moved.
    assert (
        schema.parameters["properties"]["query"]["description"]
        == "What to look for, in natural language."
    )


def test_no_parameter_description_is_sent_twice():
    """A parameter documented in the prose *and* in the schema is one
    parameter described at twice the price, in the one place a small model's
    whole tool choice is made."""
    schema = describe_tool(documented)
    for prop in schema.parameters["properties"].values():
        assert prop["description"] not in schema.description


def test_prose_that_is_not_an_args_block_survives():
    """Only the `Args:` section is duplicated into the schema. Everything else
    a docstring says — what the tool is for, an example call — is the whole
    reason the description exists."""
    schema = describe_tool(undocumented_params)
    assert "Evaluates a mathematical expression." in schema.description
    assert '"2 + 2"' in schema.description


def test_strip_args_section_leaves_a_docstring_without_one_alone():
    doc = "Mangles text.\n\nSecond paragraph."
    assert strip_args_section(doc) == doc


# ── Undocumented parameters say nothing rather than something empty ───────────

def test_an_undocumented_parameter_carries_no_description():
    """"Parameter expression" restates the key and reads like documentation,
    which is worse than an absent description: the model can't tell it from a
    real one and weighs it as though the tool had explained itself."""
    prop = describe_tool(undocumented_params).parameters["properties"]["expression"]
    assert prop == {"type": "string"}


def test_annotated_metadata_is_used_as_the_description():
    prop = describe_tool(annotated).parameters["properties"]["text"]
    assert prop["description"] == "The text to mangle"


# ── Required/optional still follows the signature ─────────────────────────────

def test_required_is_the_parameters_with_no_default():
    schema = describe_tool(documented)
    assert schema.parameters["required"] == ["query"]


# ── The budget counts what actually goes out ──────────────────────────────────

def test_the_budget_estimate_matches_the_payload():
    """`fit_messages_to_context` reserves room for the tool definitions before
    it starts dropping scroll-back, so an estimate over the real cost is
    history thrown away for nothing."""
    tools = [documented, undocumented_params, annotated]

    on_the_wire = sum(
        estimate_tokens(s.name + s.description) + estimate_tokens(json.dumps(s.parameters))
        for s in (describe_tool(t) for t in tools)
    )
    assert _estimate_tool_tokens(tools) == on_the_wire


def test_no_tools_cost_nothing():
    assert _estimate_tool_tokens(None) == 0


# ── Deriving a schema happens once per tool ───────────────────────────────────

def test_a_schema_is_derived_once_and_reused():
    """Every request describes each tool at least twice — once for the context
    budget, once building the payload — and the derivation is a signature read,
    a type-hint resolution and a docstring parse."""
    def fresh(query: str) -> str:
        """Does a thing.

        Args:
            query: what to do it to
        """
        return query

    first = describe_tool(fresh)
    assert describe_tool(fresh) is first


def test_a_callable_that_cannot_hold_the_cache_still_describes():
    """`functools.partial` has no `__dict__`; deriving the schema again is
    slow, not wrong, so it must not raise."""
    tool = functools.partial(documented)

    # Twice, because the failure mode is the write-back raising rather than
    # the read: the second call takes the same uncached path as the first.
    assert describe_tool(tool).parameters["required"] == ["query"]
    assert describe_tool(tool).parameters["required"] == ["query"]
    assert _estimate_tool_tokens([]) == 0


import enum
from typing import Literal


class Mode(enum.Enum):
    FAST = "fast"
    SAFE = "safe"


def tool_with_enums(
    choice: Literal["alpha", "beta", "gamma"],
    mode: Mode = Mode.FAST,
    optional_opt: Literal["x", "y"] | None = None,
) -> str:
    """Tool with enums.

    Args:
        choice: Choice option.
        mode: Operational mode.
        optional_opt: Optional setting.
    """
    return ""


def test_literal_and_enum_produce_enum_json_schema():
    schema = describe_tool(tool_with_enums)
    props = schema.parameters["properties"]

    assert props["choice"]["type"] == "string"
    assert props["choice"]["enum"] == ["alpha", "beta", "gamma"]
    assert props["choice"]["description"] == "Choice option."

    assert props["mode"]["type"] == "string"
    assert props["mode"]["enum"] == ["fast", "safe"]
    assert props["mode"]["description"] == "Operational mode."

    assert props["optional_opt"]["type"] == "string"
    assert props["optional_opt"]["enum"] == ["x", "y"]


def test_real_tools_have_enum_schemas():
    from bananabot.tools.time_tools import get_timestamp
    from bananabot.tools.web_tools import web_search

    ws_schema = describe_tool(web_search)
    category_prop = ws_schema.parameters["properties"]["category"]
    assert category_prop["type"] == "string"
    assert category_prop["enum"] == ["general", "it", "news", "science"]

    time_range_prop = ws_schema.parameters["properties"]["time_range"]
    assert time_range_prop["type"] == "string"
    assert time_range_prop["enum"] == ["", "day", "week", "month", "year"]

    ts_schema = describe_tool(get_timestamp)
    style_prop = ts_schema.parameters["properties"]["style"]
    assert style_prop["type"] == "string"
    assert style_prop["enum"] == ["t", "T", "d", "D", "f", "F", "R"]
