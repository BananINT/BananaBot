from __future__ import annotations


def format_tool_events(events: list[dict] | None) -> str:
    """Format tool calls and results into a CLI-like string for the message
    body. Ignores any "thinking" (reasoning trace) entries — those are only
    ever meant for the thread built by format_thinking_trace()."""
    if not events:
        return ""

    lines = []
    # Map for matching results to calls
    results = {e["id"]: e["content"] for e in events if e["type"] == "result"}

    for e in events:
        if e["type"] == "call":
            name = e.get("name", "unknown")
            args = e.get("args", {})
            arg_strs = [f"{k}={v}" for k, v in args.items()]
            lines.append(f"🔧 **{name}**({', '.join(arg_strs)})")

            result_content = results.get(e["id"])
            if result_content:
                # Truncate very long results
                if len(result_content) > 1000:
                    result_content = result_content[:997] + "..."
                lines.append(f"```\n{result_content}\n```")

    return "\n".join(lines) + "\n\n" if lines else ""


def format_thinking_trace(events: list[dict] | None) -> str:
    """Format a reasoning + tool-call trace for the "thinking" thread, in
    whatever order the events occurred during generation: "thinking"
    (reasoning text), "call", and "result" entries all interleaved."""
    if not events:
        return ""

    lines = []
    results = {e["id"]: e["content"] for e in events if e["type"] == "result"}

    for e in events:
        if e["type"] == "thinking":
            content = e.get("content", "").strip()
            if content:
                lines.append(f"💭 {content}")
        elif e["type"] == "artifact":
            content = e.get("content", "").strip()
            if content:
                lines.append(f"💬 **Artifact:**\n> *{content}*")
        elif e["type"] == "call":
            name = e.get("name", "unknown")
            args = e.get("args", {})
            arg_strs = [f"{k}={v}" for k, v in args.items()]
            lines.append(f"🔧 **{name}**({', '.join(arg_strs)})")

            result_content = results.get(e["id"])
            if result_content:
                if len(result_content) > 1000:
                    result_content = result_content[:997] + "..."
                lines.append(f"```\n{result_content}\n```")

    return "\n\n".join(lines)
