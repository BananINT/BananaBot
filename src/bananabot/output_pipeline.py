"""
output_pipeline.py — Extensible output normalization, format encapsulation, and transformation.

Provides a pluggable pipeline for:
1. Text transformers (e.g. inline LaTeX math to Unicode).
2. Block interceptors / encapsulators (e.g. raw Markdown tables to table code blocks).
"""
from __future__ import annotations

import re
from typing import Protocol, runtime_checkable

# ── Protocols ─────────────────────────────────────────────────────────

@runtime_checkable
class TextTransformer(Protocol):
    """Transforms plain text prior to display (e.g. inline math to Unicode)."""
    name: str

    def transform(self, text: str) -> str:
        ...


@runtime_checkable
class BlockInterceptor(Protocol):
    """Recognizes unfenced or raw structured formats and encapsulates or extracts them."""
    name: str

    def can_intercept(self, text: str) -> bool:
        ...

    def encapsulate(self, text: str) -> str:
        ...


# ── Inline Math to Unicode ─────────────────────────────────────────────

GREEK_SYMBOLS: dict[str, str] = {
    # Lowercase
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "θ",
    "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ",
    "pi": "π", "varpi": "π", "rho": "ρ", "varrho": "ρ", "sigma": "σ", "varsigma": "σ",
    "tau": "τ", "upsilon": "υ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ",
    "omega": "ω",
    # Uppercase
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ",
    "Pi": "Π", "Sigma": "Σ", "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}

MATH_RELATIONS: dict[str, str] = {
    r"\leq": "≤", r"\le": "≤",
    r"\geq": "≥", r"\ge": "≥",
    r"\neq": "≠", r"\ne": "≠",
    r"\approx": "≈", r"\sim": "∼", r"\simeq": "≃", r"\equiv": "≡",
    r"\ll": "≪", r"\gg": "≫",
}

MATH_OPERATORS: dict[str, str] = {
    r"\times": "×", r"\cdot": "·", r"\div": "÷",
    r"\pm": "±", r"\mp": "∓",
    r"\ast": "⋆", r"\star": "★", r"\circ": "∘",
}

SET_LOGIC_SYMBOLS: dict[str, str] = {
    r"\in": "∈", r"\notin": "∉", r"\ni": "∋",
    r"\subset": "⊂", r"\subseteq": "⊆",
    r"\supset": "⊃", r"\supseteq": "⊇",
    r"\cup": "∪", r"\cap": "∩", r"\setminus": "∖",
    r"\emptyset": "∅", r"\varnothing": "∅",
    r"\forall": "∀", r"\exists": "∃", r"\nexists": "∄",
    r"\neg": "¬", r"\lnot": "¬",
    r"\land": "∧", r"\lor": "∨",
    r"\implies": "⇒", r"\iff": "⇔",
    r"\to": "→", r"\rightarrow": "→", r"\leftarrow": "←",
    r"\Rightarrow": "⇒", r"\Leftarrow": "⇐", r"\Leftrightarrow": "⇔",
    r"\mapsto": "↦",
}

CALCULUS_SYMBOLS: dict[str, str] = {
    r"\infty": "∞", r"\partial": "∂", r"\nabla": "∇",
    r"\sum": "∑", r"\prod": "∏",
    r"\int": "∫", r"\iint": "∬", r"\iiint": "∭", r"\oint": "∮",
    r"\sqrt": "√",
    r"\angle": "∠", r"\perp": "⊥", r"\parallel": "∥",
    r"\dots": "…", r"\cdots": "…", r"\ldots": "…",
    r"\hbar": "ℏ", r"\ell": "ℓ",
    r"\mathbb{R}": "ℝ", r"\mathbb{N}": "ℕ", r"\mathbb{Z}": "ℤ",
    r"\mathbb{Q}": "ℚ", r"\mathbb{C}": "ℂ",
}

SUPERSCRIPTS: dict[str, str] = {
    "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
    "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
    "+": "⁺", "-": "⁻", "=": "⁼", "(": "⁽", ")": "⁾",
    "a": "ᵃ", "b": "ᵇ", "c": "ᶜ", "d": "ᵈ", "e": "ᵉ",
    "f": "ᶠ", "g": "ᵍ", "h": "ʰ", "i": "ⁱ", "j": "ʲ",
    "k": "ᵏ", "l": "ˡ", "m": "ᵐ", "n": "ⁿ", "o": "ᵒ",
    "p": "ᵖ", "r": "ʳ", "s": "ˢ", "t": "ᵗ", "u": "ᵘ",
    "v": "ᵛ", "w": "ʷ", "x": "ˣ", "y": "ʸ", "z": "ᶻ",
}

SUBSCRIPTS: dict[str, str] = {
    "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄",
    "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉",
    "+": "₊", "-": "₋", "=": "₌", "(": "₍", ")": "₎",
    "a": "ₐ", "e": "ₑ", "h": "ₕ", "i": "ᵢ", "j": "ⱼ",
    "k": "ₖ", "l": "ₗ", "m": "ₘ", "n": "ₙ", "o": "ₒ",
    "p": "ₚ", "r": "ᵣ", "s": "ₛ", "t": "ₜ", "u": "ᵤ",
    "v": "ᵥ", "x": "ₓ",
}


def _convert_math_string(formula: str) -> str:
    """Convert LaTeX symbols, superscripts, subscripts, and fractions in a formula string."""
    s = formula.strip()

    # Fractions: \frac{a}{b} -> (a)/(b) or a/b
    def replace_frac(m: re.Match) -> str:
        num = m.group(1).strip()
        denom = m.group(2).strip()
        num_str = f"({num})" if " " in num or "+" in num or "-" in num else num
        denom_str = f"({denom})" if " " in denom or "+" in denom or "-" in denom else denom
        return f"{num_str}/{denom_str}"

    s = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", replace_frac, s)

    # Square roots: \sqrt{x} -> √(x)
    s = re.sub(r"\\sqrt\{([^}]+)\}", r"√(\1)", s)

    # Greek symbols: e.g. \alpha, \Gamma
    for name, sym in GREEK_SYMBOLS.items():
        s = re.sub(rf"\\{name}\b", sym, s)

    # Relations, operators, sets, calculus — sort by length descending to prevent sub-string collision
    all_symbols: dict[str, str] = {}
    for mapping in (MATH_RELATIONS, MATH_OPERATORS, SET_LOGIC_SYMBOLS, CALCULUS_SYMBOLS):
        all_symbols.update(mapping)

    for tex, sym in sorted(all_symbols.items(), key=lambda kv: len(kv[0]), reverse=True):
        s = s.replace(tex, sym)

    # Font commands: \text{...}, \mathbf{...}, \mathrm{...}, \mathit{...}, etc.
    s = re.sub(r"\\(?:text|mathbf|mathrm|mathit|mathcal|boldsymbol)\{([^}]+)\}", r"\1", s)

    # Spaces: \, \; \quad \qquad
    s = re.sub(r"\\[,;]|\s*\\q?quad\s*", " ", s)

    # Superscripts: ^{content} or ^char
    def replace_sup(m: re.Match) -> str:
        content = m.group(1) or m.group(2) or ""
        converted = "".join(SUPERSCRIPTS.get(c, c) for c in content)
        return converted

    s = re.sub(r"\^\{([^}]+)\}|\^([0-9a-zA-Z+-])", replace_sup, s)

    # Subscripts: _{content} or _char
    def replace_sub(m: re.Match) -> str:
        content = m.group(1) or m.group(2) or ""
        converted = "".join(SUBSCRIPTS.get(c, c) for c in content)
        return converted

    s = re.sub(r"_\{([^}]+)\}|_([0-9a-zA-Z+-])", replace_sub, s)

    return s


class InlineMathTransformer:
    """Converts inline LaTeX math ($...$) to Unicode text, protecting code blocks, display math, and currency."""
    name: str = "inline_math_to_unicode"

    _CODE_PATTERN = re.compile(r"```[\s\S]*?```|`[^`\n]+`|\$\$[\s\S]*?\$\$")
    _INLINE_MATH_PATTERN = re.compile(r"(?<![\w\$])\$(?!\s)([^$\n]+?)(?<!\s)\$(?![\w\$])")

    def transform(self, text: str) -> str:
        if "$" not in text:
            return text

        # 1. Mask code fences, inline code, and display math
        placeholders: list[str] = []

        def stash(m: re.Match) -> str:
            idx = len(placeholders)
            placeholders.append(m.group(0))
            return f"\x00PROTECTED_{idx}\x00"

        s = self._CODE_PATTERN.sub(stash, text)

        # 2. Process inline math
        def replacer(m: re.Match) -> str:
            raw = m.group(1).strip()
            if not raw:
                return m.group(0)

            # Currency guard: single numbers or simple price ranges like "50", "10 to 20", "100.00"
            if re.match(r"^\d+(?:[.,]\d+)?(?:\s+(?:to|and|-)\s+\$?\d+(?:[.,]\d+)?)?$", raw):
                return m.group(0)

            return _convert_math_string(raw)

        s = self._INLINE_MATH_PATTERN.sub(replacer, s)

        # 3. Unmask placeholders
        for i, original in enumerate(placeholders):
            s = s.replace(f"\x00PROTECTED_{i}\x00", original)

        return s


# ── Markdown Table Interceptor ─────────────────────────────────────────

_TABLE_SEP_PATTERN = re.compile(r"^\s*\|?(\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$")


def is_table_separator(line: str) -> bool:
    """Check if a line matches Markdown table separator format (e.g. |---|---|)."""
    return bool(_TABLE_SEP_PATTERN.match(line.strip()))


class MarkdownTableInterceptor:
    """Recognizes raw Markdown tables not wrapped in code fences and encapsulates them into ```table blocks."""
    name: str = "markdown_table_interceptor"

    _CODE_FENCE_PATTERN = re.compile(r"```[\s\S]*?```")

    def can_intercept(self, text: str) -> bool:
        if "|" not in text:
            return False
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        for line in lines:
            if is_table_separator(line):
                return True
        return False

    def encapsulate(self, text: str) -> str:
        """Find raw markdown tables not in code blocks and wrap them in ```table\n...\n```."""
        if "|" not in text:
            return text

        # Mask code fences
        placeholders: list[str] = []

        def stash(m: re.Match) -> str:
            idx = len(placeholders)
            placeholders.append(m.group(0))
            return f"\x00CODE_{idx}\x00"

        masked = self._CODE_FENCE_PATTERN.sub(stash, text)
        lines = masked.splitlines(keepends=True)

        i = 0
        output_chunks: list[str] = []
        n = len(lines)

        while i < n:
            line = lines[i]
            # Check if this line + next line could be a table header + separator
            if i + 1 < n:
                curr_stripped = line.strip()
                next_stripped = lines[i + 1].strip()
                if "|" in curr_stripped and is_table_separator(next_stripped):
                    # Table begins at line i!
                    table_lines = [line, lines[i + 1]]
                    i += 2
                    # Gather subsequent table rows
                    while i < n:
                        row_line = lines[i]
                        row_stripped = row_line.strip()
                        if row_stripped == "" or ("|" not in row_stripped):
                            break
                        table_lines.append(row_line)
                        i += 1

                    table_content = "".join(table_lines).strip()
                    output_chunks.append(f"```table\n{table_content}\n```\n")
                    continue

            output_chunks.append(line)
            i += 1

        result = "".join(output_chunks)

        # Restore code fences
        for i, original in enumerate(placeholders):
            result = result.replace(f"\x00CODE_{i}\x00", original)

        return result


# ── Extensible Pipeline ────────────────────────────────────────────────

class OutputPipeline:
    """Central registry and executor for text transformers and block interceptors."""

    def __init__(self) -> None:
        self._transformers: list[TextTransformer] = []
        self._interceptors: list[BlockInterceptor] = []

    @property
    def transformers(self) -> list[TextTransformer]:
        return list(self._transformers)

    @property
    def interceptors(self) -> list[BlockInterceptor]:
        return list(self._interceptors)

    def register_transformer(
        self, transformer: TextTransformer, at_index: int | None = None
    ) -> None:
        if at_index is None:
            self._transformers.append(transformer)
        else:
            self._transformers.insert(at_index, transformer)

    def register_interceptor(
        self, interceptor: BlockInterceptor, at_index: int | None = None
    ) -> None:
        if at_index is None:
            self._interceptors.append(interceptor)
        else:
            self._interceptors.insert(at_index, interceptor)

    def transform_text(self, text: str) -> str:
        """Run all registered text transformers in sequence."""
        for transformer in self._transformers:
            text = transformer.transform(text)
        return text

    def encapsulate_blocks(self, text: str) -> str:
        """Run all registered block interceptors in sequence."""
        for interceptor in self._interceptors:
            if interceptor.can_intercept(text):
                text = interceptor.encapsulate(text)
        return text


class CodeTagTransformer:
    """Converts accidental <CODE ...>...</CODE> tags into standard markdown code fences."""
    name: str = "code_tag_transformer"

    _CODE_PATTERN = re.compile(r"```[\s\S]*?```|`[^`\n]+`")
    _TAG_PATTERN = re.compile(
        r"<(?:CODE|code)(?:\s+([a-zA-Z0-9_+-]+))?\s*>([\s\S]*?)</(?:CODE|code)>",
        re.IGNORECASE,
    )

    def transform(self, text: str) -> str:
        if "CODE" not in text.upper():
            return text

        # 1. Mask existing code fences and inline backticks
        placeholders: list[str] = []

        def stash(m: re.Match) -> str:
            idx = len(placeholders)
            placeholders.append(m.group(0))
            return f"\x00PROTECTED_CODE_{idx}\x00"

        s = self._CODE_PATTERN.sub(stash, text)

        # 2. Transform <CODE lang>...</CODE>
        def replacer(m: re.Match) -> str:
            lang = (m.group(1) or "").strip()
            content = m.group(2)
            if not content.strip():
                return ""
            body = content.strip("\r\n")
            return f"```{lang}\n{body}\n```"

        s = self._TAG_PATTERN.sub(replacer, s)

        # 3. Restore placeholders
        for i, original in enumerate(placeholders):
            s = s.replace(f"\x00PROTECTED_CODE_{i}\x00", original)

        return s


class HtmlTagTransformer:
    """Converts common HTML formatting tags to Discord markdown and strips stray HTML."""
    name: str = "html_tag_transformer"

    _CODE_PATTERN = re.compile(r"```[\s\S]*?```|`[^`\n]+`")

    def transform(self, text: str) -> str:
        if "<" not in text:
            return text

        placeholders: list[str] = []

        def stash(m: re.Match) -> str:
            idx = len(placeholders)
            placeholders.append(m.group(0))
            return f"\x00PROTECTED_HTML_{idx}\x00"

        s = self._CODE_PATTERN.sub(stash, text)

        s = re.sub(r"<(?:b|strong)>(.*?)</(?:b|strong)>", r"**\1**", s, flags=re.IGNORECASE | re.DOTALL)
        s = re.sub(r"<(?:i|em)>(.*?)</(?:i|em)>", r"*\1*", s, flags=re.IGNORECASE | re.DOTALL)
        s = re.sub(r"<code>(.*?)</code>", r"`\1`", s, flags=re.IGNORECASE | re.DOTALL)
        s = re.sub(r"<h1>(.*?)</h1>", r"# \1", s, flags=re.IGNORECASE | re.DOTALL)
        s = re.sub(r"<h2>(.*?)</h2>", r"## \1", s, flags=re.IGNORECASE | re.DOTALL)
        s = re.sub(r"<h[3-6]>(.*?)</h[3-6]>", r"### \1", s, flags=re.IGNORECASE | re.DOTALL)
        s = re.sub(r"<br\s*/?>", "\n", s, flags=re.IGNORECASE)
        s = re.sub(r"</?p\s*>", "\n\n", s, flags=re.IGNORECASE)
        s = re.sub(r"</?(?:div|span|small)\b[^>]*>", "", s, flags=re.IGNORECASE)

        for i, original in enumerate(placeholders):
            s = s.replace(f"\x00PROTECTED_HTML_{i}\x00", original)

        return s


class MarkdownImageTransformer:
    """Converts unsupported Discord markdown images (![alt](url)) into standard links or URLs."""
    name: str = "markdown_image_transformer"

    _CODE_PATTERN = re.compile(r"```[\s\S]*?```|`[^`\n]+`")
    _IMG_PATTERN = re.compile(r"!\[([^\]]*)\]\((https?://[^\s)]+)\)")

    def transform(self, text: str) -> str:
        if "![" not in text:
            return text

        placeholders: list[str] = []

        def stash(m: re.Match) -> str:
            idx = len(placeholders)
            placeholders.append(m.group(0))
            return f"\x00PROTECTED_IMG_{idx}\x00"

        s = self._CODE_PATTERN.sub(stash, text)

        def repl(m: re.Match) -> str:
            alt = m.group(1).strip()
            url = m.group(2).strip()
            if alt and alt.lower() not in ("image", "img", "picture", "photo"):
                return f"[{alt}]({url})"
            return f"<{url}>"

        s = self._IMG_PATTERN.sub(repl, s)

        for i, original in enumerate(placeholders):
            s = s.replace(f"\x00PROTECTED_IMG_{i}\x00", original)

        return s


class MarkdownHeadingTransformer:
    """Clamps unsupported Markdown headings (####, #####, ######) to Discord's supported level 3 (###)."""
    name: str = "markdown_heading_transformer"

    _CODE_PATTERN = re.compile(r"```[\s\S]*?```|`[^`\n]+`")
    _HEADING_PATTERN = re.compile(r"^[ \t]*#{4,}[ \t]+(.*)$", re.MULTILINE)

    def transform(self, text: str) -> str:
        if "####" not in text:
            return text

        placeholders: list[str] = []

        def stash(m: re.Match) -> str:
            idx = len(placeholders)
            placeholders.append(m.group(0))
            return f"\x00PROTECTED_HEADING_{idx}\x00"

        s = self._CODE_PATTERN.sub(stash, text)
        s = self._HEADING_PATTERN.sub(r"### \1", s)

        for i, original in enumerate(placeholders):
            s = s.replace(f"\x00PROTECTED_HEADING_{i}\x00", original)

        return s


class HarnessTagStripper:
    """Strips accidental raw harness tags (<FILE ...>, <CODE ...>, <IMAGE ...>, <AUDIO ...>, <M ...>, <call>) from generated replies."""
    name: str = "harness_tag_stripper"

    _CODE_PATTERN = re.compile(r"```[\s\S]*?```|`[^`\n]+`")
    _TAG_PATTERN = re.compile(
        r"<(FILE|CODE|IMAGE|AUDIO)\s*[^>]*>(?:</\1>)?|"
        r"<(FILE|CODE|IMAGE|AUDIO)\s*[^>]*/>|"
        r"</(?:FILE|CODE|IMAGE|AUDIO)(?:_TEXT)?>|"
        r"</?M(?:\s+\d+(?:\s*->[\d?]+)?[^>\n]*|\s+[^>\n]*)?>|"
        r"<(?:THOUGHT|CALL|OUTPUT|tool_call|call)\s*[^>]*>[\s\S]*?</(?:THOUGHT|CALL|OUTPUT|tool_call|call)>|"
        r"</?(?:THOUGHT|CALL|OUTPUT|tool_call|call)\b[^>]*>",
        re.IGNORECASE,
    )

    def transform(self, text: str) -> str:
        # Mask code fences and inline backticks so examples aren't stripped
        placeholders: list[str] = []

        def stash(m: re.Match) -> str:
            idx = len(placeholders)
            placeholders.append(m.group(0))
            return f"\x00PROTECTED_HTS_{idx}\x00"

        s = self._CODE_PATTERN.sub(stash, text)
        s = self._TAG_PATTERN.sub("", s)

        for i, original in enumerate(placeholders):
            s = s.replace(f"\x00PROTECTED_HTS_{i}\x00", original)

        return s


class SpeakerPrefixStripper:
    """Strips accidental speaker/dialogue prefixes (BananaBot:, Bot:, <M 12 ...>) from the start of replies."""
    name: str = "speaker_prefix_stripper"

    _PREFIX_PATTERN = re.compile(
        r"^(?:\s*<M\s+\d+(?:\s*->[\d?]+)?[^>\n]*>\s*|\s*(?:BananaBot|Assistant|Bot)\s*:\s*)",
        re.IGNORECASE,
    )

    def transform(self, text: str) -> str:
        return self._PREFIX_PATTERN.sub("", text)


# Default pre-configured pipeline
default_pipeline = OutputPipeline()
default_pipeline.register_transformer(InlineMathTransformer())
default_pipeline.register_transformer(CodeTagTransformer())
default_pipeline.register_transformer(HtmlTagTransformer())
default_pipeline.register_transformer(MarkdownHeadingTransformer())
default_pipeline.register_transformer(MarkdownImageTransformer())
default_pipeline.register_transformer(HarnessTagStripper())
default_pipeline.register_transformer(SpeakerPrefixStripper())
default_pipeline.register_interceptor(MarkdownTableInterceptor())


# ── Convenience Functions ─────────────────────────────────────────────

def transform_text(text: str) -> str:
    """Transform text using the default OutputPipeline (e.g. inline math -> Unicode)."""
    return default_pipeline.transform_text(text)


def encapsulate_blocks(text: str) -> str:
    """Encapsulate unfenced structures using the default OutputPipeline."""
    return default_pipeline.encapsulate_blocks(text)


def convert_inline_math_to_unicode(text: str) -> str:
    """Direct conversion of inline math to Unicode."""
    return InlineMathTransformer().transform(text)


def encapsulate_tables(text: str) -> str:
    """Direct encapsulation of raw markdown tables into ```table blocks."""
    return MarkdownTableInterceptor().encapsulate(text)
