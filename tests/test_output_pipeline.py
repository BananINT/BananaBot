"""
test_output_pipeline.py — Unit tests for extensible output normalization,
inline math conversion, and raw table encapsulation.
"""
from __future__ import annotations

from bananabot.rendering.output_pipeline import (
    InlineMathTransformer,
    MarkdownTableInterceptor,
    OutputPipeline,
)


def test_inline_math_greek_symbols():
    text = r"Values: $\alpha = 0.05$, $\beta \approx 1.2$, $\gamma < 3$, $\pi \approx 3.14$, $\Omega = 100$"
    res = InlineMathTransformer().transform(text)
    assert "α = 0.05" in res
    assert "β ≈ 1.2" in res
    assert "γ < 3" in res
    assert "π ≈ 3.14" in res
    assert "Ω = 100" in res


def test_inline_math_operators_and_relations():
    text = r"Given $a \le b$, $c \ge d$, $x \ne y$, $p \pm q$, $u \times v \div w$"
    res = InlineMathTransformer().transform(text)
    assert "a ≤ b" in res
    assert "c ≥ d" in res
    assert "x ≠ y" in res
    assert "p ± q" in res
    assert "u × v ÷ w" in res


def test_inline_math_superscripts_and_subscripts():
    text = r"Formula: $x^2 + y^2 = z^2$ and $x^{2n}$ with $a_i \le b_{k}$ and $x_0$"
    res = InlineMathTransformer().transform(text)
    assert "x² + y² = z²" in res
    assert "x²ⁿ" in res
    assert "aᵢ ≤ bₖ" in res
    assert "x₀" in res


def test_inline_math_fractions_and_roots():
    text = r"We have $\frac{1}{2}$ and $\frac{a + b}{c}$ and $\sqrt{x}$"
    res = InlineMathTransformer().transform(text)
    assert "1/2" in res
    assert "(a + b)/c" in res
    assert "√(x)" in res


def test_inline_math_set_and_logic():
    text = r"If $x \in A$ and $A \subseteq B$, then $\forall y \exists z$ such that $y \to z$"
    res = InlineMathTransformer().transform(text)
    assert "x ∈ A" in res
    assert "A ⊆ B" in res
    assert "∀ y ∃ z" in res
    assert "y → z" in res


def test_currency_is_strictly_protected():
    text = "The item costs $50, or between $10 and $20. I gave $100.00 for it."
    res = InlineMathTransformer().transform(text)
    assert res == text


def test_code_blocks_and_display_math_protected():
    text = (
        "Inline code `$x^2$` must be kept.\n"
        "```python\n"
        "val = '$y^2$'\n"
        "```\n"
        "Display math:\n"
        "$$\n"
        r"\int x^2 dx" "\n"
        "$$\n"
        "Real math: $z^2 = 4$."
    )
    res = InlineMathTransformer().transform(text)
    assert "`$x^2$`" in res
    assert "val = '$y^2$'" in res
    assert r"\int x^2 dx" in res
    assert "z² = 4" in res


def test_markdown_table_interceptor_detection_and_encapsulation():
    interceptor = MarkdownTableInterceptor()
    raw = (
        "Here is the data:\n"
        "| Name | Score |\n"
        "| :--- | ---: |\n"
        "| Alice | 95 |\n"
        "| Bob | 82 |\n"
        "\n"
        "End of report."
    )
    assert interceptor.can_intercept(raw) is True
    encapsulated = interceptor.encapsulate(raw)
    assert "```table\n| Name | Score |\n| :--- | ---: |\n| Alice | 95 |\n| Bob | 82 |\n```" in encapsulated
    assert "Here is the data:\n" in encapsulated
    assert "End of report." in encapsulated


def test_table_interceptor_ignores_already_fenced_tables():
    interceptor = MarkdownTableInterceptor()
    fenced = (
        "```markdown\n"
        "| Name | Score |\n"
        "| --- | --- |\n"
        "| Alice | 95 |\n"
        "```"
    )
    encapsulated = interceptor.encapsulate(fenced)
    assert encapsulated == fenced
    assert "```table" not in encapsulated


def test_output_pipeline_extensibility():
    pipeline = OutputPipeline()

    class CustomShoutingTransformer:
        name = "shouting"
        def transform(self, text: str) -> str:
            return text.replace("banana", "BANANA!")

    class CustomCSVInterceptor:
        name = "csv_to_table"
        def can_intercept(self, text: str) -> bool:
            return "CSV:" in text
        def encapsulate(self, text: str) -> str:
            return text.replace("CSV:", "```table\n[CSV TABLE]\n```")

    pipeline.register_transformer(CustomShoutingTransformer())
    pipeline.register_interceptor(CustomCSVInterceptor())

    res_text = pipeline.transform_text("I love banana trees.")
    assert res_text == "I love BANANA! trees."

    res_block = pipeline.encapsulate_blocks("Here is CSV:\n1,2,3")
    assert "```table\n[CSV TABLE]\n```" in res_block


def test_harness_tag_stripper():
    from bananabot.rendering.output_pipeline import default_pipeline

    raw_text = (
        "29/09/2026 12:55\n"
        "<FILE cosmic_playground.html></FILE>\n\n"
        "Le voilà — Cosmic Playground.\n"
        "<IMAGE sample.png/>"
    )
    cleaned = default_pipeline.transform_text(raw_text)
    assert "<FILE cosmic_playground.html></FILE>" not in cleaned
    assert "<IMAGE sample.png/>" not in cleaned
    assert "Le voilà — Cosmic Playground." in cleaned


def test_code_tag_transformer_converts_code_tags():
    from bananabot.rendering.output_pipeline import default_pipeline

    text = "Here is the code:\n<CODE python>\ndef foo():\n    return 42\n</CODE>\nDone!"
    cleaned = default_pipeline.transform_text(text)
    assert "```python\ndef foo():\n    return 42\n```" in cleaned
    assert "<CODE" not in cleaned
    assert "</CODE>" not in cleaned


def test_code_tag_transformer_without_language():
    from bananabot.rendering.output_pipeline import default_pipeline

    text = "<CODE>\nx = 1\n</CODE>"
    cleaned = default_pipeline.transform_text(text)
    assert "```\nx = 1\n```" in cleaned


def test_code_tag_transformer_protects_inline_and_fenced_blocks():
    from bananabot.rendering.output_pipeline import default_pipeline

    text = (
        "Inline `<CODE>` should stay as-is.\n"
        "```markdown\n"
        "Example: <CODE python>print(1)</CODE>\n"
        "```\n"
        "Real tag:\n"
        "<CODE bash>\necho hi\n</CODE>"
    )
    cleaned = default_pipeline.transform_text(text)
    assert "`<CODE>`" in cleaned
    assert "Example: <CODE python>print(1)</CODE>" in cleaned
    assert "```bash\necho hi\n```" in cleaned


def test_code_tag_stripper_removes_empty_or_stray_tags():
    from bananabot.rendering.output_pipeline import default_pipeline

    text = "Intro\n<CODE></CODE>\n<CODE python></CODE>\n</CODE>\nOutro"
    cleaned = default_pipeline.transform_text(text)
    assert "<CODE" not in cleaned
    assert "</CODE>" not in cleaned
    assert "Intro" in cleaned
    assert "Outro" in cleaned


def test_markdown_image_transformer():
    from bananabot.rendering.output_pipeline import default_pipeline

    text = "Look at this: ![cute dog](https://example.com/dog.png) and ![](https://example.com/cat.png)"
    res = default_pipeline.transform_text(text)
    assert "[cute dog](https://example.com/dog.png)" in res
    assert "<https://example.com/cat.png>" in res
    assert "![" not in res


def test_markdown_image_transformer_protects_code_blocks():
    from bananabot.rendering.output_pipeline import default_pipeline

    text = "Code block:\n```markdown\n![keep](https://example.com/pic.png)\n```\n`![keep2](url)`"
    res = default_pipeline.transform_text(text)
    assert "![keep](https://example.com/pic.png)" in res
    assert "`![keep2](url)`" in res


def test_html_tag_transformer():
    from bananabot.rendering.output_pipeline import default_pipeline

    text = "Here is <b>bold</b>, <i>italic</i>, and <code>print(1)</code>.<br><div>New line</div>"
    res = default_pipeline.transform_text(text)
    assert "**bold**" in res
    assert "*italic*" in res
    assert "print(1)" in res
    assert "<b>" not in res
    assert "<div>" not in res


def test_html_tag_transformer_preserves_discord_tags():
    from bananabot.rendering.output_pipeline import default_pipeline

    text = "Hello <@123456789> in <#987654321> at <t:1234567890:R>"
    res = default_pipeline.transform_text(text)
    assert res == text


def test_expanded_harness_tag_stripper():
    from bananabot.rendering.output_pipeline import default_pipeline

    text = (
        "<M 12 BananaBot>Actual response here</M>\n"
        "<THOUGHT>internal thought</THOUGHT>\n"
        "<call:weather city='Paris'>fake call</call>\n"
        "<tool_call>search</tool_call>\n"
        "<IMAGE picture.png/>\n"
        "<FILE notes.txt></FILE>"
    )
    res = default_pipeline.transform_text(text)
    assert "Actual response here" in res
    assert "<M" not in res
    assert "</M>" not in res
    assert "<THOUGHT>" not in res
    assert "internal thought" not in res
    assert "<call" not in res
    assert "<tool_call>" not in res
    assert "<IMAGE" not in res
    assert "<FILE" not in res


def test_speaker_prefix_stripper():
    from bananabot.rendering.output_pipeline import default_pipeline

    samples = [
        ("BananaBot: Here is the answer.", "Here is the answer."),
        ("assistant: Sure thing!", "Sure thing!"),
        ("Bot: Done.", "Done."),
        ("<M 42 ->3 BananaBot> Hello there!", "Hello there!"),
    ]
    for raw, expected in samples:
        assert default_pipeline.transform_text(raw).strip() == expected


def test_markdown_heading_transformer_clamps_h4_to_h3():
    from bananabot.rendering.output_pipeline import default_pipeline

    text = (
        "🔥 TUTO ULTIME : Installer un projet GitHub via les Releases (la méthode Pro)\n"
        "Pourquoi ? Parce que le code source brut, c'est pour les geeks.\n\n"
        "#### 1. Va sur la page du projet\n"
        "Exemple : github.com/BadKiko/Arachnel\n\n"
        "#### 2. Choisis la dernière version\n"
        "Regarde les releases récentes.\n\n"
        "#### 3. Télécharge le bon fichier\n"
        ".exe → Windows"
    )
    res = default_pipeline.transform_text(text)
    assert "### 1. Va sur la page du projet" in res
    assert "### 2. Choisis la dernière version" in res
    assert "### 3. Télécharge le bon fichier" in res
    assert "####" not in res


def test_markdown_heading_transformer_clamps_deep_headings():
    from bananabot.rendering.output_pipeline import default_pipeline

    text = (
        "# Level 1\n"
        "## Level 2\n"
        "### Level 3\n"
        "#### Level 4\n"
        "##### Level 5\n"
        "###### Level 6\n"
    )
    res = default_pipeline.transform_text(text)
    assert "# Level 1" in res
    assert "## Level 2" in res
    assert "### Level 3" in res
    assert "### Level 4" in res
    assert "### Level 5" in res
    assert "### Level 6" in res
    assert "####" not in res
    assert "#####" not in res
    assert "######" not in res


def test_markdown_heading_transformer_protects_code_blocks_and_inline_code():
    from bananabot.rendering.output_pipeline import default_pipeline

    text = (
        "Outside heading:\n"
        "#### Real Section\n\n"
        "```python\n"
        "#### This is a comment banner ####\n"
        "x = 10\n"
        "```\n\n"
        "Also see `#### inline_code` here."
    )
    res = default_pipeline.transform_text(text)
    assert "### Real Section" in res
    assert "```python\n#### This is a comment banner ####\nx = 10\n```" in res
    assert "`#### inline_code`" in res


def test_html_tag_transformer_headings():
    from bananabot.rendering.output_pipeline import default_pipeline

    text = "<h1>Main</h1>\n<h2>Sub</h2>\n<h4>Deep</h4>"
    res = default_pipeline.transform_text(text)
    assert "# Main" in res
    assert "## Sub" in res
    assert "### Deep" in res




