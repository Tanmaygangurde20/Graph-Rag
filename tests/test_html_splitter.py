"""Tests for the HTML → (prose, code_blocks) splitter."""

from graphrag.chunking.html_splitter import split_html


class TestBasicSeparation:
    def test_plain_prose(self):
        prose, codes = split_html("Just some text without code.")
        assert prose == "Just some text without code."
        assert codes == []

    def test_pre_code_extracted(self):
        prose, codes = split_html(
            "Look at this:<pre><code>x = 1</code></pre>and continue."
        )
        assert "x = 1" in codes[0]
        assert "[CODE_BLOCK]" in prose

    def test_multiple_code_blocks(self):
        html = (
            "First example:<pre><code>a = 1</code></pre>"
            "and second:<pre><code>b = 2</code></pre>end."
        )
        prose, codes = split_html(html)
        assert len(codes) == 2
        assert "a = 1" in codes[0]
        assert "b = 2" in codes[1]
        # Both sentinels should appear in prose, in order
        assert prose.count("[CODE_BLOCK]") == 2

    def test_inline_code_extracted_as_block(self):
        # Inline <code> (without <pre>) is still treated as a code block by
        # our splitter — this matches NB-01's behavior.
        prose, codes = split_html("Use <code>pd.merge</code> here.")
        assert codes == ["pd.merge"]
        assert "[CODE_BLOCK]" in prose


class TestHtmlEntities:
    def test_basic_entities_decoded(self):
        prose, _ = split_html("a &amp; b &lt; c")
        assert "a & b < c" in prose

    def test_entities_in_code_block(self):
        # Entities inside code should also be decoded
        prose, codes = split_html("<pre><code>if x &lt; 10:</code></pre>")
        assert "if x < 10:" in codes[0]


class TestWhitespaceNormalization:
    def test_multiple_spaces_collapsed(self):
        prose, _ = split_html("a    b\n\n\nc")
        assert "a b c" in prose

    def test_leading_trailing_stripped(self):
        prose, _ = split_html("   hello   ")
        assert prose == "hello"


class TestEdgeCases:
    def test_empty_string(self):
        assert split_html("") == ("", [])

    def test_none_safe(self):
        # The function accepts non-strings defensively
        assert split_html(None) == ("", [])

    def test_only_code_block(self):
        prose, codes = split_html("<pre><code>just code</code></pre>")
        assert codes == ["just code"]
        # Prose contains only the sentinel
        assert prose.strip() == "[CODE_BLOCK]"

    def test_unclosed_tag_doesnt_crash(self):
        # Malformed HTML should fall back gracefully
        prose, codes = split_html("<p>open <strong>bold without close")
        assert "open" in prose
        assert "bold" in prose


class TestNestedTags:
    def test_pre_code_nested(self):
        # The common StackOverflow pattern: <pre><code>...</code></pre>
        # Our state machine tracks depth so the inner </code> doesn't
        # prematurely close.
        prose, codes = split_html(
            "Example:<pre><code>def f():\n    return 1</code></pre>after."
        )
        assert len(codes) == 1
        assert "def f():" in codes[0]
        assert "return 1" in codes[0]
