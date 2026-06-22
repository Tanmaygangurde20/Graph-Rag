"""HTML splitter for StackOverflow question/answer bodies.

StackOverflow content is HTML containing prose paragraphs, ``<pre><code>``
code blocks, inline ``<code>`` spans, and character entities. We treat prose
and code as fundamentally different retrieval units:

  * Prose chunks become discussion and explanation.
  * Code chunks become referenceable examples.
  * The two are linked later by a ``CONTAINS_CODE`` edge in the graph.

The splitter is built on Python's stdlib ``html.parser`` — no BeautifulSoup
dependency. It maintains a small state machine that tracks whether we're
currently inside a ``<pre>`` or ``<code>`` block and routes character data
to the appropriate buffer.

A ``[CODE_BLOCK]`` sentinel is inserted into the prose stream where each code
block was extracted. This preserves positional context — the prose chunk
knows that a code example was *here*, even though the code itself lives in
a separate chunk. The sentinel is later stripped by the BM25 tokenizer.
"""

from __future__ import annotations

import html as html_mod
import re
from html.parser import HTMLParser

__all__ = ["split_html"]


CODE_TAGS = {"code", "pre"}


class _SOBodyParser(HTMLParser):
    """State machine that separates prose from code blocks.

    Tracks ``code_depth`` (how many nested ``<code>``/``<pre>`` tags we're
    inside) so nested ``<pre><code>...</code></pre>`` doesn't open/close
    spuriously.
    """

    def __init__(self) -> None:
        super().__init__()
        self.code_depth: int = 0
        self.prose_buf: list[str] = []
        self.code_buf: list[str] = []
        self.code_blocks: list[str] = []

    def handle_starttag(self, tag: str, attrs):  # type: ignore[override]
        if tag in CODE_TAGS:
            if self.code_depth == 0:
                self.code_buf = []
            self.code_depth += 1

    def handle_endtag(self, tag: str) -> None:  # type: ignore[override]
        if tag in CODE_TAGS and self.code_depth > 0:
            self.code_depth -= 1
            if self.code_depth == 0:
                block = "".join(self.code_buf).strip()
                if block:
                    self.code_blocks.append(block)
                self.prose_buf.append(" [CODE_BLOCK] ")
                self.code_buf = []

    def handle_data(self, data: str) -> None:  # type: ignore[override]
        if self.code_depth > 0:
            self.code_buf.append(data)
        else:
            self.prose_buf.append(data)


_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def split_html(s: str) -> tuple[str, list[str]]:
    """Split StackOverflow HTML into (prose, code_blocks).

    Parameters
    ----------
    s : str
        Raw HTML body (e.g., ``q["Body"]`` from the StackSample dataset).

    Returns
    -------
    prose : str
        Plain-text prose with ``[CODE_BLOCK]`` sentinels marking where code
        was extracted. Whitespace collapsed to single spaces; HTML entities
        decoded.
    code_blocks : list[str]
        Extracted code, in document order. Each entry is one ``<pre><code>``
        block (or one ``<code>`` block if not wrapped in ``<pre>``).

    On parse failure (malformed HTML), falls back to a regex tag-stripper
    that produces prose but no code blocks. This is acceptable for the
    StackOverflow corpus which is reasonably clean.

    Example
    -------
    >>> prose, codes = split_html("Use <code>pd.merge</code> as shown:<pre><code>df = pd.merge(a, b)</code></pre>")
    >>> prose
    'Use [CODE_BLOCK] as shown: [CODE_BLOCK]'
    >>> codes
    ['pd.merge', 'df = pd.merge(a, b)']
    """
    if not isinstance(s, str) or not s:
        return "", []
    decoded = html_mod.unescape(s)
    parser = _SOBodyParser()
    try:
        parser.feed(decoded)
        parser.close()
    except Exception:  # noqa: BLE001 — defensive fallback for any parser bug
        return _WS_RE.sub(" ", _TAG_RE.sub(" ", decoded)).strip(), []
    prose = "".join(parser.prose_buf)
    prose = _TAG_RE.sub(" ", prose)
    prose = _WS_RE.sub(" ", prose).strip()
    return prose, parser.code_blocks
