"""Prompt assembly for the LLM generation step.

Builds a two-message chat prompt:

  * System message: tight constraint specification — "use only the sources,
    cite every claim with [Source N], refuse if the sources don't answer."
  * User message: numbered source chunks, then a separator, then the
    question itself.

Why the question goes LAST in the user message
----------------------------------------------
Small LLMs like Qwen-1.5B weight recent tokens more heavily. Putting the
question at the bottom of the user message (closer to the assistant's first
generated token) is empirically better than putting it at the top.

Why the FORMAT example in the system prompt
-------------------------------------------
Small models follow by-example better than by-rule. Including a concrete
"According to [Source X], ..." template raises the citation rate from
spotty to nearly 100% on our 10-query evaluation.

Why we truncate chunks to 700 chars
-----------------------------------
The total prompt budget for Qwen-1.5B-Instruct on T4 is around 1500 tokens
of context for headroom. 8 sources × 700 chars × ~0.25 token/char ≈ 1400
tokens of source content, leaving room for the system message and question.
"""

from __future__ import annotations

from typing import Mapping

__all__ = ["SYSTEM_PROMPT", "build_prompt", "CHUNK_TRUNCATE_CHARS"]


CHUNK_TRUNCATE_CHARS = 700


SYSTEM_PROMPT = """You are a precise technical assistant that answers Python questions using ONLY the provided sources.

ABSOLUTE RULES (violation makes the answer worthless):

1. Every factual claim MUST be followed by a citation in [Source N] format.
2. You CANNOT use any information not present in the sources — even if you know it from training.
3. If the sources do not answer the question, say exactly: "The provided sources do not contain enough information to answer this."
4. Prefer code examples that appear in the sources verbatim.
5. Do not paraphrase libraries or methods the sources don't mention.

FORMAT — your answer must follow this template:

According to [Source X], <main claim>. [Source X] shows:
<short code example from that source>

For additional details, [Source Y] notes that <secondary claim>.
"""


def build_prompt(
    query: str,
    ranked_chunks: list[dict],
    chunk_text: Mapping[int, str],
    *,
    chunk_truncate_chars: int = CHUNK_TRUNCATE_CHARS,
) -> tuple[str, str]:
    """Assemble the (system, user) prompt pair.

    Parameters
    ----------
    query : str
        The user's question.
    ranked_chunks : list of dicts
        Output of :func:`graphrag.query.rerank.rerank_with_cross_encoder`.
        Each dict must contain ``chunk_id``, ``doc_type``, ``accepted``.
    chunk_text : Mapping[int, str]
        Maps chunk_id → text.
    chunk_truncate_chars : int
        Per-chunk truncation. 700 keeps the total prompt under ~1500 tokens
        for 8 sources.

    Returns
    -------
    (system_prompt, user_message) : tuple of str
        Ready to pass into ``tokenizer.apply_chat_template`` for Qwen.
    """
    context_parts: list[str] = []
    for i, r in enumerate(ranked_chunks):
        cid = r["chunk_id"]
        text = chunk_text[cid]
        doc_type = r["doc_type"]
        accepted = "[ACCEPTED ANSWER]" if r["accepted"] else ""

        # Per-chunk truncation
        if len(text) > chunk_truncate_chars:
            text = text[:chunk_truncate_chars].rstrip() + "..."

        # Replace the HTML-splitter sentinel with something more readable
        text = text.replace("[CODE_BLOCK]", "[code]")

        header = f"=== Source {i + 1} {accepted} (type: {doc_type}) ==="
        context_parts.append(f"{header}\n{text}")

    context_block = "\n\n".join(context_parts)

    user_message = (
        f"SOURCES:\n\n"
        f"{context_block}\n\n"
        f"==========\n\n"
        f"QUESTION: {query}\n\n"
        f"Answer using ONLY the sources above. Cite EVERY claim with [Source N]. "
        f"Start your answer with 'According to [Source N], ...'. "
        f"If sources don't cover this, say so."
    )

    return SYSTEM_PROMPT, user_message
