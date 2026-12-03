"""Provenance: map a cleaned sentence back to the exact span of the page's original markdown."""
from __future__ import annotations

import re

MAX_QUOTE = 400


def literal_span(markdown: str, sentence: str, maxlen: int = MAX_QUOTE) -> str:
    """Smallest substring of `markdown` whose alphanumeric content equals `sentence`'s.

    Cleaned sentences drop markup (links, bold, table pipes), so a plain `in` test fails; comparing
    alphanumerics only and mapping back to offsets gives a quote that is a verbatim slice of the page.
    Returns "" when the sentence is not in the page (callers then cite the page without a quote)."""
    key = re.sub(r"[^a-z0-9]", "", sentence.lower())
    if len(key) < 8 or not markdown:
        return ""
    skip = set()                                   # link / image destinations are not visible text
    for m in re.finditer(r"\]\([^)\s]*(?:\s+\"[^\"]*\")?\)", markdown):
        skip.update(range(m.start() + 1, m.end()))
    flat, offs = [], []
    for i, ch in enumerate(markdown):
        c = ch.lower()
        if i not in skip and c.isalnum() and c.isascii():
            flat.append(c)
            offs.append(i)
    pos = "".join(flat).find(key)
    if pos < 0:
        return ""
    start, end = offs[pos], offs[pos + len(key) - 1] + 1
    return markdown[start:end][:maxlen]
