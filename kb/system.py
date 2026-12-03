"""Glue: ingest snapshots, answer questions, report conflicts."""
from __future__ import annotations

import logging

from .index import SnapIndex
from .parse import boilerplate_lines, extract_units
from .guards import check
from .qa import QAEngine
from .textutil import normalize_as_of

try:
    from contract import Answer  # type: ignore
except Exception:  # pragma: no cover
    from .contract_fallback import Answer  # type: ignore


log = logging.getLogger("kb")


class KnowledgeBase:
    def __init__(self):
        self.snaps: list[SnapIndex] = []
        self.engine = QAEngine(self.snaps)
        self._uid = 0
        self._conflicts = None

    def ingest(self, snapshot) -> None:
        if not snapshot.taken_on or len(snapshot.taken_on) < 10:
            raise ValueError(f"snapshot {snapshot.snapshot_id!r} has no ISO taken_on date")
        # Re-sent snapshot ids replace the old copy; out-of-order arrival is re-sorted by date below.
        self.snaps[:] = [s for s in self.snaps if s.snapshot_id != snapshot.snapshot_id]
        idx = SnapIndex(len(self.snaps), snapshot.snapshot_id, snapshot.taken_on[:10])
        pages = [(str(p.url), str(p.title or ""), str(p.markdown or "")) for p in snapshot.pages if getattr(p, "url", None)]
        drop = boilerplate_lines(pages)
        for url, title, md in pages:
            units, self._uid = extract_units(url, title, md, idx.snap_idx, self._uid, drop)
            idx.add_units(units)
            idx.page_text[url] = md
            idx.page_title[url] = title
        idx.finalize()
        self.snaps.append(idx)
        self.snaps.sort(key=lambda s: s.taken_on)
        for i, s in enumerate(self.snaps):
            s.snap_idx = i
        self.engine.finalize_one(idx)
        self._conflicts = None

    def answer(self, question: str, as_of=None):
        question = (question or "").strip()[:2000]
        refusal = check(question)
        try:
            if refusal:
                return Answer(text=refusal, sources=[], confident=False)
            return self.engine.answer(question, normalize_as_of(as_of))
        except Exception:   # never crash the caller, but never hide the bug either: log it and abstain
            log.exception("answer() failed for %r", question[:120])
            return Answer(text="I couldn't find that on our website. Please contact us.", sources=[], confident=False)

    def conflicts(self):
        if self._conflicts is None:
            from .conflicts import find_conflicts
            self._conflicts = find_conflicts(self.snaps)
        return self._conflicts
