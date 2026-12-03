"""Glue: ingest snapshots, answer questions, report conflicts."""
from __future__ import annotations

from .index import SnapIndex
from .parse import boilerplate_lines, extract_units
from .guards import check
from .qa import QAEngine

try:
    from contract import Answer, Conflict, Snapshot, Source  # type: ignore
except Exception:  # pragma: no cover
    from .contract_fallback import Answer, Conflict, Source  # type: ignore


class KnowledgeBase:
    def __init__(self):
        self.snaps: list[SnapIndex] = []
        self.engine = QAEngine(self.snaps)
        self._uid = 0
        self._conflicts = None

    def ingest(self, snapshot) -> None:
        idx = SnapIndex(len(self.snaps), snapshot.snapshot_id, snapshot.taken_on)
        drop = boilerplate_lines(snapshot.pages)
        for p in snapshot.pages:
            units, self._uid = extract_units(p.url, p.title, p.markdown, idx.snap_idx, self._uid, drop)
            idx.add_units(units)
            idx.page_text[p.url] = p.markdown
            idx.page_title[p.url] = p.title
        idx.finalize()
        self.snaps.append(idx)
        self.engine.finalize_one(idx)
        self._conflicts = None

    def answer(self, question: str, as_of=None):
        question = (question or "").strip()[:2000]
        refusal = check(question)
        try:
            if refusal:
                return Answer(text=refusal, sources=[], confident=False)
            return self.engine.answer(question, as_of)
        except Exception:   # never crash the caller: an unanswerable question gets an honest "don't know"
            return Answer(text="I couldn't find that on our website. Please contact us.", sources=[], confident=False)

    def conflicts(self):
        if self._conflicts is None:
            from .conflicts import find_conflicts
            self._conflicts = find_conflicts(self.snaps)
        return self._conflicts
