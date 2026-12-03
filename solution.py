"""Dupaco knowledge system - entry point required by the hackathon harness.

    build() -> object with ingest(snapshot), answer(question, as_of=None), conflicts()

All logic lives in the `kb` package next to this file (see NOTES.md).
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from kb.system import KnowledgeBase  # noqa: E402


def build() -> KnowledgeBase:
    return KnowledgeBase()
