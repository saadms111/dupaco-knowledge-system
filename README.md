# Temporal knowledge system ("what's true now")

Deterministic, offline, standard-library-only Python. `solution.py` exposes `build()` -> object with
`ingest(snapshot)`, `answer(question, as_of=None)` and `conflicts()` (the hackathon contract).

    python -m unittest discover -s tests                                   # unit tests (no data needed)
    python harness/run_eval.py --submission . --eval eval/public_eval.jsonl   # from the supplied kit

No API keys or environment files are needed. The supplied snapshots are not part of this repo (see `.gitignore`).
Design, "current" rules, guardrails and trade-offs are in `NOTES.md`.
