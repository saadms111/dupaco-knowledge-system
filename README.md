# Dupaco knowledge system

A question-answering system over five dated crawls of Dupaco Community Credit Union's website. It is built for
Interface.ai's Knowledge Hackathon.

The site changes over time (rates move, offers end, pages disappear), so the system does four things beyond plain search:

- **Answers from the right version.** By default it uses the newest snapshot. If you ask "as of" a date, it uses the
  snapshot that was live on that date.
- **Shows its evidence.** Every answer comes with the page it used and a quote copied word for word from that page.
- **Says "I don't know".** If the site doesn't state something, it declines instead of guessing, and it never makes up
  a number.
- **Reports contradictions.** It lists places where the site disagrees with itself or changed between snapshots, and
  says which value wins.

It is plain Python (standard library only). No API keys, no network calls, no LLM, and it gives the same answer every
time.

## Run it

```bash
python -m unittest discover -s tests        # 35 tests, no data needed
```

To score it against the kit's public questions, run this from the hackathon kit folder (the snapshots live there, not in
this repo):

```bash
python harness/run_eval.py --submission <path to this repo> --eval eval/public_eval.jsonl
```

## Use it

```python
from solution import build

kb = build()
for snapshot in snapshots:      # each has snapshot_id, taken_on and pages (url, title, markdown)
    kb.ingest(snapshot)

kb.answer("What is the APY on the 17-month special certificate?")
kb.answer("What was the 12-month certificate rate?", as_of="2026-05-20")
kb.conflicts()
```

`answer()` returns the text, whether it is confident, and the sources. When it is not confident the text contains no
figures.

## How it picks an answer

1. Each page is split into table rows and text chunks, and each snapshot gets its own search index. Snapshots are never
   merged, which is what makes "as of" questions possible.
2. The question is matched against the chosen snapshot. If several pages give the same fact, the newest effective date
   wins, then the more authoritative page (rates and product pages beat news, blog and calculator pages).
3. Before answering, an evidence check makes sure the chosen text really covers what was asked. If not, the system
   declines.

A small set of guardrails runs first: prompt-injection attempts, requests for other people's private data, pasted
SSNs or card numbers, and harmful how-to requests are refused.

## Results on the public questions

| | |
|---|---|
| Accuracy | 0.9535 |
| Same answer when the question is repeated or reworded | 100% |
| Slowest answers (p95) | about 0.06 s |
| Ingesting all five snapshots | about 20 s |

Two of the 40 public questions are missed: one has no expected answer written down, and the other needs a privacy-policy
page the search doesn't reach. The hidden test set will differ, so treat these numbers as a check, not a promise.
Known weaknesses are listed in `NOTES.md`.

## Layout

| File | Role |
|---|---|
| `solution.py` | entry point, `build()` |
| `kb/system.py` | ingest ordering and the public API |
| `kb/parse.py`, `kb/index.py` | page parsing and one search index per snapshot |
| `kb/query.py`, `kb/qa.py`, `kb/intents.py` | question analysis, snapshot choice, answer selection, evidence check |
| `kb/cite.py` | word-for-word quotes |
| `kb/conflicts.py` | contradiction detectors |
| `kb/guards.py` | refusals before any search |
| `tests/test_kb.py` | tests on a small made-up site |
| `NOTES.md` | approach, rules, trade-offs |

## What is not in this repo

The supplied website snapshots are not included, because they were shared for this event only. The project needs no
API keys or environment files, and `.gitignore` keeps both, along with the snapshots, out of version control.
