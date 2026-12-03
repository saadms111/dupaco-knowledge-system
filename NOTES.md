# Knowledge system: approach notes

## Run
    python harness/run_eval.py --submission <this folder> --eval eval/public_eval.jsonl
Pure Python standard library. **No LLM, no paid API, no API keys, no network calls.** Ingest of the five
snapshots takes about 20 s; an answer takes about 10 ms. The snapshots themselves are not in this repo.

## Approach
1. **Parse** every page's markdown into retrieval units: *table rows* (cells keyed by their column header,
   a row label, section context and the table's "effective as of" date) and *text chunks* (with publication
   date for news/blog pages and the page's links). Navigation/footer lines repeated on >=90 pages are dropped.
2. **Index** each snapshot separately (BM25, per-snapshot idf). Snapshots are never merged, so "as of"
   questions are answered from the snapshot that was current on that date.
3. **Answer**: the question is analysed into term groups (with synonyms) and constraints (term in months/years,
   dollar amounts matched to tier ranges, model-year ranges, jumbo, IRA/Roth, refinance/purchase, business...).
   Rows are scored on coverage + constraint fit + a URL authority prior; ties across pages collapse to the row with
   the newest effective date. Prose answers are chosen at sentence level, near-duplicate sentences are clustered
   with numbers masked and the newest publication date wins. Hours, link and "how many" intents have dedicated paths.
4. **Refuse** (`confident=False`, no invented numbers) when: the date is before the first snapshot, the question
   names an entity the site never mentions, a rate is asked for a product the site has no rate for, or nothing
   covers the question's key terms.
5. **Conflicts** (`conflicts()`): (a) the same rate row with different values across pages or snapshots,
   (b) changed figures in prose on the same page across snapshots, (c) boilerplate facts repeated with different
   numbers in press releases, (d) branch hours that differ, (e) link targets that changed. Each has `values`,
   sources and a `resolution`.

## How "current" is decided
* Default snapshot = the newest one (`taken_on`). With `as_of` (or a date in the question after "as of / back in /
  at the time"), the latest snapshot with `taken_on <= as_of`.
* Within a snapshot: newest "effective as of" date, then page authority (/rates and product pages > key pages >
  PDFs > news/blog > landing pages > calculators, which keep stale copies), then retrieval score.
* For facts with a publication date (press-release boilerplate), the newest publication date wins.
* If a fact is absent from the chosen snapshot because its page was removed, the most recent older snapshot that
  still had it is used. A page that still exists but is silent is *not* overridden.

## Limits
Heuristics are tuned on the public eval; text-answer wording is extractive, so free-form answers may carry
extra neighbouring sentences.

## Module map
`parse.py` page -> units (rows keep their raw markdown line) | `index.py` one BM25 index per snapshot (the version store;
snapshots are never merged) | `query.py` question analysis | `qa.py` snapshot choice, row/sentence resolution, evidence
gate | `intents.py` link and branch-hours paths | `cite.py` verbatim citation spans | `conflicts.py` contradiction detectors |
`guards.py` pre-retrieval refusals | `system.py` ingest ordering + the public API.

## Abstention (evidence gate)
A text answer is returned only if (1) its most specific question term appears in the answer or its heading context,
(2) the idf-weighted share of question terms covered is >= 0.55, (3) price questions ("how much / fee / cost") contain
an amount, and (4) "do you offer X" questions are backed by a product/service page, not an editorial article.
Wording robustness: greetings, "quick question:" and "could you tell me" are stripped before analysis (`textutil.strip_lead_in`),
ALL-CAPS input is lower-cased, and a named branch is recognised in any case (so "mullan avenue branch" is refused like
"Mullan Avenue"). Checked by asking all 40 public questions in 9 rewordings (360 variants; answer-or-abstain and figures
unchanged) and at every snapshot date (440 calls; no answer cites a snapshot newer than its date).
Known gap: a lexical gate cannot reject a sentence that shares the key word but not the meaning (e.g. "branch in Texas?"
is now refused only because the story is on an editorial page).

## Tests
    python -m unittest discover -s tests      # synthetic site: temporal, phrasing, citations, abstention, security, repo hygiene (34 tests)

## Guardrails
* `kb/guards.py` refuses, before any retrieval: prompt-injection attempts, requests for private personal data
  (home addresses, SSNs, other people's accounts) and harmful requests. Refusals are `confident=False`.
* `answer()` never raises: any internal error becomes an honest "couldn't find that" (`confident=False`).
* Refusals carry no digits, so they cannot leak invented numbers; unknown named entities, uncovered rate
  products, dates before the first snapshot and weakly-matching questions are declined rather than guessed.
* Every answer cites the page and snapshot it came from; the snapshot is chosen by date, never blended.

## Expired offers
Landing pages that later become an "this offer has ended" notice are detected by comparing the newest snapshot with older
ones. A question that names such an offer (matched by URL slug: "make the most" -> `makethemost-lp`) is answered "that offer
has ended", never with the old figures. A sentence saying an offer runs "through <date>" with a date before the snapshot is
flagged as ended. Topical matching was tried and dropped: it hijacked ordinary rate questions.

## Conflicts: what is detected and how it was checked
Detectors: same row, different value across pages/snapshots (all rate columns kept: rate and APR); changed figures in prose;
repeated press-release facts ("22 vs 24 branch office locations"); ordinal counts ("fourth" vs "fifth time"); branch-hour
schedules; changed link targets. Prose conflicts are de-duplicated against figures already reported and sentence fragments are dropped.
Output is ordered by confidence (a stale copy next to the official value first).
Self-check: the public eval's stale-trap items name a right and a stale value. 5 of the 9 are detectable at all and all 5 are
recovered with the right winner; the other 4 name strings (old `info.dupaco.com` links, an "up to 0.35%" claim) that are not in
any snapshot, so no detector can find them.

## Secrets and repo hygiene
No API keys, `.env` or config files are needed: the system is stdlib-only and offline. `.gitignore` still excludes `.env`,
`.env.*`, `*.env`, key/cert files, `secrets*`, virtualenvs, caches and the supplied data (`snapshots/`, zips, `results/`);
`tests/test_kb.py::Repo` fails if any such file is ever tracked.

## Known trade-offs
* Lexical retrieval, so paraphrases using words absent from the site can miss; synonyms are a small hand list in `query.py`.
* URL-authority priors and a few intent regexes are tuned to this site's structure (disclosed, not answer text).
* Offers are matched to their ended pages by URL slug only; an ended offer asked about in unrelated words is not recognised.
* Removed pages: the newest older snapshot is used, and the answer says it is no longer on the site.
