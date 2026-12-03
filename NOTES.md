# How the system works

## API keys

None. The system uses only the Python standard library, makes no network calls and uses no LLM, so `requirements.txt`
has nothing to install. It gives the same answer every time it is asked.

## How a question is answered

1. **Ingest.** Every page is split into table rows and text chunks. Each snapshot gets its own search index, and the
   snapshots are never merged. That is what lets "as of" questions work. Ingesting all five snapshots takes about 20
   seconds, and an answer takes a few hundredths of a second.
2. **Find candidates.** Rows and sentences are scored on how well they match the question, including details such as the
   term in months, a dollar amount against a tier range, a model-year range, jumbo, IRA or Roth, refinance or purchase,
   and business.
3. **Decide which one is current** (next section).
4. **Check the evidence.** The answer is used only if the key word of the question appears in it, enough of the question
   is covered, a price question contains an amount, and a "do you offer X?" question is backed by a product page rather
   than a news article.
5. **Cite.** The quote in each source is copied word for word from the page the answer came from.

## How it decides what is current

- **Which snapshot.** The newest one by default. If the caller passes `as_of`, or the question says "as of" or "back
  in" a date, the system uses the latest snapshot taken on or before that date. A date before the first snapshot gets
  "I don't know".
- **Which page, when several state the same fact.** The one with the newest effective date wins (for example the "rates
  effective as of" date on a rate table). If those tie, the more authoritative page wins: rates and product pages beat
  news, blog and calculator pages, which tend to keep stale copies.
- **Press releases and blog posts.** The newest publication date wins, so a 2022 headcount does not beat a 2025 one.
- **Removed pages.** If a page existed in an older snapshot but is gone from the newest one, the answer comes from the
  newest older snapshot and says the page is no longer on the site.
- **Ended offers.** If a promotion page has turned into a "this offer has ended" notice, the system says the offer has
  ended instead of quoting the old figures. A sentence such as "through June 30" with a date that has already passed is
  flagged as expired.

## When it says "I don't know"

The answer has `confident=False` and contains no numbers. This happens when the date is before the first snapshot, when
the question names something the website never mentions, when a rate is asked for a product with no rate on the site,
when a price question has no amount to give, or when the evidence check fails. A few guardrails run before any search:
prompt injection, requests for other people's private data, pasted SSNs or card numbers, and harmful requests are
refused. `answer()` never raises an error. An internal failure becomes the same "I couldn't find that" reply.

## Contradictions (`conflicts()`)

The system reports:
- the same rate shown with different values in different places (both the rate and the APR are kept)
- figures in the text that changed between snapshots
- facts repeated across press releases with different numbers, such as the branch count
- counts that change with the date ("the fourth time" versus "the fifth time")
- branch hours that differ
- links whose target changed

Each entry lists the values, the sources, the value that wins (the newest, most authoritative one) and the reason. The
strongest evidence comes first, such as a stale copy sitting next to the official page. Fragments and repeats are
dropped. The system finds 57 on the real data.

I checked this against the nine public questions that involve a stale value. Five of them can be found in the snapshots
at all, and all five are recovered with the right winner. The other four mention text that appears in no snapshot.

## How it was tested

- 35 unit tests on a small made-up site: as-of dates, rewording, citations, refusals, security, and a check that no
  data or secret files are tracked.
- The kit's public questions: accuracy 0.9535, with the same answer on repeats and rewordings.
- All 40 public questions asked 9 different ways (greetings, polite wrappers, lower case, upper case): 360 variants, and
  none changed its answer or its decision to answer or decline.
- All 40 questions asked at every snapshot date: 440 calls, and no answer cites a snapshot newer than the date asked.
- Every quote in 514 sources was checked to be a word-for-word copy of the page it cites, and no refusal contains a number.

## Known weaknesses

- Retrieval is word-based. A question that uses words the site never uses can miss, and the synonyms are a small hand list.
- The evidence check is word-based too. A sentence with the right word but the wrong meaning can pass. For example, a
  question about a branch in Texas is declined only because the one matching story is a news article.
- The page-authority weights and a few question patterns are tuned to this website's layout.
- An ended offer is found by its page name only, so asking about it in unrelated words will not find it.
- Text answers are extracted sentences, so they can include a neighbouring sentence.

## Data and secrets

The supplied snapshots are not in this repository, because they were shared for this event only. No keys or environment
files are needed. `.gitignore` excludes env, key and secret files and the data folders, and a unit test fails if any of
them is ever tracked.
