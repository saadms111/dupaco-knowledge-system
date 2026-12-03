"""Question answering over the snapshot indexes.

Pipeline (deterministic, no network / no LLM):
  1. pick the snapshot that was current on `as_of` (default: newest)
  2. analyse the question -> weighted term groups + hard constraints (term, tier amount, model year, ...)
  3. retrieve table rows / text with BM25, re-score with constraints and an authority prior
  4. resolve duplicates (same fact on several pages) by effective date, then publication date, then authority
  5. compose a short answer that states only the matching tier(s); say "not listed" when unsupported
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

from .index import SnapIndex
from .parse import Unit, url_path
from .cite import MAX_QUOTE, literal_span
from .textutil import DATE_LONG, STOP, parse_as_of_from_text, stem, strip_lead_in, tokenize

try:  # contract types live in the harness; fall back to local copies so the module is importable anywhere
    from contract import Answer, Source  # type: ignore
except Exception:  # pragma: no cover
    from .contract_fallback import Answer, Source  # type: ignore

from .query import url_tokens_of
from .query import (
    GENERIC, LIGHT, MONTH_RE, QInfo, QUALIFIER, STRUCT, _toks_all, analyze, jaccard, masked, norm_label, num_of, row_model_range, row_range, row_terms, split_sentences, url_tokens,
)
from .intents import IntentMixin


AS_OF_RE = re.compile(r"\bas of\b|\bback in\b|\bat the time\b|\b(was|were|did)\b.*\b(on|in)\b\s+(\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2}|[A-Z][a-z]+\.?\s+(\d{1,2},?\s+)?\d{4})", re.I)
MONTH_NAMES = {"january","february","march","april","june","july","august","september","october","november","december"}


class QAEngine(IntentMixin):
    def __init__(self, snaps: list[SnapIndex]):
        self.snaps = snaps
        self.vocab_all: set[str] = set()
        self.row_vocab: set[str] = set()
        self.debug = None          # set to a list to collect candidate traces (developer aid)

    def finalize_one(self, idx):
        self.vocab_all |= set(idx.post)
        for u in idx.units:
            if u.kind == "row":
                self.row_vocab |= set(u.toks) | set(tokenize(u.ctx))

    # -- snapshot selection
    def pick_snapshot(self, as_of: str | None) -> SnapIndex | None:
        if not as_of:
            return self.snaps[-1]
        best = None
        for s in self.snaps:
            if s.taken_on <= as_of[:10]:
                best = s
        return best

    # -- coverage of the question's term groups by a token set (primary 1.0, synonym 0.6)
    def _cov(self, qi: QInfo, idx: SnapIndex, toks: set, groups=None) -> float:
        groups = groups if groups is not None else qi.groups
        tot = got = 0.0
        for g in groups:
            w = idx.idf.get(g[0], 0.0) or 2.5
            if g[0] in LIGHT:
                w *= 0.3
            tot += w
            if g[0] in toks:
                got += w
            elif any(a in toks for a in g[1:]):
                got += 0.6 * w
        return got / tot if tot else 0.0

    # -- row constraint scoring
    def _rows_adjust(self, qi: QInfo, u: Unit) -> float:
        adj = 0.0
        low = (u.label + " " + u.ctx).lower()
        if qi.terms:
            rt = row_terms(u.label) or row_terms(u.ctx)
            if rt:
                adj += 0.5 if (rt & qi.terms) else -1.2
        rg = row_range(u.label)
        if qi.amounts and rg:
            inside = [a for a in qi.amounts if rg[0] <= a <= rg[1] + 0.99]
            if inside:
                adj += 0.6 + 0.2 * len(inside)
                if rg[1] != math.inf and rg[0] == 0.0:       # '$X or less' tiers: prefer the tightest one
                    adj += 0.3 / (1 + math.log10(max(rg[1], 10)))
            else:
                adj -= 1.2
        if qi.years:
            mr = row_model_range(u.label)
            if mr:
                adj += 0.8 if any(mr[0] <= y <= mr[1] for y in qi.years) else -1.2
        is_jumbo = "jumbo" in low
        if qi.jumbo:
            adj += 0.5 if is_jumbo else -0.8
        elif is_jumbo:
            adj -= 0.5
        is_ira = bool(re.search(r"\b(roth|traditional|ira)\b", low))
        if qi.ira:
            if is_ira:
                adj += 0.3
                if qi.roth and "roth" in low:
                    adj += 0.5
                if qi.trad and "traditional" in low:
                    adj += 0.5
                if qi.roth and "traditional" in low and "roth" not in low:
                    adj -= 0.5
        elif is_ira:
            adj -= 0.8
        is_refi = "refinance" in low
        if qi.refi:
            adj += 0.4 if is_refi else -0.4
        elif is_refi:
            adj -= 0.4
        path = url_path(u.url)
        is_biz = path in ("/business-rates",) or path.startswith("/business") or "business" in low
        if qi.business:
            adj += 0.5 if is_biz else -0.3
        elif is_biz and not qi.listy:
            adj -= 0.5
        if "intro" in low and not qi.intro:
            adj -= 0.6
        if re.search(r"relief|program|special offer|promo", low) and not re.search(r"relief|program|promo", qi.lower):
            adj -= 0.5
        if qi.special:
            adj += 0.3 if "special" in low else -0.3
        elif "special" in low:
            adj -= 0.3
        if "savings" in qi.words and not (qi.words & QUALIFIER) and u.label.lower().startswith("share savings"):
            adj += 0.35
        
        return adj

    @staticmethod
    def _hdr(u: Unit):
        return tuple(sorted(k for k in u.cells if not k.startswith("_")))

    @staticmethod
    def _vals(u: Unit):
        return tuple(sorted((k, v) for k, v in u.cells.items() if not k.startswith("_")))

    def _dedupe_rows(self, rows):
        """Collapse the same fact seen on several pages; newest effective date wins, then score, then authority."""
        groups: dict[tuple, list] = defaultdict(list)
        for s, u in rows:
            groups[(norm_label(u.label), self._hdr(u))].append((s, u))
        out = []
        for key, members in groups.items():
            members.sort(key=lambda su: (su[1].eff or "", round(su[0], 2), su[1].prior), reverse=True)
            win = members[0]
            same = [u for _, u in members if self._vals(u) == self._vals(win[1])]
            conflicted = len({self._vals(u) for _, u in members}) > 1
            out.append((win[0], win[1], same, conflicted, members))
        return out

    # -- main entry
    def answer(self, question: str, as_of: str | None = None) -> Answer:
        a = self._answer1(question, as_of, None)
        if not as_of and self.snaps:
            live = any(src.url.rstrip("/").endswith("-lp") and not self._gone_or_ended(src.url) for src in a.sources)
            if not live:
                ended = self._ended_offer_answer(analyze(question))
                if ended:
                    return ended
        if a.confident or not self.snaps:
            return a
        # Not on the page set of the chosen snapshot: a fact that was published earlier and later
        # dropped (page removed) is still the newest thing the site said about it.
        asof_src = as_of
        if not asof_src and AS_OF_RE.search(question):
            asof_src = parse_as_of_from_text(question)
        cur = self.pick_snapshot(asof_src)
        start = self.snaps.index(cur) if cur is not None else None
        if start is None or "far back" in a.text:
            return a
        for k in range(start - 1, -1, -1):
            b = self._answer1(question, None, self.snaps[k])
            if b.confident and b.sources and all(self._gone_or_ended(src.url) for src in b.sources):
                gone = (f"(This offer has ended: the page was last live on our website as of {self.snaps[k].taken_on} and is no longer available.)"
                        if all(src.url in self.snaps[-1].page_text for src in b.sources) else
                        f"(Last published on our website as of {self.snaps[k].taken_on}; this page is no longer on the site, so it may be out of date.)")
                return Answer(text=f"{b.text} {gone}", sources=b.sources, confident=True,
                              conflict_note=b.conflict_note or "Source page was removed or replaced by an 'offer has ended' notice.")
        return a

    STATE_RE = re.compile(r"\b(still|anymore|ended|expired|available|current(ly)?|valid|running)\b", re.I)
    PROMO_RE = re.compile(r"\b(promo|promotion|promotional|bonus|special|deal|campaign|limited[- ]time|cash back|sign[- ]?up|offers|(the|this|that|an?|new|special|current|latest|any|\$\d+( \w+)?) offer)\b", re.I)
    ENDED_RE = re.compile(r"this offer has (ended|expired)|offer (has )?expired|no longer available", re.I)

    def _gone_or_ended(self, url: str) -> bool:
        """True when the newest snapshot no longer has the page, or the page is now just an 'offer ended' notice."""
        md = self.snaps[-1].page_text.get(url)
        return md is None or bool(self.ENDED_RE.search(md[:1500]))

    def _ended_offers(self):
        """{url: (older snapshot, tokens)} for pages that used to describe an offer and are now an 'offer ended' notice."""
        if getattr(self, "_ended_cache", None) is None or self._ended_n != len(self.snaps):
            out = {}
            last = self.snaps[-1]
            for url, md in last.page_text.items():
                if not self.ENDED_RE.search(md[:1500]):
                    continue
                for old in reversed(self.snaps[:-1]):
                    om = old.page_text.get(url)
                    if om and not self.ENDED_RE.search(om[:1500]):
                        out[url] = (old, set(tokenize(old.page_title.get(url, "") + " " + om[:3000])) | url_tokens_of(url), om)
                        break
            self._ended_cache, self._ended_n = out, len(self.snaps)
        return self._ended_cache

    def _ended_offer_answer(self, qi: QInfo) -> Answer | None:
        """The question names an offer page that has since become an 'offer has ended' notice. Matching is by
        URL slug only ("makethemost-lp" <- "make the most"), which is specific; topical matching was too loose
        ("money market" would hijack ordinary rate questions)."""
        words = re.findall(r"[a-z0-9]+", qi.lower)
        windows = {"".join(words[i:i + n]) for n in range(2, 7) for i in range(len(words) - n + 1)}
        hits = []
        for url, (old, _toks, om) in self._ended_offers().items():
            slug = re.sub(r"[^a-z0-9]", "", url_path(url).rsplit("/", 1)[-1].removesuffix("-lp"))
            if any(len(w) >= 8 and w in slug and len(w) >= 0.7 * len(slug) for w in windows):
                hits.append((url, old, om))
        if len(hits) != 1:
            return None
        url, old, om = hits[0]
        head = next((ln for ln in re.sub(r"[#*>\[\]()]", " ", om).split("\n") if len(ln.strip()) > 40), "")
        # no old figures in the text: a stale number must never be repeated as if it were current
        text = f"That offer has ended. Our website now says \"this offer has ended\" for it (previously live as of {old.taken_on})."
        now_md = self.snaps[-1].page_text[url]
        return Answer(text=text, confident=True, conflict_note="The offer page was replaced by an 'offer has ended' notice.",
                      sources=[Source(url=url, snapshot_id=self.snaps[-1].snapshot_id, quote=literal_span(now_md, "this offer has ended")),
                               Source(url=url, snapshot_id=old.snapshot_id, quote=literal_span(om, head))])

    def _expiry_note(self, text: str, idx: SnapIndex) -> str:
        """A sentence that says an offer runs 'through/until <date>' with a date already past is expired."""
        for m in re.finditer(r"\b(?:through|until|ends?|expires?|by)\s+(" + DATE_LONG.pattern + r")", text, re.I):
            iso = parse_as_of_from_text(m.group(1))
            if iso and iso < idx.taken_on:
                return " (That date has already passed, so this offer has ended.)"
        return ""

    def _answer1(self, question: str, as_of: str | None, forced) -> Answer:
        question = strip_lead_in(question.lower() if question.isupper() else question)
        qi = analyze(question)
        asof_src = as_of
        if not asof_src and AS_OF_RE.search(question):
            asof_src = parse_as_of_from_text(question)
        if asof_src and asof_src[:10] < self.snaps[0].taken_on:
            return self._idk("I don't have website information from that far back, so I can't say. Please contact us for historical details.")
        year_in_past = re.search(r"\b(?:in|during|back in|since|from)\s+(?:\w+\s+)?(20\d\d|19\d\d)\b", question, re.I)
        if year_in_past and not asof_src and int(year_in_past.group(1)) < int(self.snaps[0].taken_on[:4]):
            return self._idk("I don't have website information from that far back, so I can't say. Please contact us for historical details.")
        idx = forced or self.pick_snapshot(asof_src)
        if idx is None:
            return self._idk("I don't have website information for that date. Please contact us.")
        if not qi.groups:
            return self._idk("I don't know. Please contact us and we'll be glad to help.")

        for w in qi.proper:
            if w.lower() in MONTH_NAMES:
                continue
            tk = tokenize(w)
            if tk and tk[0] not in self.vocab_all and tk[0] not in STOP:
                return self._idk("I couldn't find that on our website, so I don't want to guess. Please contact us or visit the contact page.")

        qterms = [a for g in qi.groups for a in g]
        cands = idx.search(qterms, 600)
        if not cands:
            return self._idk("I couldn't find that on our website. Please contact us.")

        if qi.hours_intent:
            a = self._answer_hours(qi, idx, cands)
            if a:
                return a
        if qi.link_intent:
            a = self._answer_link(qi, idx, cands)
            if a:
                return a

        rows = [(s, u) for s, u in cands if u.kind == "row" and not any(k.startswith("col") for k in u.cells)]
        texts = [(s, u) for s, u in cands if u.kind == "text"]
        best_row = self._best_rows(qi, idx, rows)
        if best_row and qi.rate_intent:
            miss = self._uncovered_topic(qi, idx, best_row)
            if miss:
                return self._idk("The website doesn't publish a rate for that, so I don't want to guess. Please contact us for a quote.")
            if re.search(r"\d+(?:\.\d+)?\s*%", question) and re.search(r"\b(any|do|does|is there|are there)\b", qi.lower):
                a = self._value_check(qi, idx, rows)
                if a:
                    return a
            return self._compose_rows(qi, idx, best_row)
        if best_row and not qi.how_many:
            tcov = self._best_text_cov(qi, idx, texts)
            if best_row["cov"] >= max(tcov, 0.85) and self._rowish(qi):
                return self._compose_rows(qi, idx, best_row)
        if qi.rate_intent and not best_row:
            return self._answer_text(qi, idx, texts, rate_mode=True)
        return self._answer_text(qi, idx, texts)

    @staticmethod
    def _rowish(qi):
        return bool(qi.terms or qi.amounts or qi.years or qi.superlative or qi.listy)

    SUPPORT_MIN = 0.55

    def _supported(self, qi: QInfo, idx: SnapIndex, toks: set) -> bool:
        """Evidence gate: the answer's text/context must contain the question's most specific term
        (highest idf, ignoring generic words) and cover enough of the question overall."""
        groups = [g for g in qi.groups if g[0] not in LIGHT and g[0] not in GENERIC and g[0] not in STRUCT]
        if not groups:
            return True
        rare = max(groups, key=lambda g: idx.idf.get(g[0], 0.0) or 6.0)
        if rare[0] not in toks and not any(a in toks for a in rare[1:]):
            return False
        return self._cov(qi, idx, toks, groups) >= self.SUPPORT_MIN

    @staticmethod
    def _quote(idx, u, sentence: str) -> str:
        """Verbatim slice of the cited page (rows: their markdown line) so every citation can be checked."""
        if u.kind == "row":
            return u.raw[:MAX_QUOTE]
        md = idx.page_text.get(u.url, "")
        parts = sorted(sentence.split(" ; "), key=len, reverse=True)   # merged short lines were joined with ' ; '
        for cand in [sentence, *parts, sentence[:160], *split_sentences(u.text)]:
            q = literal_span(md, cand)
            if q:
                return q
        return ""

    def _idk(self, text: str, sources=None) -> Answer:
        return Answer(text=text, sources=sources or [], confident=False)

    def _best_text_cov(self, qi, idx, texts) -> float:
        best = 0.0
        for s, u in texts[:30]:
            best = max(best, self._cov(qi, idx, _toks_all(u) | url_tokens(u)) * min(1.1, u.prior))
        return best

    SOFT = {"standard", "current", "latest", "base", "regular", "typical", "basic", "normal", "default", "general", "today"}
    PRODUCT_CLASS = {"mortgage", "heloc", "boat", "motorcycle", "visa"}     # classes whose rows can never stand in for another product

    def _uncovered_topic(self, qi, idx, best):
        """A rare topic word that *no candidate rate row* contains (e.g. 'construction', 'ARM') means the
        site has no such rate; answering with the nearest other loan would be wrong."""
        alltoks = set()
        for sc, c, u in best["scored"][:25]:
            if u.prior >= 0.9:
                alltoks |= _toks_all(u)
        top_toks = _toks_all(best["top"])
        for g in qi.groups:
            t = g[0]
            if t in LIGHT or t in GENERIC or t in STRUCT or t in self.SOFT or t.replace(".", "").isdigit() or len(t) < 3:
                continue
            if t not in top_toks and t in self.PRODUCT_CLASS:      # "mortgage" must not be answered with a certificate row
                return t
            if any(a in alltoks for a in g):
                continue
            if idx.idf.get(t, 99) >= 2.8 or t not in self.vocab_all:
                return t
        return None

    # -- row selection
    def _best_rows(self, qi: QInfo, idx: SnapIndex, rows):
        if not rows:
            return None
        scored = []
        for s, u in rows:
            cov = self._cov(qi, idx, _toks_all(u))
            adj = self._rows_adjust(qi, u)
            scored.append((cov + adj + 0.12 * u.prior, cov, u))
        scored.sort(key=lambda x: -x[0])
        top_score, top_cov, top_u = scored[0]
        if top_cov < 0.5:
            return None
        tol = 0.07
        sel = [(sc, c, u) for sc, c, u in scored if sc >= top_score - tol and c >= top_cov - 0.05]
        hdr = self._hdr(top_u)
        sel = [x for x in sel if self._hdr(x[2]) == hdr or qi.listy]
        return {"sel": sel, "cov": top_cov, "top": top_u, "scored": scored}

    def _compose_rows(self, qi, idx, best) -> Answer:
        sel = [(sc, u) for sc, c, u in best["sel"]]
        dd = self._dedupe_rows(sel)
        if qi.superlative:
            def key(x):
                v = [num_of(c) for k, c in x[1].cells.items() if k in ("APY", "APR", "Dividend Rate", "Rate") and num_of(c) is not None]
                return max(v) if v else -1
            dd.sort(key=key, reverse=(qi.superlative == "max"))
            dd = dd[:1]
        dd.sort(key=lambda x: (x[1].url, x[1].uid))
        dd = dd[:10]
        lines, srcs, notes = [], [], []
        for sc, u, same, conflicted, members in dd:
            lines.append(u.text)
            for uu in same[:4]:
                if uu.url not in [s.url for s in srcs]:
                    srcs.append(Source(url=uu.url, snapshot_id=idx.snapshot_id, quote=self._quote(idx, uu, uu.text)))
            if conflicted:
                others = [m for _, m in members if self._vals(m) != self._vals(u)]
                if others:
                    notes.append(f"{u.label or 'This rate'}: other pages ({url_path(others[0].url)}) show different figures; "
                                 f"I used the one with the newest effective date ({u.eff or 'latest'}).")
        if qi.rate_intent and not any("%" in l for l in lines):
            return self._idk("The website describes this product but doesn't list a rate for it. Please contact us for a quote.")
        if qi.change_intent:
            hist = self._history_note(qi, idx, [x[1] for x in dd])
            if hist:
                lines.append(hist)
        text = lines[0] if len(lines) == 1 else "\n".join("- " + l for l in lines)
        return Answer(text=text, sources=srcs[:5], confident=True, conflict_note=" ".join(notes) or None)

    def _value_check(self, qi, idx, rows_all) -> Answer | None:
        m = re.search(r"(\d+(?:\.\d+)?)\s*%", qi.raw)
        v = float(m.group(1))
        q2 = analyze(re.sub(r"\d+(?:\.\d+)?\s*%", " ", qi.raw))
        best = self._best_rows(q2, idx, rows_all)
        if not best:
            return None
        rows = [x[1] for x in self._dedupe_rows([(0.0, u) for sc, c, u in best["sel"]])]
        def rates(u):
            return [num_of(c) for k, c in u.cells.items() if k in ("APY", "APR", "Dividend Rate", "Rate") and num_of(c) is not None]
        hit = [u for u in rows if any(abs(r - v) < 1e-9 for r in rates(u))]
        top = max(rows, key=lambda u: max(rates(u) or [-1]))
        srcs = [Source(url=top.url, snapshot_id=idx.snapshot_id, quote=self._quote(idx, top, top.text))]
        if hit:
            return Answer(text="Yes: " + "; ".join(u.text for u in hit[:4]), sources=srcs, confident=True)
        others, seen = [], set()
        for u in idx.units:
            if u.kind == "row" and u.url.endswith(("/rates", "business-rates")) and "APY" in u.cells and any(abs(r - v) < 1e-9 for r in rates(u)):
                nm = u.label.split("$")[0].strip(" :")
                if nm not in seen:
                    seen.add(nm)
                    others.append(nm)
        prod = top.label.split("$")[0].strip(" :")
        txt = f"No. {prod} tiers top out at {max(rates(top)):.2f}% APY ({top.label.replace(prod, '').strip() or 'top tier'})."
        if others:
            txt += f" A {v:.2f}% APY does appear on other products on the rate sheet: " + "; ".join(others[:3]) + "."
        return Answer(text=txt, sources=srcs, confident=True)

    def _history_note(self, qi, idx, rows) -> str | None:
        parts = []
        for u in rows[:3]:
            key = (re.sub(r"[^a-z0-9$.+ ]", " ", u.label.lower()) + "|" + re.sub(r"[^a-z0-9$.+ ]", " ", u.ctx.split(">")[-1].lower())).replace(",", "")
            hist, last = [], None
            for s in self.snaps:
                if s.snap_idx > idx.snap_idx:
                    break
                for v in s.label_index.get(key, [])[:1]:
                    if v != last:
                        hist.append(f"{v} (snapshot {s.taken_on})")
                        last = v
            if len(hist) > 1:
                parts.append(f"History for {u.label}: " + " -> ".join(hist))
        return " ".join(parts) or None

    # -- text answers
    CTA_RE = re.compile(r"^(for more information|to learn more|learn more|visit|click|apply|call|contact|see (?:our|the)|find out)", re.I)
    ANAPHOR_RE = re.compile(r"^(this|it|these|they|that|the program|those|eligible|applicants|members|with|you)\b", re.I)

    def _answer_text(self, qi: QInfo, idx: SnapIndex, texts, rate_mode: bool = False) -> Answer:
        noun = None
        if qi.how_many:
            m = re.search(r"how many\s+([a-z]+)", qi.lower) or re.search(r"number of\s+([a-z]+)", qi.lower)
            noun = stem(m.group(1)) if m else None
        num_noun = re.compile(r"\b\d{1,3}(?:,\d{3})*\+?\s+(?:(?:physical|full-service|office|offices|location|locations|member|members|shared|atm|atms|credit|union|community|branch|new|active|total|local)\s+){0,3}" + re.escape(noun)) if noun else None
        pool_units = list(texts[:100])
        if num_noun is not None:
            seen_u = {u.uid for _, u in pool_units}
            for uid, _tf in idx.post.get(noun, []):
                u = idx.by_uid[uid]
                if u.kind == "text" and uid not in seen_u and num_noun.search(u.text.lower()):
                    pool_units.append((0.0, u))
        cand = []
        for s, u in pool_units:
            ucov = self._cov(qi, idx, _toks_all(u) | url_tokens(u))
            if len(u.text) < 40:
                ucov *= 0.6
            bonus = 0.6 if (num_noun and num_noun.search(u.text.lower())) else 0.0
            cand.append(((ucov + bonus) * min(1.2, u.prior) + 0.002 * s, ucov, u))
        cand.sort(key=lambda x: -x[0])
        top = cand[:40] if num_noun is not None else cand[:24]
        if not top:
            return self._idk("I couldn't find that on our website. Please contact us.")
        promo = bool(self.PROMO_RE.search(qi.lower))
        wants_date = bool(re.search(r"\bwhen\b|\bdate\b|\bdeadline\b|\bstill\b|\bopen\b|\bclos(?:e|es|ed|ing)\b", qi.lower))
        sents = []
        ctxc = {u.uid: self._cov(qi, idx, set(tokenize(u.ctx))) if u.ctx else 0.0 for _, _, u in top}
        for _, ucov, u in top:
            parts = split_sentences(u.text)
            for k, st in enumerate(parts):
                stoks = set(tokenize(st))
                scov = self._cov(qi, idx, stoks)
                score = 0.75 * scov + 0.45 * ucov + 0.3 * ctxc.get(u.uid, 0.0)
                if re.search(r"\d", st) and (qi.how_many or qi.rate_intent):
                    score += 0.05
                if num_noun and num_noun.search(st.lower()):
                    score += 0.6
                if wants_date and MONTH_RE.search(st):
                    score += 0.45
                if self.CTA_RE.match(st) and not qi.link_intent:
                    score -= 0.25
                if re.match(r"^(in \d{4}\b|he |she |his |her |hearn |after )", st.lower()) and not (qi.words & {"he", "she", "ceo", "president", "who", "his", "her"}):
                    score -= 0.3
                if qi.amounts and any(re.search(r"\$\s?%d\b" % a, st.replace(",", "")) for a in qi.amounts if a == int(a)):
                    score += 0.5           # the question names this exact dollar amount
                score *= (1.0 if promo and u.url.rstrip("/").endswith("-lp") else u.prior) ** 0.7
                sents.append((score, scov, k, st, u, parts))
        sents.sort(key=lambda x: -x[0])
        if self.debug is not None:
            self.debug.extend((round(x[0], 2), round(x[1], 2), url_path(x[4].url)[:60], x[3][:140]) for x in sents[:10])
        best = sents[0]
        if best[1] < (0.5 if len(qi.groups) >= 3 else 0.3) and best[0] < 0.5:
            return self._idk("I couldn't find that on our website. Please contact us.")
        if rate_mode and not re.search(r"\d+(\.\d+)?\s*%", best[3]):
            return self._idk("The website doesn't list a rate for that. Please contact us for a quote or visit a branch.")
        bset = set(tokenize(best[3]))
        bmask = masked(best[3])
        group = [x for x in sents[:80] if x[0] >= best[0] - 0.12 and jaccard(masked(x[3]), bmask) >= 0.55]
        group.sort(key=lambda x: (x[4].pub or idx.taken_on, x[0], x[4].prior), reverse=True)
        win = group[0]
        if win[1] + 0.12 < best[1]:
            win = best
        wscore, _, k, st, u, parts = win
        pool_extra = {}
        pool = [x for x in sents if x[4].url == u.url]
        chosen = {(u.uid, k)}
        total = len(st)
        # anaphoric follow-up ("This initiative provides up to $15,000 ...") comes first so it keeps its budget
        if k + 1 < len(parts):
            nxt = parts[k + 1]
            if self.ANAPHOR_RE.match(nxt) or len(st) < 90 or st.rstrip().endswith(":"):
                chosen.add((u.uid, k + 1))
                total += len(nxt)
        elif k == len(parts) - 1:
            nu = idx.by_uid.get(u.uid + 1)
            if nu is not None and nu.url == u.url and nu.kind == "text":
                np_ = split_sentences(nu.text)
                if np_ and self.ANAPHOR_RE.match(np_[0]):
                    chosen.add((nu.uid, 0))
                    pool_extra[(nu.uid, 0)] = np_[0]
                    total += len(np_[0])
        for x in pool:
            key = (x[4].uid, x[2])
            if key in chosen or x[0] < 0.55 * wscore or len(chosen) >= 4:
                continue
            if total + len(x[3]) <= 700:
                chosen.add(key)
                total += len(x[3])
        by_key = {(x[4].uid, x[2]): x[3] for x in pool}
        by_key.update(pool_extra)
        by_key[(u.uid, k + 1)] = parts[k + 1] if k + 1 < len(parts) else ""
        by_key[(u.uid, k)] = st
        text = " ".join(by_key[c] for c in sorted(chosen) if by_key.get(c))
        # complementary sentences from other pages (non-numeric questions only: avoids mixing up values)
        if not (qi.how_many or qi.rate_intent or wants_date or qi.lastyear):
            have = [masked(text)]
            extra = 0
            for x in sents[:40]:
                if extra >= 2 or x[4].url == u.url or x[0] < 0.85 * wscore or x[1] < 0.5:
                    continue
                m = masked(x[3])
                if all(jaccard(m, h) < 0.5 for h in have) and len(text) + len(x[3]) <= 760:
                    text += " " + x[3]
                    have.append(m)
                    extra += 1
        title = idx.page_title.get(u.url, "")
        ttl = re.sub(r"\s*[|–-]\s*Dupaco.*$", "", title).strip()
        if ttl and u.pub is None and len(ttl) < 50 and not (set(tokenize(ttl)) <= set(tokenize(text))) and self._cov(qi, idx, set(tokenize(ttl))) >= 0.3:
            text = f"{ttl}: {text}"
        if qi.lastyear and len(group) > 1:
            for x in group[1:]:
                if re.findall(r"\d[\d,.]*", x[3]) != re.findall(r"\d[\d,.]*", st) and x[3] not in text:
                    text += " (Earlier figure: " + x[3] + ")"
                    break
        srcs = [Source(url=u.url, snapshot_id=idx.snapshot_id, quote=self._quote(idx, u, st))]
        for x in group[1:6]:
            if x[4].url not in [s.url for s in srcs] and set(tokenize(x[3])) == bset:
                srcs.append(Source(url=x[4].url, snapshot_id=idx.snapshot_id, quote=self._quote(idx, x[4], x[3])))
        note = None
        diff = [x for x in group[1:] if re.findall(r"\d[\d,.]*", x[3]) != re.findall(r"\d[\d,.]*", st)]
        if diff:
            note = f"Other pages word this differently ({url_path(diff[0][4].url)}); using the most recent source."
        text = self._companion(qi, idx, text)
        asks_price = re.search(r"\bhow much\b|\b(cost|costs|fee|fees|price|charge|charged)\b", qi.lower)
        if asks_price and not re.search(r"\$\s?\d|\d\s?%", text):
            return self._idk("I couldn't find an amount for that on our website, so I don't want to guess. Please contact us.")
        asks_offer = re.match(r"\s*(do|does|can|could)\b.*\b(offer|have|support|provide|accept)\b|\s*(is|are) there\b", qi.lower) \
            and not qi.how_many and not re.search(r"\b(what|which|where|when|who|how much)\b", qi.lower)
        if asks_offer and not promo and u.prior < 0.9:
            return self._idk("I couldn't confirm that from our product pages, so I don't want to guess. Please contact us.")
        if not self._supported(qi, idx, set(tokenize(text)) | set(tokenize(u.ctx))):
            return self._idk("I couldn't find that on our website, so I don't want to guess. Please contact us.")
        text += self._expiry_note(text, idx)
        return Answer(text=text, sources=srcs, confident=True, conflict_note=note)

    COMPANIONS = [
        # membership eligibility: the join page lists the criteria, the boilerplate names the charter-area states
        (re.compile(r"eligib|who can join|can i join|qualif\w*\s+(?:for|to)\s+(?:join|member)|become a member", re.I),
         "serves residents counties states"),
    ]

    def _companion(self, qi, idx, text: str) -> str:
        for rx, query in self.COMPANIONS:
            if rx.search(qi.raw):
                q2 = analyze(query)
                texts = [(s, u) for s, u in idx.search([a for g in q2.groups for a in g], 300) if u.kind == "text"]
                best = None
                for s, u in texts[:60]:
                    for st in split_sentences(u.text):
                        sc = self._cov(q2, idx, set(tokenize(st)))
                        key = (round(sc, 2), u.pub or idx.taken_on)
                        if best is None or key > best[0]:
                            best = (key, st)
                if best and best[0][0] >= 0.8 and best[1] not in text:
                    text += " " + best[1]
        return text
