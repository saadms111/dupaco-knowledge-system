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
from .textutil import (DATE_LONG, STOP, money_values, parse_as_of_from_text, stem, tokenize)

try:  # contract types live in the harness; fall back to local copies so the module is importable anywhere
    from contract import Answer, Source  # type: ignore
except Exception:  # pragma: no cover
    from .contract_fallback import Answer, Source  # type: ignore

# ----------------------------------------------------------------------------- query analysis
SYN = {
    "cd": ["certificate"], "certificate": ["certificate"], "mortgage": ["home", "purchase", "conventional", "fixed"],
    "recognition": ["recogniz", "award", "ranked", "named"], "recognize": ["recognition", "award"], "recognized": ["recognition", "award"],
    "forbes": ["forbes"], "eligible": ["eligibility", "charter", "residents", "counties", "serves"],
    "interest": ["rate", "dividend", "apy", "apr"], "rate": ["apr", "apy", "dividend", "yield"],
    "apr": ["rate"], "apy": ["yield", "dividend"], "dividend": ["rate", "apy"], "yield": ["apy", "dividend"],
    "car": ["auto", "vehicle"], "auto": ["vehicle", "car"], "vehicle": ["auto", "car"],
    "branch": ["location", "office"], "location": ["branch"], "office": ["branch"],
    "address": ["locate", "location"], "hour": ["open"], "open": ["hour"],
    "wallet": ["pay"], "refi": ["refinance"], "heloc": ["home", "equity", "line"],
    "fee": ["charge", "cost"], "cost": ["fee", "charge"], "charge": ["fee"],
    "join": ["become", "member", "membership"], "eligible": ["eligibility", "who", "member"],
    "eligibility": ["eligible"], "ira": ["retirement"], "student": ["education", "college"], "university": ["college", "school", "student"],
    "update": ["change", "correct"], "contact": ["call", "phone"], "information": ["info"],
}
LIGHT = {"share", "offer", "charge", "pay", "earn", "get", "give", "use", "make", "take", "work", "tier", "balance", "option",
         "level", "type", "product", "program", "still", "available", "info", "information", "detail", "say", "look", "set", "new",
         "become", "go", "going", "thing", "want", "help", "ask", "check", "provide", "link", "see", "tell", "list", "name", "number"}
STRUCT = {"tier", "balance", "amount", "term", "level", "range", "bracket"}
GENERIC = {"rate", "account", "loan", "apr", "apy", "dividend", "interest", "credit", "card", "dupaco", "member", "membership"}
RATE_WORDS = {"rate", "apr", "apy", "dividend", "interest", "yield", "percent", "percentage"}
NUMW = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "fifteen": 15, "seventeen": 17, "eighteen": 18, "twenty": 20, "thirty": 30}
TERM_RE = re.compile(r"(\d+)\s*[- ]?\s*(month|months|mo|mos|year|years|yr|yrs|y)\b", re.I)
MODEL_CTX = re.compile(r"vehicle|auto|car\b|truck|motorcycle|model|suv|rv\b|boat|recreational|loan", re.I)
CHANGE_RE = re.compile(r"\b(chang(?:e|ed|es|ing)|used to|previous(?:ly)?|earlier|history|historical|went (?:up|down)|"
                       r"increas(?:e|ed)|decreas(?:e|ed)|compared? (?:to|with)|differ(?:ent|ence)?|trend|over time|before)\b", re.I)
LIST_RE = re.compile(r"\b(what|which)\b.*\b(cards|accounts|loans|certificates|products|options|types|rates)\b|\ball\b|\blist\b|"
                     r"\bdo you offer\b|\bdo you have\b|\brates for the\b|\b(rates|apys|aprs)\b", re.I)


def _numword_norm(q: str) -> str:
    return re.sub(r"\b(" + "|".join(NUMW) + r")\b", lambda m: str(NUMW[m.group(1).lower()]), q, flags=re.I)


class QInfo:
    pass


def analyze(q: str, idx_vocab: set[str] | None = None) -> QInfo:
    qi = QInfo()
    qi.raw = q
    ql = q.lower().replace("–", "-").replace("’", "'")
    # strip date phrases so "May 2026" does not become model-year / term constraints
    qd = DATE_LONG.sub(" ", ql)
    qn = _numword_norm(qd)
    qi.lower = ql
    qi.terms = set()
    for m in TERM_RE.finditer(qn):
        n, u = int(m.group(1)), m.group(2).lower()
        if u.startswith("y"):
            qi.terms |= {("year", n), ("month", n * 12)}
        else:
            qi.terms |= {("month", n)}
    qi.amounts = money_values(qd)
    for m in re.finditer(r"(?<![\d$.,])(\d{1,3}(?:,\d{3})+|\d{4,7})(?![\d%.]*\s*(?:%|month|year))", qd):
        v = float(m.group(1).replace(",", ""))
        if not (1900 <= v <= 2035) and v not in qi.amounts:
            qi.amounts.append(v)
    for m in re.finditer(r"\b(\d{2,4})\s?k\b", qd):
        v = float(m.group(1)) * 1000
        if v not in qi.amounts:
            qi.amounts.append(v)
    qi.amounts = [a for a in qi.amounts]
    qi.years = []
    if MODEL_CTX.search(qd):
        qi.years = [int(y) for y in re.findall(r"\b(19[89]\d|20[0-3]\d)\b", qd) if int(y) <= 2030]
    toks = [t for t in tokenize(qn)]
    qi.toks = toks
    qi.flags = set(t for t in toks)
    qi.words = set(re.findall(r"[a-z]+", ql))
    qi.rate_intent = bool(qi.words & {"rate", "rates", "apr", "apy", "dividend", "interest", "yield", "aprs", "apys"}) or "%" in ql
    qi.hours_intent = bool(re.search(r"\b(hours?|open|opens|closes?|closing)\b", ql)) and bool(re.search(r"lobby|drive|branch|teller|atm|open|hours", ql)) \
        and not re.search(r"\bhy-?vee\b|how (?:do|can) i open|open (?:an? )?(?:account|checking|savings)", ql)
    qi.link_intent = bool(re.search(r"\b(link|url|website|web site|webpage|web page|site)\b", ql)) or bool(re.search(r"how (?:do|can) i (?:join|apply|sign up|enroll)", ql))
    qi.change_intent = bool(CHANGE_RE.search(ql)) and not re.search(r"\bbefore\b.*\b(apply|open)", ql)
    qi.superlative = "max" if re.search(r"\b(highest|best|top|maximum|max|largest|greatest)\b", ql) else ("min" if re.search(r"\b(lowest|cheapest|smallest|least)\b", ql) else None)
    qi.jumbo = "jumbo" in qi.words
    qi.special = "special" in qi.words or "specials" in qi.words
    qi.business = bool(re.search(r"\bbusiness|commercial|small business\b", ql))
    qi.refi = bool(re.search(r"refinanc|\brefi\b", ql))
    qi.ira = bool(re.search(r"\b(ira|roth|traditional|retirement)\b", ql))
    qi.roth = "roth" in qi.words
    qi.trad = "traditional" in qi.words
    qi.intro = bool(re.search(r"intro|balance transfer|promo|90 day|first 90", ql))
    qi.lastyear = bool(re.search(r"last year|previous year|prior year|this year", ql))
    qi.how_many = bool(re.search(r"\bhow many\b|\bnumber of\b|\bcount\b", ql))
    qi.listy = bool(LIST_RE.search(ql)) and not qi.terms and not qi.amounts and not qi.years
    # term groups (primary token, alternatives)
    groups = []
    seen = set()
    for t in toks:
        if t in seen:
            continue
        seen.add(t)
        alts = [t] + [tokenize(a)[0] if tokenize(a) else a for a in SYN.get(t, [])]
        groups.append(alts)
    qi.groups = groups
    qi.proper = [w for w in re.findall(r"(?<![.?!]\s)(?<!^)\b([A-Z][a-z]{3,})\b", q)]
    return qi


# ----------------------------------------------------------------------------- row-level helpers
RANGE_RE = [
    (re.compile(r"\$\s?([\d,]+(?:\.\d+)?)\s*[-–]\s*\$?\s?([\d,]+(?:\.\d+)?)"), "range"),
    (re.compile(r"\$\s?([\d,]+(?:\.\d+)?)\s*\+"), "plus"),
    (re.compile(r"\$\s?([\d,]+(?:\.\d+)?)\s*(?:or less|and under|or under)", re.I), "less"),
    (re.compile(r"\$\s?([\d,]+(?:\.\d+)?)\s*(?:or more|and (?:up|over|above))", re.I), "plus"),
]


def _f(x: str) -> float:
    return float(x.replace(",", ""))


def row_range(label: str):
    for rx, kind in RANGE_RE:
        m = rx.search(label)
        if m:
            if kind == "range":
                return (_f(m.group(1)), _f(m.group(2)))
            if kind == "plus":
                return (_f(m.group(1)), math.inf)
            return (0.0, _f(m.group(1)))
    return None


def row_terms(text: str) -> set:
    out = set()
    for m in TERM_RE.finditer(_numword_norm(text.lower())):
        n, u = int(m.group(1)), m.group(2).lower()
        out.add(("year", n) if u.startswith("y") else ("month", n))
    return out


def row_model_range(label: str):
    m = re.search(r"(20\d\d)\s*[-–]\s*(\d{2,4})", label)
    if m:
        a = int(m.group(1))
        b = int(m.group(2))
        b = b if b > 100 else (a // 100) * 100 + b
        return (a, b)
    m = re.search(r"(20\d\d|19\d\d)\s+model year(?:s)?(\s*\(and older\))?", label, re.I)
    if m:
        y = int(m.group(1))
        return (0, y) if m.group(2) else (y, y)
    return None


def num_of(v: str):
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", v)
    return float(m.group(1)) if m else None


def norm_label(s: str) -> str:
    s = s.lower().replace("–", "-")
    s = re.sub(r"(\d),(\d{3})", r"\1\2", s)
    return re.sub(r"[^a-z0-9$.+ ]", " ", s).strip()


def _toks_all(u: Unit) -> set:
    s = getattr(u, "_tset", None)
    if s is None:
        s = set(u.toks) | set(tokenize(u.ctx)) | set(tokenize(u.label))
        u._tset = s
    return s


def split_sentences(txt: str) -> list[str]:
    t = re.sub(r"\b([ap])\.m\.", r"\1<M>", txt, flags=re.I)
    t = re.sub(r"\b(St|Dr|Mr|Mrs|Ms|Ave|Blvd|Rd|Ln|Hwy|U\.S|No|Inc)\.", r"\1<D>", t)
    t = re.sub(r"(?<=\d)\.(?=\d)", "<P>", t)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9$\"“(])", t)
    out = []
    for p in parts:
        p = p.replace("<M>", ".m.").replace("<D>", ".").replace("<P>", ".").strip()
        if p:
            out.append(p)
    return out


def masked(st: str) -> set:
    return {("#" if t[0].isdigit() else t) for t in tokenize(st)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ----------------------------------------------------------------------------- engine
MONTH_RE = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:,\s*\d{4})?|\b\d{1,2}/\d{1,2}/\d{2,4}\b", re.I)
QUALIFIER = {"bright", "holiday", "health", "hsa", "high", "yield", "money", "market", "launchpad", "name", "business",
             "youth", "kid", "minor", "ira", "roth", "traditional", "certificate", "jumbo", "club", "investor", "choice"}
URL_STOP = {"www", "dupaco", "com", "personal", "business", "https", "http", "html"}


def url_tokens(u: Unit) -> set:
    s = getattr(u, "_utok", None)
    if s is None:
        s = {t for t in tokenize(url_path(u.url).replace("/", " ").replace("-", " ")) if t not in URL_STOP}
        u._utok = s
    return s


AS_OF_RE = re.compile(r"\bas of\b|\bback in\b|\bat the time\b|\b(was|were|did)\b.*\b(on|in)\b\s+(\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2}|[A-Z][a-z]+\.?\s+(\d{1,2},?\s+)?\d{4})", re.I)
MONTH_NAMES = {"january","february","march","april","june","july","august","september","october","november","december"}


class QAEngine:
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
            if b.confident and b.sources and not any(src.url in self.snaps[-1].page_text for src in b.sources):
                return b          # only when the page no longer exists; otherwise the newer page is silent on purpose
        return a

    def _answer1(self, question: str, as_of: str | None, forced) -> Answer:
        qi = analyze(question)
        asof_src = as_of
        if not asof_src and AS_OF_RE.search(question):
            asof_src = parse_as_of_from_text(question)
        if asof_src and asof_src[:10] < self.snaps[0].taken_on:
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

    def _idk(self, text: str, sources=None) -> Answer:
        return Answer(text=text, sources=sources or [], confident=False)

    def _best_text_cov(self, qi, idx, texts) -> float:
        best = 0.0
        for s, u in texts[:30]:
            best = max(best, self._cov(qi, idx, _toks_all(u) | url_tokens(u)) * min(1.1, u.prior))
        return best

    def _uncovered_topic(self, qi, idx, best):
        """A rare topic word that *no candidate rate row* contains (e.g. 'construction', 'ARM') means the
        site has no such rate; answering with the nearest other loan would be wrong."""
        alltoks = set()
        for sc, c, u in best["scored"][:25]:
            if u.prior >= 0.9:
                alltoks |= _toks_all(u)
        for g in qi.groups:
            t = g[0]
            if t in LIGHT or t in GENERIC or t in STRUCT or t.replace(".", "").isdigit() or len(t) < 3:
                continue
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
                    srcs.append(Source(url=uu.url, snapshot_id=idx.snapshot_id, quote=uu.text[:200]))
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
        srcs = [Source(url=top.url, snapshot_id=idx.snapshot_id, quote=top.text[:200])]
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
                score *= u.prior ** 0.7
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
        srcs = [Source(url=u.url, snapshot_id=idx.snapshot_id, quote=st[:200])]
        for x in group[1:6]:
            if x[4].url not in [s.url for s in srcs] and set(tokenize(x[3])) == bset:
                srcs.append(Source(url=x[4].url, snapshot_id=idx.snapshot_id))
        note = None
        diff = [x for x in group[1:] if re.findall(r"\d[\d,.]*", x[3]) != re.findall(r"\d[\d,.]*", st)]
        if diff:
            note = f"Other pages word this differently ({url_path(diff[0][4].url)}); using the most recent source."
        text = self._companion(qi, idx, text)
        return Answer(text=text, sources=srcs, confident=True, conflict_note=note)

    COMPANIONS = [
        # membership eligibility: the join page lists the criteria, the boilerplate names the charter-area states
        (re.compile(r"eligib|who can join|can i join|qualif\w*\s+(?:for|to)\s+(?:join|member)|become a member", re.I),
         "serves residents counties Iowa Illinois Wisconsin"),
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

    # -- link / URL questions
    LINK_SKIP = {"link", "url", "website", "site", "page", "webpage", "use", "see", "web", "good", "best", "right", "access", "visit", "go", "address"}
    ACTION_RE = re.compile(r"\b(apply|open|join|enroll|sign|register|start|begin|become)\b", re.I)

    def _answer_link(self, qi, idx, cands) -> Answer | None:
        groups = [g for g in qi.groups if g[0] not in self.LINK_SKIP and g[0] not in LIGHT]
        if not groups:
            return None
        ws = {t for g in groups for t in g}
        action = bool(self.ACTION_RE.search(qi.lower))
        best = None
        for s, u in cands:
            if u.kind != "text":
                continue
            ucov = self._cov(qi, idx, _toks_all(u) | url_tokens(u), groups) * min(1.2, u.prior)
            link_scores = []
            for name, href in u.links or []:
                if href.startswith(("tel:", "mailto:")) or "dupaco.com" not in href:
                    continue
                ht = set(tokenize(name)) | set(tokenize(re.sub(r"https?://", "", href).replace("/", " ").replace(".", " ").replace("-", " ").replace("?", " ").replace("=", " ")))
                host = re.sub(r"^https?://", "", href).split("/")[0]
                sc = len(ht & ws)
                if host.startswith("www.dupaco.com") and not action:
                    sc += 1
                elif not host.startswith("www.dupaco.com") and not action:
                    sc -= 1
                if action and not host.startswith("www.dupaco.com") and (ht & ws):
                    sc += 1
                link_scores.append((sc, href))
            top_link = max(link_scores) if link_scores else (0, None)
            total = ucov + 0.15 * max(0, top_link[0])
            if best is None or total > best[0]:
                best = (total, ucov, u, sorted(link_scores, reverse=True))
        if best is None or best[1] < 0.3:
            return None
        total, ucov, u, links = best
        hrefs = []
        for sc, h in links:
            if h not in hrefs and sc > 0:
                hrefs.append(h)
        # always anchor the answer to the page that holds the information as well
        if hrefs:
            txt = "Use this link: " + ", ".join(hrefs[:2])
            if url_path(u.url) in ("/rates", "/business-rates"):
                txt += f" (current rates are also on {u.url})"
            else:
                txt += f" (see {u.url})"
        else:
            txt = f"You can find that here: {u.url}"
        return Answer(text=txt, sources=[Source(url=u.url, snapshot_id=idx.snapshot_id, quote=u.text[:160])], confident=True)

    # -- hours
    TIME_RE = re.compile(r"\d{1,2}(?::\d{2})?\s*[ap]\.?m\.?", re.I)
    PLACE_SKIP = {"avenue", "street", "branch", "dupaco", "lobby", "hour", "ave", "road", "drive", "monday", "friday", "saturday", "sunday", "location"}

    def _answer_hours(self, qi, idx, cands) -> Answer | None:
        place = []
        for w in re.findall(r"(?<![.?!]\s)(?<!^)\b([A-Z][a-zA-Z]{3,})\b", qi.raw):
            tk = tokenize(w)
            if tk and tk[0] not in self.PLACE_SKIP and tk[0] not in STOP:
                place.append(tk[0])
        blocks = []
        for s, u in cands:
            if u.kind != "text" or len(self.TIME_RE.findall(u.text)) < 3:
                continue
            if not re.search(r"lobby|drive|branch hours|hours", u.text, re.I) or "Monday" not in u.text:
                continue
            if place:
                hay = set(tokenize(u.text)) | url_tokens(u) | set(tokenize(idx.page_title.get(u.url, "")))
                if not all(p in hay for p in place):
                    continue
            blocks.append((s, u))
        if not blocks:
            if place:
                return self._idk("I couldn't find published hours for that branch on our website. Please contact us or use the branch locator on the contact page.")
            return None
        sig_seen, out = set(), []
        for s, u in sorted(blocks, key=lambda x: -x[0] * x[1].prior):
            m = re.search(r"((?:Lobby|Drive-?up)\b.*)", u.text, re.I | re.S)
            seg = (m.group(1) if m else u.text)
            seg = re.sub(r"\s*;\s*ABOUT DUPACO.*", "", seg, flags=re.I | re.S).replace(" ; ", " ").strip()[:330]
            sig = re.sub(r"\W+", "", seg.lower())[:80]
            if sig in sig_seen:
                continue
            sig_seen.add(sig)
            out.append((s, u, seg))
            if len(out) >= (2 if place else 3):
                break
        lines = ["Hours vary by branch. Examples from our branch pages:" if not place else "Hours listed for that branch:"]
        srcs = []
        for s, u, seg in out:
            lines.append(f"- {seg}")
            srcs.append(Source(url=u.url, snapshot_id=idx.snapshot_id, quote=seg[:160]))
        for extra in ("https://www.dupaco.com/contact",):
            if extra not in [x.url for x in srcs] and any(x.url == extra for x in [Source(url=extra)]):
                srcs.append(Source(url=extra, snapshot_id=idx.snapshot_id))
        if not place:
            lines.append("Which branch are you interested in? I can look up that location.")
        return Answer(text="\n".join(lines), sources=srcs, confident=True,
                      conflict_note="Different branches publish different schedules; no single set of hours applies to every branch.")
