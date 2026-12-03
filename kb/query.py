"""Question analysis (term groups, constraints, intents) and the text helpers shared by all answer paths."""
from __future__ import annotations

import re

from .cite import MAX_QUOTE
from .index import SnapIndex
from .parse import Unit, url_path
from .textutil import (DATE_LONG, STOP, money_values, parse_as_of_from_text, stem, tokenize)

try:  # contract types live in the harness; fall back to local copies so the module is importable anywhere
    from contract import Answer, Source  # type: ignore
except Exception:  # pragma: no cover
    from .contract_fallback import Answer, Source  # type: ignore
import math
from collections import defaultdict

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
LIGHT = {"share", "repeat", "again", "remind", "explain", "describe", "show", "know", "mention", "confirm", "offer", "charge", "pay", "earn", "get", "give", "use", "make", "take", "work", "tier", "balance", "option",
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
