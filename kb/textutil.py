"""Tokenisation, light stemming, number/date helpers shared by the whole system."""
from __future__ import annotations

import re
from datetime import date

NUM_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "fifteen": "15",
    "seventeen": "17", "eighteen": "18", "twenty": "20", "thirty": "30", "forty": "40",
}

STOP = set("""a an the of to in on for and or is are was were be been do does did can could would should
will shall may might back i i'm i'd i've i'll me my we our you your us it its this that these those with at by from as about
what whats which who whom how when where why there their they them than then so if any all some such
have has had having get got give tell show please want like would know need find out into up down
just also very much many more most other another per each any currently current right now today
dupaco's dupaco credit union cu between within above below under over around approximately versus vs
highest lowest best top maximum minimum cheapest largest greatest smallest least really actually exactly
please thanks thank hi hello hey quick question questions wondering curious asking regarding concerning kindly""".split())

LEAD_IN = [
    re.compile(r"^\s*(?:hi|hello|hey|good (?:morning|afternoon|evening))\b[\s,!.:;-]*", re.I),
    re.compile(r"^\s*(?:i (?:have|got) (?:a|one) )?(?:quick|small|simple|general|one)?\s*questions?(?: for you| here)?\s*[:,.;-]\s*", re.I),
    re.compile(r"^\s*(?:can|could|would|will) you (?:please |kindly )?(?:tell|show|give|let) me(?: know)?\s+", re.I),
    re.compile(r"^\s*please\s+(?:tell|let) me know\s+", re.I),
]


def strip_lead_in(q: str) -> str:
    """Remove greetings / 'quick question:' / 'could you tell me' so the real question starts the text.
    If the remainder starts with a capitalised name, a stop word keeps it from looking like a sentence start."""
    out = q
    for _ in range(3):
        prev = out
        for rx in LEAD_IN:
            out = rx.sub("", out, count=1)
        if out == prev:
            break
    out = out.strip()
    if not out or out == q.strip():
        return q
    m = re.match(r"([A-Z][a-zA-Z]{3,})\b", out)
    if m and m.group(1).lower() not in STOP:
        out = "the " + out
    return out


TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./,'][a-z0-9]+)*")


_SUFFIXES = ("ibility", "ability", "ilities", "ible", "able", "ments", "ment", "ness", "ingly", "ly")


KEEP = {"checking"}   # noun (account), not the verb "check"


def stem(t: str) -> str:
    if t in KEEP or len(t) <= 3 or t.isdigit() or any(c.isdigit() for c in t):
        return t
    for suf in _SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            return t[: -len(suf)]
    for suf in ("ies", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            if suf == "ies":
                return t[:-3] + "y"
            if suf == "es" and not t.endswith(("ses", "xes", "ches", "shes")):
                return t[:-1]
            return t[: -len(suf)] if suf != "es" else t[:-2]
    for suf in ("ing", "ed"):
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            return t[: -len(suf)]
    return t


def tokenize(text: str, keep_stop: bool = False) -> list[str]:
    text = text.lower().replace("’", "'").replace("–", "-").replace("—", "-")
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text)          # 25,000 -> 25000
    text = re.sub(r"\$(\d)", r"$ \1", text)
    out = []
    for raw in TOKEN_RE.findall(text):
        raw = raw.strip("./,'")
        if not raw:
            continue
        parts = [raw]
        if "/" in raw and not raw.replace("/", "").isdigit():
            parts = raw.split("/")
        for p in parts:
            p = NUM_WORDS.get(p, p)
            if p in ("dupaco's",):
                continue
            p = p.removesuffix("'s")
            if not keep_stop and p in STOP:
                continue
            out.append(stem(p))
    return out


MONEY_RE = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s*(k|m|million|thousand)?\b", re.I)


def money_values(text: str) -> list[float]:
    vals = []
    for m in MONEY_RE.finditer(text):
        v = float(m.group(1).replace(",", ""))
        mult = (m.group(2) or "").lower()
        if mult == "k" or mult == "thousand":
            v *= 1000
        elif mult in ("m", "million"):
            v *= 1_000_000
        vals.append(v)
    return vals


DATE_SLASH = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"])}
DATE_LONG = re.compile(r"\b(" + "|".join(MONTHS) + r"|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?\s+(\d{1,2})?,?\s*(\d{4})\b", re.I)
_ABBR = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12}


def iso_from_slash(m) -> str | None:
    try:
        return date(int(m.group(3)), int(m.group(1)), int(m.group(2))).isoformat()
    except ValueError:
        return None


def iso_from_long(m) -> str | None:
    name = m.group(1).lower()
    mon = MONTHS.get(name) or _ABBR.get(name)
    try:
        return date(int(m.group(3)), mon, int(m.group(2) or 1)).isoformat()
    except (ValueError, TypeError):
        return None


def parse_as_of_from_text(q: str) -> str | None:
    """'as of May 2026' / 'in January 2026' / 'on 5/20/2026' -> an ISO date (end of month when no day)."""
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", q)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except ValueError:
            return None
    m = DATE_SLASH.search(q)
    if m:
        return iso_from_slash(m)
    m = DATE_LONG.search(q)
    if m:
        mon = MONTHS.get(m.group(1).lower()) or _ABBR.get(m.group(1).lower())
        yr = int(m.group(3))
        if m.group(2):
            try:
                return date(yr, mon, int(m.group(2))).isoformat()
            except ValueError:
                return None
        nxt = date(yr + (mon == 12), (mon % 12) + 1, 1)
        return date.fromordinal(nxt.toordinal() - 1).isoformat()
    return None


def normalize_as_of(value) -> str | None:
    """Accept the usual spellings of a date and return ISO 'YYYY-MM-DD'; None (= use the newest snapshot) if it
    is empty or not a date. Handles ' 2026-06-10 ', 20260610, 06/10/2026, 'June 10, 2026', '2026-06', date objects."""
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        value = value.isoformat()
    text = str(value).strip()
    if not text:
        return None
    m = re.match(r"(\d{4})-?(\d{2})-?(\d{2})(?!\d)", text)
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3])).isoformat()
        except ValueError:
            return None
    m = re.fullmatch(r"(\d{4})-(\d{2})", text)
    if m and 1 <= int(m[2]) <= 12:                       # month only: the end of that month, like "as of May 2026"
        yr, mon = int(m[1]), int(m[2])
        return date.fromordinal(date(yr + (mon == 12), (mon % 12) + 1, 1).toordinal() - 1).isoformat()
    return parse_as_of_from_text(text)

