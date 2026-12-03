"""Markdown page -> retrieval units (table rows and text chunks) with dates and context."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from urllib.parse import urlparse

from .textutil import DATE_LONG, DATE_SLASH, iso_from_long, iso_from_slash, tokenize

IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
EFF_RE = re.compile(r"effective\s+(?:as of|on|date:?)?\s*(\d{1,2}/\d{1,2}/\d{4})", re.I)
FOOT_RE = re.compile(r"(?<=%)\d\b|(?<=APR)\d\b|(?<=APY)\d\b")
JUNK_LINE = re.compile(
    r"(third party plugins|messenger launcher|^messenger$|heads up! this link leads|"
    r"we only do this when it's helpful|^cancel$|^✕|^\[continue\]|loading locations|"
    r"skip to (main )?content|^\[?close\]?$)", re.I)


@dataclass
class Unit:
    uid: int
    url: str
    snap: int                      # snapshot index
    kind: str                      # 'row' | 'text'
    text: str                      # display text
    ctx: str = ""                  # heading / section label context
    label: str = ""                # row label (first columns)
    cells: dict = field(default_factory=dict)
    eff: str | None = None         # 'effective as of' ISO date for table rows
    pub: str | None = None         # article publication date
    table_id: int = -1
    raw: str = ""                  # verbatim markdown table line (rows only), used as the citation quote
    links: list = field(default_factory=list)
    toks: list = field(default_factory=list)
    prior: float = 1.0


def url_path(url: str) -> str:
    p = urlparse(url)
    return (p.path or "/").rstrip("/").lower() or "/"


def clean_inline(s: str) -> str:
    s = IMG_RE.sub("", s)
    s = LINK_RE.sub(lambda m: m.group(1) if m.group(1).strip() else "", s)
    s = s.replace("\\*", "*").replace("\\$", "$").replace("\\_", "_").replace("\\r\\n", " ")
    s = re.sub(r"[*_`]{1,3}", "", s) if not re.search(r"\w_\w", s) else re.sub(r"\*{1,3}", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_cell(c: str) -> str:
    c = clean_inline(c)
    c = FOOT_RE.sub("", c).strip()
    return c


def split_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [clean_cell(c) for c in re.split(r"(?<!\\)\|", line)]


def short_label(line: str) -> bool:
    s = line.strip()
    return 0 < len(s) <= 70 and len(s.split()) <= 9 and not s.endswith((".", ":")) and not s.startswith(("[", "|", "!", "-", "*", ">"))


SHORT_HDR = [
    (re.compile(r"annual percentage yield.*", re.I), "APY"),
    (re.compile(r"annual percentage rate.*", re.I), "APR"),
    (re.compile(r"apy\*.*", re.I), "APY"),
]


def short_header(h: str) -> str:
    h = clean_inline(h)
    for rx, rep in SHORT_HDR:
        if rx.match(h):
            return rep
    return h


def is_data_cell(c: str) -> bool:
    return bool(re.search(r"%|\d", c)) and not re.match(r"^(\d{4}-\d{2,4}|\d+\s*(months?|years?|mo))", c, re.I) and ("%" in c or c.strip().startswith("$") and False)


def find_pubdate(text: str) -> str | None:
    head = text[:900]
    m = DATE_LONG.search(head)
    if m and m.group(2):
        return iso_from_long(m)
    return None


def extract_units(url: str, title: str, md: str, snap: int, next_uid: int, df_drop: set[str]) -> tuple[list[Unit], int]:
    units: list[Unit] = []
    uid = next_uid
    lines = md.replace("\r", "").split("\n")
    heads: list[tuple[int, str]] = []
    recent: list[str] = []
    pub = find_pubdate(md) if re.search(r"/(newsroom|learn|resources|business/resources)/", url + "/") or re.match(r"^/\d{4}/", urlparse(url).path) else None
    table_id = 0
    i = 0
    n = len(lines)
    para: list[str] = []
    last_eff: str | None = None
    page_eff = None
    m0 = EFF_RE.search(md)
    if m0:
        mm = DATE_SLASH.search(m0.group(0))
        page_eff = iso_from_slash(mm) if mm else None

    def ctx_str() -> str:
        hs = [h for _, h in heads[-3:]]
        return " > ".join(hs)

    paras: list[tuple[str, list]] = []     # pending paragraphs (cleaned text, links)

    def flush_para():
        """Close the current paragraph into `paras`."""
        nonlocal para
        if not para:
            return
        raw = " ".join(para)
        para = []
        txt = clean_inline(raw)
        if not txt or JUNK_LINE.search(txt):
            return
        links = [(m.group(1), m.group(2)) for m in LINK_RE.finditer(raw) if m.group(2).startswith("http")]
        paras.append((txt, links))

    def emit_paras():
        """Turn pending paragraphs into units, merging runs of short lines (hours blocks, list stubs)."""
        nonlocal uid, paras
        flush_para()
        merged: list[tuple[str, list]] = []
        run_short = False   # is merged[-1] a run built only of short lines?
        for txt, links in paras:
            if merged and run_short and len(txt) < 110 and len(merged[-1][0]) + len(txt) < 700:
                prev_t, prev_l = merged[-1]
                merged[-1] = (prev_t + " ; " + txt, prev_l + links)
                continue
            merged.append((txt, links))
            run_short = len(txt) < 110
        paras = []
        for txt, links in merged:
            if len(txt) < 25:
                continue
            chunks = [txt]
            if len(txt) > 900:
                sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9$\"“])", txt)
                chunks, cur = [], ""
                for s_ in sents:
                    if cur and len(cur) + len(s_) > 700:
                        chunks.append(cur)
                        cur = ""
                    cur = (cur + " " + s_).strip()
                if cur:
                    chunks.append(cur)
            for ch in chunks:
                units.append(Unit(uid, url, snap, "text", ch, ctx_str(), pub=pub, links=links))
                uid += 1

    while i < n:
        line = lines[i]
        s = line.strip()
        if not s:
            flush_para()
            i += 1
            continue
        if s.startswith("|") and i + 1 < n and re.match(r"^\s*\|?\s*:?-{2,}", lines[i + 1]):
            emit_paras()
            hdr = [short_header(c) for c in split_row(s)]
            j = i + 2
            rows, raws = [], []
            while j < n and lines[j].strip().startswith("|"):
                rows.append(split_row(lines[j]))
                raws.append(lines[j].strip())
                j += 1
            # effective date: scan the next few non-empty lines (before next table / heading)
            eff = None
            k = j
            seen = 0
            while k < n and seen < 6:
                t = lines[k].strip()
                if t.startswith("|") or t.startswith("#"):
                    break
                if t:
                    seen += 1
                    mm = EFF_RE.search(t)
                    if mm:
                        eff = iso_from_slash(DATE_SLASH.search(mm.group(0)))
                        break
                k += 1
            if eff is None:
                # rate tables sometimes carry the date just above
                for back in range(i - 1, max(i - 4, -1), -1):
                    mm = EFF_RE.search(lines[back])
                    if mm:
                        eff = iso_from_slash(DATE_SLASH.search(mm.group(0)))
                        break
            if eff is None:
                eff = None
            ctx = " > ".join([h for _, h in heads[-2:]] + recent[-3:])
            for r, raw_line in zip(rows, raws):
                if not any(r):
                    continue
                r = (r + [""] * len(hdr))[: max(len(hdr), len(r))]
                # label columns = leading cells until the first percent-bearing cell
                lab_n = 0
                for idx, c in enumerate(r):
                    if "%" in c and idx > 0:
                        break
                    lab_n += 1
                lab_n = max(1, min(lab_n, 3))
                # if no % anywhere, first column only (or two if narrow)
                if not any("%" in c for c in r):
                    lab_n = 1 if len(r) > 2 else 1
                label = " ".join(c for c in r[:lab_n] if c and c not in ("—", "-"))
                cells = {}
                for idx in range(lab_n, len(r)):
                    h = hdr[idx] if idx < len(hdr) else f"col{idx}"
                    v = r[idx]
                    if v and v not in ("—", "-", "N/A", "None"):
                        cells[h] = v
                lab_hdr = " ".join(hdr[:lab_n])
                body = ", ".join(f"{h} {v}" for h, v in cells.items() if "payment example" not in h.lower())
                disp = f"{ctx + ' — ' if ctx else ''}{label}: {body}".strip().rstrip(":")
                if eff:
                    disp += f" (rates effective {eff})"
                u = Unit(uid, url, snap, "row", disp, ctx, label, cells, eff=eff or page_eff, pub=pub, table_id=table_id)
                u.cells["_labhdr"] = lab_hdr
                u.raw = raw_line
                units.append(u)
                uid += 1
            table_id += 1
            recent = []
            i = j
            continue
        if s.startswith("#"):
            emit_paras()
            lvl = len(s) - len(s.lstrip("#"))
            h = clean_inline(s.lstrip("#").strip())
            heads = [(l, t) for l, t in heads if l < lvl]
            if h:
                heads.append((lvl, h))
            recent = []
            i += 1
            continue
        cl = clean_inline(s)
        if JUNK_LINE.search(cl) or (df_drop and cl in df_drop):
            i += 1
            continue
        if short_label(cl) and not s.startswith(("-", "[", "!")):
            recent.append(cl)
            recent = recent[-4:]
        if s.startswith(("- ", "* ")) or re.match(r"^\d+\.\s", s):
            flush_para()
            para = [re.sub(r"^([-*]|\d+\.)\s+", "", s)]
            flush_para()
        else:
            para.append(s)
        i += 1
    emit_paras()
    return units, uid


def boilerplate_lines(pages, min_pages: int = 90) -> set[str]:
    """Lines repeated on a large share of pages in one snapshot (nav, footer, cookie banners)."""
    c: Counter = Counter()
    for p in pages:
        seen = set()
        for ln in p.markdown.split("\n"):
            cl = clean_inline(ln.strip())
            if 12 <= len(cl) <= 400 and cl not in seen:
                seen.add(cl)
                c[cl] += 1
    return {k for k, v in c.items() if v >= min_pages}
