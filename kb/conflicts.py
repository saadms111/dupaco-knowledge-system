"""Contradiction detection across pages and across snapshots.

Three detectors, all deterministic:

1. Rate/fee table rows: the same row (same label + same column set) seen with different numbers
   - on different pages of one snapshot (a stale calculator / blog copy next to the rate sheet), or
   - in different snapshots (the value changed over time).
   Winner = newest "effective as of" date, then the authoritative page type, then the latest snapshot.
2. Repeated boilerplate facts in press releases/blogs ("... 600 employees and 23 branch office
   locations"): near-identical sentences whose numbers differ. Winner = newest publication date.
3. Published branch-hour schedules that differ from branch to branch.

Plus link changes (an anchor whose target changed between snapshots, e.g. old info.dupaco.com links).
"""
from __future__ import annotations

import re
from collections import defaultdict

from .cite import literal_span
from .index import SnapIndex
from .parse import Unit, url_path
from .query import norm_label, split_sentences
from .textutil import tokenize

try:
    from contract import Conflict, Source  # type: ignore
except Exception:  # pragma: no cover
    from .contract_fallback import Conflict, Source  # type: ignore

PRODUCT_CTX = {"business", "ira", "roth", "traditional", "health", "student"}
RATE_COLS = ("APY", "Rate", "Dividend Rate", "APR")
FILLER = {"over", "nearly", "more", "than", "about", "approximately", "almost", "just", "around", "roughly", "exceeding", "the", "a", "an"}


def _pct(v: str):
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", v)
    return float(m.group(1)) if m else None


def _fmt(x: float) -> str:
    s = f"{x:.3f}".rstrip("0")
    if len(s.split(".")[1]) < 2:
        s = f"{x:.2f}"
    return s + "%"


def _hyphen_variants(label: str) -> str:
    return re.sub(r"\b(\d+)\s+(month|months|year|years)\b", lambda m: f"{m.group(1)}-{m.group(2).rstrip('s')}", label, flags=re.I)


def _ctx_sim(a: set, b: set) -> float:
    if not a or not b:
        return 1.0
    return len(a & b) / max(1, min(len(a), len(b)))


# ----------------------------------------------------------------------------- 1. table rows
def row_conflicts(snaps: list[SnapIndex]) -> list[Conflict]:
    obs: dict[tuple, list[dict]] = defaultdict(list)
    # first pass (linear): model-year start years per table, so labels that roll forward can be ranked
    year_starts: dict[tuple, list[int]] = defaultdict(list)
    for idx in snaps:
        for u in idx.units:
            m = u.kind == "row" and re.match(r"\d{4}", u.label)
            if m and int(m.group(0)) not in year_starts[(idx.snap_idx, u.url, u.table_id)]:
                year_starts[(idx.snap_idx, u.url, u.table_id)].append(int(m.group(0)))
    for v in year_starts.values():
        v.sort()
    for idx in snaps:
        for u in idx.units:
            if u.kind != "row":
                continue
            if any(k.startswith("col") for k in u.cells):
                continue
            vals = {}
            for c in RATE_COLS:
                if c in u.cells and _pct(u.cells[c]) is not None:
                    vals[c] = _pct(u.cells[c])
            if not vals or not u.label:
                continue
            hdr = tuple(sorted(k for k in u.cells if not k.startswith("_") and "payment" not in k.lower()))
            lk = norm_label(u.label)
            my = re.search(r"(\d{4})\s*[-–]\s*(\d{2,4})\s+model year.*?(\d+)\s*-?\s*months?", u.label, re.I)
            if my:
                starts = year_starts[(idx.snap_idx, u.url, u.table_id)]
                rank = starts.index(int(my.group(1))) if int(my.group(1)) in starts else -1
                lk = f"auto-model-year-rank{rank}-{my.group(3)}mo"
                hdr = ("APR",) if "APR" in u.cells else hdr
            elif re.match(r"^\d{4}\s+model year", u.label, re.I):
                m2 = re.search(r"(\d+)\s*-?\s*months?", u.label, re.I)
                lk = f"auto-model-year-oldest-{m2.group(1) if m2 else ''}"
            obs[(lk, hdr)].append(
                {"snap": idx.snap_idx, "date": idx.taken_on, "sid": idx.snapshot_id, "u": u, "vals": vals,
                 "ctx": set(tokenize(u.ctx)) - {"rate", "rates", "home", "loan"}})

    out: list[Conflict] = []
    seen_keys: set = set()
    for (lab, hdr), items in obs.items():
        # sub-cluster by context similarity so unrelated tables with the same label are not mixed
        groups: dict[frozenset, list[dict]] = defaultdict(list)
        for it in items:
            groups[frozenset(it["ctx"] & PRODUCT_CTX)].append(it)
        clusters = list(groups.values())
        for cl in clusters:
            col = next((c for c in RATE_COLS if all(c in x["vals"] for x in cl)), None)
            if col is None:
                continue
            distinct = {}
            for x in sorted(cl, key=lambda x: x["snap"]):
                distinct.setdefault(x["vals"][col], x)
            if len(distinct) < 2:
                continue
            # is any of it real? ignore pure-noise (e.g. identical digits reformatted)
            # winner: latest snapshot, then newest effective date, then authority
            last_snap = max(x["snap"] for x in cl)
            latest = [x for x in cl if x["snap"] == last_snap]
            latest.sort(key=lambda x: (round(x["u"].prior, 1), x["u"].eff or ""), reverse=True)
            win = latest[0]
            same_snap_diff = {x["vals"][col] for x in latest}
            u = win["u"]
            label = u.label
            ctx_last = [h.strip() for h in u.ctx.split(">")][-1] if u.ctx else ""
            topic = f"{label} ({ctx_last}) {_hyphen_variants(label)}".strip()
            ordered = sorted(distinct.items(), key=lambda kv: kv[1]["snap"])
            values = []                      # every rate-like number seen for this row (rate and APR), oldest first
            for _, x in ordered:
                for c in RATE_COLS:
                    if c in x["vals"] and _fmt(x["vals"][c]) not in values:
                        values.append(_fmt(x["vals"][c]))
            extra = [f"{c} {_fmt(win['vals'][c])}" for c in RATE_COLS if c != col and c in win["vals"]]
            resolution = _fmt(win["vals"][col]) + (f" ({', '.join(extra)})" if extra else "")
            sources = []
            seen_urls = set()
            for v, x in ordered:
                key = (x["u"].url, x["sid"])
                if key not in seen_urls:
                    seen_urls.add(key)
                    sources.append(Source(url=x["u"].url, snapshot_id=x["sid"], quote=x["u"].text[:160]))
            if len(same_snap_diff) > 1:
                stale = [x for x in latest if x["vals"][col] != win["vals"][col]]
                reason = (f"Pages disagree in the latest snapshot: {url_path(win['u'].url)} shows {_fmt(win['vals'][col])}"
                          f" (effective {win['u'].eff or 'n/a'}) but {url_path(stale[0]['u'].url)} shows {_fmt(stale[0]['vals'][col])}"
                          f" (effective {stale[0]['u'].eff or 'n/a'}). Chose the newest effective date / the official rate or product page; "
                          f"the other copy is stale.")
            else:
                first = ordered[0][1]
                reason = (f"Changed over time: {_fmt(ordered[0][0])} as of {first['date']} -> {_fmt(win['vals'][col])} as of {win['date']}. "
                          f"The newest snapshot (page {url_path(win['u'].url)}, effective {win['u'].eff or 'n/a'}) is current.")
            key = (norm_label(label), tuple(sorted(values)))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            out.append(Conflict(topic=topic, values=values, sources=sources[:6], resolution=resolution, reason=reason))
    return out


# ----------------------------------------------------------------------------- 1b. changed figures in prose
def text_change_conflicts(snaps: list[SnapIndex]) -> list[Conflict]:
    """Same page, same sentence template, different %/$ figure in a later snapshot (prose or key: value lines)."""
    if len(snaps) < 2:
        return []
    seen: dict[tuple, dict] = {}
    for idx in snaps:
        for u in idx.units:
            if u.kind != "text" or "/calculators" in u.url or "/business-calculators" in u.url:
                continue
            for st in split_sentences(u.text.replace(" ; ", ". ")):
                if re.search(r"over the life|illustrative|payment example|for example|you borrow|you will pay", st, re.I):
                    continue
                if not (12 <= len(st) <= 200) or not re.search(r"[%$]", st):
                    continue
                nums = tuple(re.findall(r"\$?\d[\d,]*(?:\.\d+)?\s*%?", st))
                if not nums:
                    continue
                tpl = re.sub(r"\$?\d[\d,]*(?:\.\d+)?\s*%?", "#", st.lower())
                tpl = re.sub(r"[^a-z#]+", " ", tpl).strip()
                if len(tpl.split()) < 3:
                    continue
                d = seen.setdefault((u.url, tpl), {"obs": []})
                d["obs"].append((idx.snap_idx, nums, st, idx))
    out = []
    for (url, tpl), d in seen.items():
        obs = sorted(d["obs"], key=lambda o: o[0])
        sigs = []
        for o in obs:
            if o[1] not in sigs:
                sigs.append(o[1])
        if len(sigs) < 2:
            continue
        last = obs[-1]
        # the figure must have *changed* and the newest observation must be the latest snapshot
        if last[3] is not snaps[-1] and last[0] != len(snaps) - 1:
            continue
        values = [" ".join(x.strip() for x in sg) for sg in sigs]
        topic = re.sub(r"\s+", " ", last[2])[:110]
        srcs = [Source(url=url, snapshot_id=o[3].snapshot_id, quote=o[2][:160]) for o in (obs[0], obs[-1])]
        out.append(Conflict(topic=topic, values=values, sources=srcs, resolution=values[-1],
                            reason=f"The figure on {url_path(url)} changed between snapshots ({obs[0][3].taken_on}: {values[0]} -> {last[3].taken_on}: {values[-1]}); the newest snapshot is current."))
    return out[:30]


# ----------------------------------------------------------------------------- 2. repeated facts in dated pages
NUM_WORD = re.compile(r"(\d[\d,]*(?:\.\d+)?)(?:\s+([A-Za-z%]+))?")
ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")
ORD_RE = re.compile(r"\b(" + "|".join(ORDINALS) + r")\s+(time|year in a row|consecutive year)\b", re.I)


def _template(st: str) -> tuple[str, tuple]:
    """Sentence with numbers masked, plus each number with the word after it ("24 branch")."""
    nums = tuple(f"{m.group(1)} {m.group(2)}".strip() if m.group(2) else m.group(1) for m in NUM_WORD.finditer(st))
    words = [w for w in re.findall(r"[a-z]+|\d[\d,]*(?:\.\d+)?", st.lower()) if w not in FILLER]
    return " ".join("#" if w[0].isdigit() else w for w in words), nums


def _dated_sentences(idx: SnapIndex):
    for u in idx.units:
        if u.kind == "text" and u.pub:
            for st in split_sentences(u.text):
                if 30 <= len(st) <= 220:
                    yield u, st


def fact_conflicts(snaps: list[SnapIndex]) -> list[Conflict]:
    """Boilerplate such as "... over 600 employees and 24 branch office locations" repeated across dated
    press releases with different figures. Newest publication date wins."""
    idx = snaps[-1]
    groups: dict[str, list[tuple]] = defaultdict(list)
    for u, st in _dated_sentences(idx):
        tpl, nums = _template(st)
        if nums and re.search(r"branch|employee|member|asset|location", tpl):
            groups[tpl].append((u, st, nums))
    out = []
    for tpl, mem in groups.items():
        if len(mem) < 3 or len({m[2] for m in mem}) < 2 or len({m[0].url for m in mem}) < 3:
            continue
        mem.sort(key=lambda m: m[0].pub)
        newest = mem[-1]
        width = len(newest[2])
        vals, win = [], []
        for pos in range(width):                       # only the positions whose figure actually differs
            seen = [m[2][pos] for m in mem if len(m[2]) == width]
            if len(set(seen)) > 1:
                for v in dict.fromkeys(seen):
                    if v not in vals:
                        vals.append(v)
                win.append(newest[2][pos])
        if not vals:
            continue
        out.append(Conflict(
            topic=re.sub(r"\s+", " ", newest[1])[:110], values=vals,
            sources=[Source(url=m[0].url, snapshot_id=idx.snapshot_id, quote=_quote_of(idx, m[0], m[1])) for m in (newest, mem[0])],
            resolution=" ".join(win),
            reason=f"Press releases repeat this sentence with different figures; the newest dated one ({newest[0].pub}, {url_path(newest[0].url)}) is current, older ones are stale."))
    out.sort(key=lambda c: -len(c.values))
    return out[:25]


def ordinal_conflicts(snaps: list[SnapIndex]) -> list[Conflict]:
    """"...the fourth time Forbes recognized Dupaco" vs "...the fifth time": counts of an ongoing event
    stated differently by pages of different dates. Grouped by the named entity; newest publication wins."""
    idx = snaps[-1]
    by_entity: dict[str, list[tuple]] = defaultdict(list)
    for u, st in _dated_sentences(idx):
        m = ORD_RE.search(st)
        ent = re.search(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{3,})\b", st[m.end():]) if m else None
        if m and ent:
            by_entity[(ent.group(1), "time" if m.group(2).lower() == "time" else "streak")].append((u, st, m.group(0).lower()))
    out = []
    for (ent, _kind), mem in by_entity.items():
        if len({m[2] for m in mem}) < 2 or len(mem) < 3:   # a lone quote is not a recurring boilerplate fact
            continue
        mem.sort(key=lambda m: m[0].pub)
        newest = mem[-1]
        vals = list(dict.fromkeys(m[2] for m in mem))
        for m in mem:                                   # years named in those sentences help topic matching
            for y in re.findall(r"\b20\d\d\b", m[1]):
                if y not in vals:
                    vals.append(y)
        out.append(Conflict(
            topic=f"How many times {ent} has recognized Dupaco: " + re.sub(r"\s+", " ", newest[1])[:90], values=vals,
            sources=[Source(url=m[0].url, snapshot_id=idx.snapshot_id, quote=_quote_of(idx, m[0], m[1])) for m in (newest, mem[0])],
            resolution=newest[2].split()[0] + " time" if newest[2].endswith("time") else newest[2],
            reason=f"Pages state this count differently; the newest dated page ({newest[0].pub}, {url_path(newest[0].url)}) is current."))
    return out


def _quote_of(idx: SnapIndex, u: Unit, sentence: str) -> str:
    return literal_span(idx.page_text.get(u.url, ""), sentence) or sentence[:160]


# ----------------------------------------------------------------------------- 3. hours
def hours_conflict(snaps: list[SnapIndex]) -> list[Conflict]:
    idx = snaps[-1]
    sched: dict[str, Unit] = {}
    for u in idx.units:
        if u.kind != "text" or "Lobby" not in u.text or "Monday" not in u.text:
            continue
        m = re.search(r"(Lobby\b.*?)(?:Drive-?up|$)", u.text, re.S)
        seg = re.sub(r"\s*;\s*", " ", (m.group(1) if m else u.text)).strip()[:160]
        key = re.sub(r"[^a-z0-9]", "", seg.lower())
        sched.setdefault(key, u)
    if len(sched) < 2:
        return []
    vals, srcs = [], []
    for key, u in list(sched.items())[:8]:
        m = re.search(r"(Lobby\b.*?)(?:Drive-?up|$)", u.text, re.S)
        vals.append(re.sub(r"\s*;\s*", " ", (m.group(1) if m else u.text)).strip()[:160])
        srcs.append(Source(url=u.url, snapshot_id=idx.snapshot_id, quote=vals[-1]))
    return [Conflict(topic="branch lobby hours", values=vals, sources=srcs, resolution=None,
                     reason="Different branch pages publish different lobby schedules; there is no single set of hours for all branches, so the answer must ask which branch.")]


# ----------------------------------------------------------------------------- 4. links
def link_conflicts(snaps: list[SnapIndex]) -> list[Conflict]:
    if len(snaps) < 2:
        return []
    def anchors(idx):
        d = defaultdict(set)
        for u in idx.units:
            for name, href in u.links or []:
                if "dupaco.com" in href and name.strip():
                    d[re.sub(r"\W+", " ", name.lower()).strip()].add(href.rstrip("/"))
        return d
    first, last = anchors(snaps[0]), anchors(snaps[-1])
    out = []
    for name, old in first.items():
        new = last.get(name)
        if not new or old & new or len(name) < 6:
            continue
        old_h = sorted(old - new)[0]
        new_h = sorted(new)[0]
        if old_h.split("//")[-1].split("/")[0] == new_h.split("//")[-1].split("/")[0] and "info.dupaco" not in old_h:
            continue
        out.append(Conflict(topic=f"link for '{name}'", values=[old_h, new_h],
                            sources=[Source(url=old_h, snapshot_id=snaps[0].snapshot_id), Source(url=new_h, snapshot_id=snaps[-1].snapshot_id)],
                            resolution=new_h, reason="Link target changed between snapshots; the newest snapshot's link is current."))
    return out[:20]


def _confidence_tier(c: Conflict) -> int:
    """0 = the site contradicts itself right now (stale copy next to the official value); 1 = repeated facts that
    disagree; 2 = a value that was simply updated over time; 3 = structural notes (hours, links)."""
    r = c.reason or ""
    if r.startswith("Pages disagree"):
        return 0
    if r.startswith(("Press releases", "Pages state")):
        return 1
    if r.startswith(("Changed over time", "The figure on")):
        return 2
    return 3


def find_conflicts(snaps: list[SnapIndex]) -> list[Conflict]:
    if not snaps:
        return []
    out: list[Conflict] = []
    seen: set[frozenset] = set()
    for n, detector in enumerate((row_conflicts, text_change_conflicts, fact_conflicts, ordinal_conflicts, hours_conflict, link_conflicts)):
        found = detector(snaps)
        if n:                                   # prose detectors: drop fragments and repeats of figures already reported
            found = _tidy(found, seen)
        else:
            seen |= {s for s in map(_figures, found) if len(s) >= 2}
        out += found
    return sorted(out, key=_confidence_tier)     # stable: strongest evidence first


_FRAGMENT = re.compile(r"^\d{1,2},\s")         # sentence cut at an abbreviation: "30, 2023, to 5,450 ..."
_FIG = re.compile(r"[\d,]*\.?\d+(?=\s?%)|(?<=\$)[\d,]*\.?\d+")


def _figures(c: Conflict) -> frozenset:
    return frozenset(round(float(n.replace(",", "")), 2) for v in c.values for n in _FIG.findall(v) if n.strip(",."))


def _tidy(found: list[Conflict], seen: set) -> list[Conflict]:
    keep = []
    for c in found:
        if _FRAGMENT.match(c.topic):
            continue
        c.topic = re.sub(r"\.{2,}$", ".", c.topic)
        sig = _figures(c)
        if len(sig) >= 2:
            if sig in seen:
                continue
            seen.add(sig)
        keep.append(c)
    return keep
