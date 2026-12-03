"""Dedicated answer paths for link and branch-hours questions (mixed into QAEngine)."""
from __future__ import annotations

import re

from .cite import MAX_QUOTE
from .parse import url_path
from .textutil import STOP, tokenize

try:  # contract types live in the harness; fall back to local copies so the module is importable anywhere
    from contract import Answer, Source  # type: ignore
except Exception:  # pragma: no cover
    from .contract_fallback import Answer, Source  # type: ignore

from .query import LIGHT, _toks_all, url_tokens


class IntentMixin:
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
        return Answer(text=txt, sources=[Source(url=u.url, snapshot_id=idx.snapshot_id, quote=self._quote(idx, u, u.text))], confident=True)

    # -- hours
    TIME_RE = re.compile(r"\d{1,2}(?::\d{2})?\s*[ap]\.?m\.?", re.I)
    PLACE_SKIP = {"nearest", "closest", "local", "main", "any", "each", "every", "other", "another", "avenue", "street", "branch", "dupaco", "lobby", "hour", "ave", "road", "drive", "monday", "friday", "saturday", "sunday", "location"}

    def _answer_hours(self, qi, idx, cands) -> Answer | None:
        place = []
        names = re.findall(r"(?<![.?!]\s)(?<!^)\b([A-Z][a-zA-Z]{3,})\b", qi.raw)
        # case-insensitive too: "... for the mullan avenue branch" must still be recognised as a named branch
        for m in re.finditer(r"\b(?:for|at|of|in)\s+(?:the\s+)?((?:[a-z][\w'-]*\s+){1,2})(?:branch|office|location)\b", qi.lower):
            names += m.group(1).split()
        for w in names:
            tk = tokenize(w)
            if tk and tk[0] not in self.PLACE_SKIP and tk[0] not in STOP and tk[0] not in place:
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
            srcs.append(Source(url=u.url, snapshot_id=idx.snapshot_id, quote=self._quote(idx, u, seg)))
        contact = next((u for u in idx.page_text if url_path(u) == "/contact"), None)
        if contact and contact not in [x.url for x in srcs]:
            line = next((ln.strip() for ln in idx.page_text[contact].split("\n") if re.search(r"lobby|hours|monday|8:30", ln, re.I)), "")
            if line:                       # cite the contact page only when it really states hours
                srcs.append(Source(url=contact, snapshot_id=idx.snapshot_id, quote=line[:MAX_QUOTE]))
        if not place:
            lines.append("Which branch are you interested in? I can look up that location.")
        return Answer(text="\n".join(lines), sources=srcs, confident=True,
                      conflict_note="Different branches publish different schedules; no single set of hours applies to every branch.")
