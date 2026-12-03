"""Per-snapshot BM25 index over units, with URL-authority priors."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from .parse import Unit, url_path
from .textutil import tokenize

K1, B = 1.4, 0.6


def authority_prior(url: str) -> float:
    """How much we trust a page type to hold the *current, official* value.

    Product / rate pages are authoritative; calculators, landing pages and old blog/press
    material often keep stale numbers, so they are discounted (but not ignored: press releases
    are the only source for events, openings, closures and awards)."""
    p = url_path(url)
    if p in ("/rates", "/business-rates"):
        return 1.35
    if re.match(r"^/(personal|business)(/|$)", p) and not p.startswith(("/business/resources",)):
        return 1.2
    if p in ("/", "/contact", "/about", "/about/join", "/checking", "/loans", "/personal-loans", "/membership", "/shine",
             "/about/member-services", "/mortgage-refi", "/earn-more", "/online-and-mobile-banking/mobile-payments"):
        return 1.15
    if p.startswith("/calculators") or p.startswith("/business-calculators"):
        return 0.55
    if p.startswith("/hubfs"):
        return 0.8
    if p.startswith(("/newsroom", "/learn", "/resources", "/business/resources", "/dupacodaily")) or re.match(r"^/\d{4}/", p):
        return 0.75
    if p.endswith("-lp") or p in ("/offer-expired", "/not-for-sale", "/thankuse"):
        return 0.7
    return 0.9


class SnapIndex:
    def __init__(self, snap_idx: int, snapshot_id: str, taken_on: str):
        self.snap_idx = snap_idx
        self.snapshot_id = snapshot_id
        self.taken_on = taken_on
        self.units: list[Unit] = []
        self.by_uid: dict[int, Unit] = {}
        self.post: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.dlen: dict[int, int] = {}
        self.avgdl = 1.0
        self.df: Counter = Counter()
        self.page_text: dict[str, str] = {}
        self.page_title: dict[str, str] = {}
        self.vocab_all: set[str] = set()
        self.label_index: dict[str, list[str]] = defaultdict(list)

    def add_units(self, units: list[Unit]):
        for u in units:
            u.prior = authority_prior(u.url)
            ctx_toks = tokenize(u.ctx)
            body = tokenize(u.text)
            low = (u.ctx + " " + u.label).lower()
            if u.kind == "row":
                if "home loan" in low or re.match(r"^(purchase|refinance):", u.label.lower()):
                    body = body + ["mortgage"]
                if "certificate" in low or re.search(r"\b\d+ months?\b", u.label.lower()) and "ira" not in low and "auto" not in low:
                    body = body + ["cd", "certificate"]    # older snapshots label these rows only by term
            u.toks = body
            allt = body + ctx_toks + tokenize(url_path(u.url).replace("/", " ").replace("-", " "))
            tf = Counter(allt)
            for t, c in tf.items():
                self.post[t].append((u.uid, c))
            self.dlen[u.uid] = len(allt)
            self.units.append(u)
            self.by_uid[u.uid] = u
            if u.kind == "row":
                val = ", ".join(f"{k} {v}" for k, v in u.cells.items() if not k.startswith("_") and "payment" not in k.lower())
                key = re.sub(r"[^a-z0-9$.+ ]", " ", u.label.lower()) + "|" + re.sub(r"[^a-z0-9$.+ ]", " ", u.ctx.split(">")[-1].lower())
                self.label_index[key.replace(",", "")].append(val)
        self.vocab_all |= set(self.post)

    def finalize(self):
        self.N = len(self.units)
        self.avgdl = sum(self.dlen.values()) / max(1, self.N)
        self.idf: dict[str, float] = {}
        for t, pl in self.post.items():
            n = len(pl)
            self.idf[t] = math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def search(self, qterms: list[str], topn: int = 80) -> list[tuple[float, Unit]]:
        scores: dict[int, float] = defaultdict(float)
        for t in set(qterms):
            pl = self.post.get(t)
            if not pl:
                continue
            idf = self.idf[t]
            for uid, tf in pl:
                dl = self.dlen[uid]
                scores[uid] += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl / self.avgdl))
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:topn]
        return [(s, self.by_uid[uid]) for uid, s in ranked]
