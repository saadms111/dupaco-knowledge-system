"""Developer helper: ingest once, run the public eval and print each failing question in detail.

    python tools/dev_eval.py [--kit PATH_TO_KIT] [--only dup-001,dup-009] [--ask "question" [--as-of 2026-05-31]]
"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--kit", default=str(ROOT.parent / "kit" / "hackathon-knowledge-kit-participant"))
ap.add_argument("--eval", default=None)
ap.add_argument("--only", default=None)
ap.add_argument("--ask", default=None)
ap.add_argument("--as-of", default=None)
ap.add_argument("--fresh", action="store_true")
ap.add_argument("--all", action="store_true", help="print passing questions too")
a = ap.parse_args()
kit = Path(a.kit)
sys.path.insert(0, str(kit / "harness"))
sys.path.insert(0, str(ROOT))
import run_eval
from scoring import score_item
import solution

import pickle, hashlib
CACHE = Path("/tmp/kb_cache.pkl")
src_hash = hashlib.md5(b"".join(p.read_bytes() for p in sorted((ROOT / "kb").glob("*.py")) if p.name in ("parse.py", "index.py", "textutil.py"))).hexdigest()
ks = solution.build()
t = time.time()
if CACHE.exists() and not a.fresh:
    h, snaps_idx = pickle.loads(CACHE.read_bytes())
    if h == src_hash:
        ks.snaps.extend(snaps_idx)
        for ix in snaps_idx:
            ks.engine.finalize_one(ix)
        print(f"loaded cache {time.time()-t:.1f}s", file=sys.stderr)
    else:
        CACHE.unlink()
if not ks.snaps:
    snaps = run_eval.load_snapshots(kit / "snapshots")
    for s in snaps:
        ks.ingest(s)
    CACHE.write_bytes(pickle.dumps((src_hash, ks.snaps)))
    print(f"ingest {time.time()-t:.1f}s", file=sys.stderr)
if a.ask:
    ks.engine.debug = []
    r = ks.answer(a.ask, a.as_of)
    for d in ks.engine.debug[:10]:
        print("  DBG", d)
    print(r.text, "\n--", r.confident, [s.url for s in r.sources], r.conflict_note)
    sys.exit()
items = [json.loads(l) for l in Path(a.eval or kit / "eval/public_eval.jsonl").read_text().splitlines() if l.strip()]
if a.only:
    items = [i for i in items if i["id"] in a.only.split(",")]
tot = 0
for it in items:
    t0 = time.time()
    ans = run_eval.to_answer(ks.answer(it["question"], it.get("as_of")))
    r = score_item(it, ans)
    tot += r["score"] * r.get("weight", 1)
    if r["score"] < 0.99 or a.all:
        print(f"\n[{it['id']}] {r['score']:.2f} {it['category']} :: {it['question']}")
        print("  expected:", it["expected_answer"][:200], "| must:", it.get("must_include"), "| not:", it.get("must_not_include"))
        print("  missed:", r["missed"], "trap:", r["trap_hits"], "conf:", ans.confident)
        print("  ANSWER:", ans.text[:700].replace("\n", "\n    "))
        print("  src:", [s.url for s in ans.sources][:4])
print("\nTOTAL", round(tot / sum(i.get('weight', 1) for i in items), 4))
