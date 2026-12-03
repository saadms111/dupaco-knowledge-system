import sys, time, pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
kit = ROOT.parent / "kit" / "hackathon-knowledge-kit-participant"
sys.path.insert(0, str(kit / "harness")); sys.path.insert(0, str(ROOT))
import solution
ks = solution.build()
h, snaps = pickle.loads(Path("/tmp/kb_cache.pkl").read_bytes())
ks.snaps.extend(snaps)
t = time.time()
cs = ks.conflicts()
print("conflicts:", len(cs), f"{time.time()-t:.1f}s")
import collections
kinds = collections.Counter(("row" if "%" in (c.values[0] if c.values else "") else "other") for c in cs)
print(kinds)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
for c in cs[:n]:
    print("-", c.topic[:90], "|", c.values[:5], "->", c.resolution)
    if len(sys.argv) > 2: print("    ", c.reason[:250])
