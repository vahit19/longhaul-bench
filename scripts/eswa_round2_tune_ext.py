"""Usage: python scripts/eswa_round2_tune_ext.py JOBS edge|dsupport|dsupport_fine
Extends the tuning grid of eswa_round2.py where the best value lay on the grid edge
(Generative Agents decay 0.5-0.8, MemoryBank gain 100-1000) and tunes the decayed-support rule (lam 0.8-1); appends to docs/eswa/round2_tune.json."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
import eswa_round2 as X  # noqa: E402

SETS = {  # run in this order; each appends to round2_tune.json
    "edge": [("genagents", {"ga_decay": d}) for d in (0.5, 0.7, 0.8)] + [("memorybank", {"mb_gain": u}) for u in (100.0, 300.0, 1000.0)],
    "dsupport": [("dsupport", {"lam": l}) for l in (0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 1.0)],
    "dsupport_fine": [("dsupport", {"lam": l}) for l in (0.9993, 0.9995, 0.9997)],
}
X.TUNE = SETS[sys.argv[2] if len(sys.argv) > 2 else "edge"]  # module level: spawned workers re-import this file

if __name__ == "__main__":
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        rows = [r for part in pool.imap_unordered(X.job_tune, X.DEV + X.TEST + X.SDR) for r in part]
    f = REPO / "docs" / "eswa" / "round2_tune.json"
    old = json.load(open(f))
    keep = {r["cfg"] for r in rows}
    f.write_text(json.dumps([r for r in old if r["cfg"] not in keep] + rows), encoding="utf-8")
    print("appended", len(rows))
