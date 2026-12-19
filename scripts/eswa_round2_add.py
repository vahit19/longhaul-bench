"""Adds the decayed-support rule (lam = 0.999) to the seed and tie-breaking replications of eswa_round2.py
(appends to docs/eswa/round2_seeds.json and round2_tie.json). Usage: python scripts/eswa_round2_add.py JOBS"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
import eswa_round2 as X  # noqa: E402

X.MAINPOL = [("dsupport", {"lam": 0.999})]

if __name__ == "__main__":
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        for what, fn in (("seeds", X.job_seeds), ("tie", X.job_tie)):
            rows = [r for part in pool.imap_unordered(fn, X.TEST + X.SDR) for r in part]
            f = REPO / "docs" / "eswa" / f"round2_{what}.json"
            old = [r for r in json.load(open(f)) if not r["policy"].startswith("dsupport")]
            f.write_text(json.dumps(old + rows), encoding="utf-8")
            print(what, "appended", len(rows), flush=True)
