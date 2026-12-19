"""Recall precision over the episode stream (10 equal bins) by exact replay -> docs/eswa/time_curves.json."""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eswa_replay_grid as g  # noqa: E402
import replay_engine as R  # noqa: E402

POLS = [("fifo", {}), ("lru", {}), ("support", {}), ("rcpost", {"p_hat": 0.2}),
        ("rcpost_decay", {"p_hat": 0.2, "tau": 1000.0}), ("dsupport", {"lam": 0.999})]
BINS = 10


def job(name):
    a = g.load(name)
    out = []
    for pol, kw in POLS:
        for p in (0.0, 0.4):
            recs = [r for r in R.replay(*a, policy=pol, p=p, trace=False, **kw)]
            n = len(recs)
            for b in range(BINS):
                part = recs[b * n // BINS:(b + 1) * n // BINS]
                c = sum(r["label"] == "correct" for r in part)
                m = sum(r["label"] == "misleading" for r in part)
                out.append({"plant": name, "policy": g.label(pol, kw), "p": p, "bin": b,
                            "pi": c / (c + m) if c + m else None})
    return out


if __name__ == "__main__":
    plants = g.MAIN + g.EXTRA + g.CALIB + ["sdr:" + n for n in g.SDR]
    with Pool(18) as pool:
        rows = [r for part in pool.imap_unordered(job, plants) for r in part]
    out = Path(__file__).resolve().parents[1] / "docs" / "eswa" / "time_curves.json"
    out.write_text(json.dumps(rows), encoding="utf-8")
    print("rows", len(rows), "->", out)
