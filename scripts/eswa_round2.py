"""Second-round replay analyses for the ESWA study (no language model).

tune   every parametric recency rule gets the same tuning budget: Generative Agents decay per episode,
       MemoryBank strength gain per recall, CPD time constant tau. Each configuration is replayed on 10 development
       plants (seeds 200-209, never used elsewhere), the 40 evaluation plants and the 10 SDR operators
       under 7 feedback conditions. Selection: best mean precision on the development plants for the
       generated plants; leave-one-operator-out on the SDR operators.
seeds  10 further feedback seeds (and noise-structure seeds) per cell for the main policies at p=0.4
       under independent, systematic and self-reinforcing (echo) noise: variance due to noise realisation.
tie    retrieval ties broken at random instead of by support (clean and independent p=0.4).

Usage: python scripts/eswa_round2.py tune|seeds|tie --jobs 18
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import replay_engine as R  # noqa: E402
import eswa_replay_grid as G  # noqa: E402

DEV = [f"d{s}" for s in range(200, 210)]
TEST = G.MAIN + G.EXTRA + G.CALIB
SDR = ["sdr:" + n for n in G.SDR]
CONDS = [("iid", 0.0), ("iid", 0.2), ("iid", 0.4), ("fault", 0.4), ("burst", 0.4), ("systematic", 0.4), ("echo", 0.4)]
TUNE = ([("genagents", {"ga_decay": d}) for d in (0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999)]
        + [("memorybank", {"mb_gain": u}) for u in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)]
        + [("rcpost_decay", {"p_hat": 0.2, "tau": t}) for t in (100.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0)])
MAINPOL = [("fifo", {}), ("lru", {}), ("lfu", {}), ("rc", {}), ("support", {}), ("enn", {}), ("memorybank", {}),
           ("genagents", {}), ("rcpost", {"p_hat": 0.2}), ("rcpost_decay", {"p_hat": 0.2, "tau": 1000.0})]


def load(name):
    if name in DEV:
        return R.generated_plant(REPO / "runs" / "dev_worlds" / name)
    return G.load(name)


def lab(pol, kw):
    return pol + "".join(f"_{k}{v:g}" if isinstance(v, float) else f"_{k}{v}" for k, v in sorted(kw.items()))


def job_tune(name):
    a = load(name)
    return [{"plant": name, "policy": pol, "cfg": lab(pol, kw), "model": m, "p": p,
             "pi": R.summarize(R.replay(*a, policy=pol, model=m, p=p, trace=False, **kw))["pi"]}
            for pol, kw in TUNE for m, p in CONDS]


def job_seeds(name):
    a = load(name)
    rows = []
    for seed in range(1, 11):
        for m in ("iid", "systematic", "echo"):
            for pol, kw in MAINPOL:
                s = R.summarize(R.replay(*a, policy=pol, model=m, p=0.4, seed=seed, struct_seed=1000 + seed,
                                         trace=False, **kw))
                rows.append({"plant": name, "policy": lab(pol, kw), "model": m, "p": 0.4, "seed": seed, "pi": s["pi"]})
    return rows


def job_tie(name):
    a = load(name)
    return [{"plant": name, "policy": lab(pol, kw), "model": "iid", "p": p, "tie": "random",
             "pi": R.summarize(R.replay(*a, policy=pol, p=p, tie="random", trace=False, **kw))["pi"]}
            for pol, kw in MAINPOL for p in (0.0, 0.4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tune", "seeds", "tie"])
    ap.add_argument("--jobs", type=int, default=18)
    x = ap.parse_args()
    plants = {"tune": DEV + TEST + SDR, "seeds": TEST + SDR, "tie": TEST + SDR}[x.what]
    fn = {"tune": job_tune, "seeds": job_seeds, "tie": job_tie}[x.what]
    with Pool(x.jobs) as pool:
        rows = [r for part in pool.imap_unordered(fn, plants) for r in part]
    out = REPO / "docs" / "eswa" / f"round2_{x.what}.json"
    out.write_text(json.dumps(rows), encoding="utf-8")
    print("rows", len(rows), "->", out)


if __name__ == "__main__":
    main()
