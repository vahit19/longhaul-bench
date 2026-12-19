"""Composition of the recalled blocks by exact replay -> docs/eswa/multicopy.json.

For every policy, on the 40 generated plants and the 10 service-difficulty-report plants, under clean
feedback and independent miscoding with p = 0.4 (B = 100, k = 3):
  pi      recall precision (share of knowledge-bearing episodes whose block holds the correct solution)
  multi   share of knowledge-bearing episodes whose block holds two or more records with the correct solution
  single  share with exactly one such record
The agent runs show that the accuracy gain of a correct block comes almost entirely from the 'multi' blocks
(scripts/eswa_agent_stats.py, graded), so 'multi' is the second replay quantity a retention rule controls.

Usage: python scripts/eswa_multicopy.py [--jobs 8]            -> docs/eswa/multicopy.json
       python scripts/eswa_multicopy.py --seeds [--jobs 8]    -> docs/eswa/multicopy_seeds.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import replay_engine as R  # noqa: E402
import eswa_replay_grid as G  # noqa: E402

POLICIES = [("fifo", {}), ("lru", {}), ("lfu", {}), ("rc", {}), ("enn", {}), ("support", {}), ("memorybank", {}),
            ("genagents", {}), ("rcpost", {"p_hat": 0.2}), ("dsupport", {"lam": 0.999}),
            ("rcpost_decay", {"p_hat": 0.2, "tau": 1000.0})]
GEN = list(G.MAIN) + G.EXTRA + G.CALIB


def job(name):
    args = G.load(name)
    rows = []
    for pol, kw in POLICIES:
        for p in (0.0, 0.4):
            recs = R.replay(*args, policy=pol, model="iid", p=p, **kw)
            kb = [r for r in recs if r["label"] != "none"]
            n = len(kb)
            rows.append({"plant": name, "policy": G.label(pol, kw), "p": p, "kb": n,
                         "pi": sum(r["label"] == "correct" for r in kb) / n,
                         "multi": sum(r["n_correct"] >= 2 for r in kb) / n,
                         "single": sum(r["n_correct"] == 1 for r in kb) / n})
    return rows


SEEDS = list(range(1, 11))   # the feedback seeds of the robustness replay (eswa_round2.py seeds; 7 is the main seed)
PAIR = [("dsupport", {"lam": 0.999}), ("rcpost_decay", {"p_hat": 0.2, "tau": 1000.0})]


def job_seeds(name):
    """Decayed support and CPD at p = 0.4 under feedback seeds 1-10, as in the robustness replay."""
    args = G.load(name)
    rows = []
    for pol, kw in PAIR:
        for seed in SEEDS:
            recs = R.replay(*args, policy=pol, model="iid", p=0.4, seed=seed, struct_seed=1000 + seed, **kw)
            kb = [r for r in recs if r["label"] != "none"]
            rows.append({"plant": name, "policy": G.label(pol, kw), "seed": seed,
                         "pi": sum(r["label"] == "correct" for r in kb) / len(kb),
                         "multi": sum(r["n_correct"] >= 2 for r in kb) / len(kb)})
    return rows


def main_seeds(jobs):
    with ProcessPoolExecutor(jobs) as ex:
        rows = [r for rs in ex.map(job_seeds, GEN) for r in rs]
    ds, cpd = (G.label(*x) for x in PAIR)
    out = {"rows": rows}
    for key in ("pi", "multi"):
        m = {(r["plant"], r["policy"]): [] for r in rows}
        for r in rows:
            m[(r["plant"], r["policy"])].append(r[key])
        diff = [st.mean(m[(n, cpd)]) - st.mean(m[(n, ds)]) for n in GEN]
        per_seed = [st.mean(r[key] for r in rows if r["policy"] == cpd and r["seed"] == s)
                    - st.mean(r[key] for r in rows if r["policy"] == ds and r["seed"] == s) for s in SEEDS]
        out[key] = {"cpd": st.mean(st.mean(m[(n, cpd)]) for n in GEN), "dsupport": st.mean(st.mean(m[(n, ds)]) for n in GEN),
                    "mean_diff_cpd_minus_ds": st.mean(diff), "plants_cpd_higher": sum(d > 0 for d in diff), "n_plants": len(diff),
                    "seeds_cpd_higher": sum(d > 0 for d in per_seed), "n_seeds": len(SEEDS)}
        print(key, out[key])
    (REPO / "docs" / "eswa" / "multicopy_seeds.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seeds", action="store_true", help="CPD vs decayed support at p = 0.4 over feedback seeds 1-10")
    a = ap.parse_args()
    if a.seeds:
        return main_seeds(a.jobs)
    names = GEN + [f"sdr:{s}" for s in G.SDR]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = [r for rs in ex.map(job, names) for r in rs]
    summ = {}
    for data, sel in (("generated", lambda n: not n.startswith("sdr:")), ("sdr", lambda n: n.startswith("sdr:"))):
        for pol, kw in POLICIES:
            lab = G.label(pol, kw)
            for p in (0.0, 0.4):
                x = [r for r in rows if sel(r["plant"]) and r["policy"] == lab and r["p"] == p]
                summ[f"{data}/{lab}/p{p}"] = {k: st.mean(r[k] for r in x) for k in ("pi", "multi", "single")} | {"n": len(x)}
    (REPO / "docs" / "eswa" / "multicopy.json").write_text(json.dumps({"rows": rows, "summary": summ}, indent=1), encoding="utf-8")
    for k, v in summ.items():
        print(f"{k:55s} pi={v['pi']:.3f} multi={v['multi']:.3f} single={v['single']:.3f} n={v['n']}")


if __name__ == "__main__":
    main()
