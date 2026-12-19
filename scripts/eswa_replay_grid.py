"""Replay grids for the ESWA study (no language model; scripts/replay_engine.py).

grid 'policies': maintenance policy x feedback model x miscoding rate (x delay), budget 100, k 3,
    on the 5 released plants, 30 further plants (seeds 100-129) and 5 AI4I-calibrated
    imbalanced plants (seeds 42-46). For every cell: recall precision pi, share omega,
    coincidental share, erosion-law prediction from the same policy's clean run, displacement
    against the clean run, final case-base purity.
grid 'budget': budget B x retrieval depth k x policy at p in {0, 0.4}, iid feedback.

Usage: python scripts/eswa_replay_grid.py policies --out docs/eswa/grid_policies.json [--jobs 18]
       python scripts/eswa_replay_grid.py budget   --out docs/eswa/grid_budget.json
"""

from __future__ import annotations

import argparse
import os
import json
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import replay_engine as R  # noqa: E402

MAIN = ["m4_night1", "repl_w43", "repl_w44", "repl_w45", "repl_w46"]
EXTRA = [f"s{s}" for s in range(100, 130)]
CALIB = [f"c{s}" for s in range(42, 47)]

POLICIES = [("fifo", {}), ("compress", {}), ("lru", {}), ("lfu", {}), ("rc", {}),
            ("support", {}),                                   # uses + 2 * support (released)
            ("posterior", {"p_hat": 0.2}),                      # derived rule, fixed p_hat
            ("posterior_oracle", {}),                           # derived rule, p_hat = true p
            ("rcpost", {"p_hat": 0.2}),                         # coverage x P(correct | support)
            ("rcpost_oracle", {}),
            ] + [("rcpost", {"p_hat": ph}) for ph in (0.05, 0.1, 0.4)]   + [("rcpost_decay", {"p_hat": 0.2, "tau": t}) for t in (250.0, 500.0, 1000.0, 2000.0, 4000.0)]   + [("rcpost_decay", {"p_hat": ph, "tau": 1000.0}) for ph in (0.05, 0.4)] + [("weighted", {"w": w}) for w in (0.0, 0.25, 0.5, 1.0, 4.0, 8.0, 16.0, float("inf"))]
POLICIES += [("memorybank", {}), ("genagents", {})]   # agent-memory forgetting baselines
POLICIES += [("enn", {}),                                                   # Wilson editing (noise-robust CBM)
             ("rc_decay", {"tau": 1000.0}), ("post_decay", {"p_hat": 0.2, "tau": 1000.0}),   # 2x2x2 ablation
             ("rcpost_tielru", {"p_hat": 0.2}),                             # RC-posterior, LRU tie-breaking
             ("rcpost_decay", {"p_hat": 0.2, "tau": 1000.0, "refresh": "conf"}),   # age not refreshed by recall
             ("rcpost_comp_decay", {"p_hat": 0.2, "tau": 1000.0}),          # posterior from competing supports
             ("dsupport", {"lam": 0.999})]                                  # decayed support, lam = exp(-1/1000)
ONLY = set(filter(None, os.environ.get("GRID_ONLY", "").split(",")))  # restrict to these base policies
if ONLY:
    POLICIES = [x for x in POLICIES if x[0] in ONLY]
MODELS = ["iid", "fault", "burst", "systematic", "echo"]
PS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6]
DELAYS = [10, 50]


SDR = sorted(d.name for d in (REPO / "runs" / "sdr_plants").iterdir() if d.is_dir())     if (REPO / "runs" / "sdr_plants").exists() else []


def load(name):
    if name.startswith("sdr:"):
        return R.generated_plant(REPO / "runs" / "sdr_plants" / name[4:], probe_size=5, probe_every=50, limit=2000)
    if name in MAIN:
        return R.plant(name)
    d = REPO / "runs" / ("replay_worlds" if name.startswith("s") else "calibrated_worlds") / name
    return R.generated_plant(d)


def pol_kwargs(pol, extra, p):
    kw = dict(extra)
    if pol.endswith("_oracle"):
        kw["p_hat"] = max(p, 0.01)
        pol = pol[:-len("_oracle")]
    return pol, kw


def label(pol, extra):
    return (pol + (f"_w{extra['w']}" if "w" in extra else "") + (f"_ph{extra['p_hat']}" if "p_hat" in extra else "")
            + (f"_tau{int(extra['tau'])}" if "tau" in extra else "") + (f"_{extra['refresh']}" if "refresh" in extra else "") + (f"_lam{extra['lam']}" if "lam" in extra else ""))


def job_policies(name):
    args = load(name)
    rows = []
    for pol0, extra in POLICIES:
        pol, kw = pol_kwargs(pol0, extra, 0.0)
        clean = R.replay(*args, policy=pol, p=0.0, **kw)
        for model in MODELS:
            for p in PS:
                if p == 0.0 and model != "iid":
                    continue
                pol, kw = pol_kwargs(pol0, extra, p)
                recs = clean if (p == 0.0 and not pol0.endswith("_oracle")) else R.replay(*args, policy=pol, model=model, p=p, **kw)
                s = R.summarize(recs)
                s.update({"plant": name, "policy": label(pol0, extra), "model": model, "p": p, "delay": 0,
                          "law": R.thinning_law(clean, p), "displacement": R.displacement(clean, recs),
                          "purity": next((r["purity"] for r in reversed(recs) if r.get("purity") is not None), None),
                          "wrong_share": recs[-1].get("wrong_share"), "evictions": recs[-1].get("evictions"),
                          "decay_changed": recs[-1].get("decay_changed")})
                rows.append(s)
        if (pol0, extra.get("p_hat")) in (("fifo", None), ("compress", None), ("lfu", None), ("rc", None),
                                          ("support", None), ("rcpost", 0.2)) or (pol0, extra.get("tau")) == ("rcpost_decay", 1000.0) and extra.get("p_hat") == 0.2:
            for d in DELAYS:
                for p in (0.0, 0.4):
                    pol, kw = pol_kwargs(pol0, extra, p)
                    recs = R.replay(*args, policy=pol, p=p, delay=d, **kw)
                    s = R.summarize(recs)
                    s.update({"plant": name, "policy": label(pol0, extra), "model": "iid", "p": p, "delay": d})
                    rows.append(s)
    return rows


def job_budget(name):
    args = load(name)
    rows = []
    for pol0, extra in [x for x in [x for x in POLICIES if x[0] in ("fifo", "lru", "lfu", "rc", "support", "memorybank", "genagents", "dsupport")]
                        + [("rcpost", {"p_hat": 0.2}), ("rcpost_decay", {"p_hat": 0.2, "tau": 1000.0})]
                        if not ONLY or x[0] in ONLY]:
        for B in (25, 50, 100, 200, 400):
            for k in (1, 3, 5):
                for p in (0.0, 0.4):
                    pol, kw = pol_kwargs(pol0, extra, p)
                    s = R.summarize(R.replay(*args, policy=pol, p=p, budget=B, k=k, trace=False, **kw))
                    s.update({"plant": name, "policy": label(pol0, extra), "B": B, "k": k, "p": p})
                    rows.append(s)
    return rows


def job_sdr(name):
    """Real-record plants: policies x feedback models x p, safeguards, budgets."""
    rows = job_policies(name)
    args = load(name)
    for pol0, extra in [x for x in [("compress", {}), ("lru", {}), ("support", {}), ("rcpost", {"p_hat": 0.2}),
                                    ("rcpost_decay", {"p_hat": 0.2, "tau": 1000.0}), ("memorybank", {}), ("genagents", {}),
                                    ("dsupport", {"lam": 0.999})]
                        if not ONLY or x[0] in ONLY]:
        for defense in ("read", "write", "both"):
            for p in (0.0, 0.4):
                pol, kw = pol_kwargs(pol0, extra, p)
                recs = R.replay(*args, policy=pol, p=p, defense=defense, **kw)
                s = R.summarize(recs)
                s.update({"plant": name, "policy": label(pol0, extra), "model": "iid", "p": p, "delay": 0,
                          "defense": defense})
                rows.append(s)
        for B in (50, 200, 400):
            for p in (0.0, 0.4):
                pol, kw = pol_kwargs(pol0, extra, p)
                s = R.summarize(R.replay(*args, policy=pol, p=p, budget=B, trace=False, **kw))
                s.update({"plant": name, "policy": label(pol0, extra), "model": "iid", "p": p, "delay": 0, "B": B})
                rows.append(s)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", choices=["policies", "budget", "sdr"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--plants", default="all")
    a = ap.parse_args()
    if a.grid == "sdr":
        plants = ["sdr:" + n for n in SDR]
    else:
        plants = MAIN + EXTRA + CALIB if a.plants == "all" else a.plants.split(",")
    fn = {"policies": job_policies, "budget": job_budget, "sdr": job_sdr}[a.grid]
    with Pool(a.jobs) as pool:
        rows = [r for part in pool.imap_unordered(fn, plants) for r in part]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows), encoding="utf-8")
    print("rows", len(rows), "->", a.out)


if __name__ == "__main__":
    main()
