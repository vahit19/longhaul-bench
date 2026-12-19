"""Summaries of the second-round replay analyses -> docs/eswa/round2_numbers.json and paper/eswa/tab_tuning_rows.tex.

tune : selection of each recency rule's parameter on the development plants (generated) and by
       leave-one-operator-out (SDR); held-out precision of the tuned rules (mean over the 7 conditions).
seeds: per policy and condition, mean over plants and seeds; SD over seeds of the plant-mean; share of
       (plant, seed) replications in which CPD is highest; plant-level CPD minus comparator averaged over seeds.
tie  : precision with random retrieval tie-breaking and the resulting ranking.
"""

from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
D, P = REPO / "docs" / "eswa", REPO / "paper" / "eswa"
HEAD = "rcpost_decay_p_hat0.2_tau1000"
NAMES = {"genagents": "GA-style", "memorybank": "MemoryBank-style", "rcpost_decay": "CPD", "dsupport": "Decayed support"}
PARAM = {"genagents": "ga_decay", "memorybank": "mb_gain", "rcpost_decay": "tau", "dsupport": "lam"}
SYM = {"genagents": "decay", "memorybank": "gain", "rcpost_decay": "$\\tau$", "dsupport": "$\\lambda$"}
out = {}


def tune():
    rows = json.load(open(D / "round2_tune.json"))
    m = defaultdict(list)  # (plant, cfg) -> pis over conditions
    pol_of = {}
    for r in rows:
        m[(r["plant"], r["cfg"])].append(r["pi"])
        pol_of[r["cfg"]] = r["policy"]
    score = {k: st.mean(v) for k, v in m.items()}
    plants = sorted({k[0] for k in score})
    dev = [p for p in plants if p.startswith("d2")]
    sdr = [p for p in plants if p.startswith("sdr:")]
    test = [p for p in plants if p not in dev and p not in sdr]
    res, lines = {}, []
    for pol in ("rcpost_decay", "genagents", "memorybank", "dsupport"):
        cfgs = sorted(c for c in pol_of if pol_of[c] == pol)
        dev_mean = {c: st.mean(score[(p, c)] for p in dev) for c in cfgs}
        best = max(dev_mean, key=dev_mean.get)
        test_mean = {c: st.mean(score[(p, c)] for p in test) for c in cfgs}
        default = [c for c in cfgs if c.endswith({"rcpost_decay": "tau1000", "genagents": "ga_decay0.995", "memorybank": "mb_gain1", "dsupport": "lam0.999"}[pol])][0]
        # SDR leave-one-operator-out
        loo, picks = [], []
        for h in sdr:
            rest = [p for p in sdr if p != h]
            c = max(cfgs, key=lambda c: st.mean(score[(p, c)] for p in rest))
            picks.append(c)
            loo.append(score[(h, c)])
        sdr_mean = {c: st.mean(score[(p, c)] for p in sdr) for c in cfgs}
        res[pol] = {"dev_best": best, "test_tuned": round(test_mean[best], 4), "test_default": round(test_mean[default], 4),
                    "test_oracle": round(max(test_mean.values()), 4), "test_oracle_cfg": max(test_mean, key=test_mean.get),
                    "sdr_loo": round(st.mean(loo), 4), "sdr_default": round(sdr_mean[default], 4),
                    "sdr_oracle": round(max(sdr_mean.values()), 4), "sdr_oracle_cfg": max(sdr_mean, key=sdr_mean.get),
                    "sdr_picks": picks, "test_by_cfg": {c: round(v, 4) for c, v in test_mean.items()},
                    "sdr_by_cfg": {c: round(v, 4) for c, v in sdr_mean.items()}}
        val = lambda c: c.split(PARAM[pol])[1]
        lines.append(f"{NAMES[pol]} & {SYM[pol]} & {val(default)} & {val(best)} & "
                     f"{test_mean[default]:.3f} & {test_mean[best]:.3f} & "
                     f"{', '.join(sorted({val(c) for c in picks}, key=float))} & {sdr_mean[default]:.3f} & {st.mean(loo):.3f} \\\\")
    out["tune"] = res
    (P / "tab_tuning_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def seeds():
    rows = json.load(open(D / "round2_seeds.json"))
    res = {}
    for data in ("gen", "sdr"):
        sub = [r for r in rows if r["plant"].startswith("sdr:") == (data == "sdr")]
        cell = defaultdict(dict)
        for r in sub:
            cell[(r["plant"], r["model"], r["seed"])][r["policy"]] = r["pi"]
        pols = sorted({r["policy"] for r in sub})
        d = {}
        for m in ("iid", "systematic", "echo"):
            cs = {k: c for k, c in cell.items() if k[1] == m}
            seeds_ = sorted({k[2] for k in cs})
            plants = sorted({k[0] for k in cs})
            per_seed = {pol: [st.mean(cs[(pl, m, s)][pol] for pl in plants) for s in seeds_] for pol in pols}
            top = sum(c[HEAD] >= max(c.values()) - 1e-12 for c in cs.values())
            # plant-level difference (mean over seeds), count plants > 0
            diff = {pol: [st.mean(cs[(pl, m, s)][HEAD] - cs[(pl, m, s)][pol] for s in seeds_) for pl in plants]
                    for pol in pols if pol != HEAD}
            d[m] = {"mean": {pol: round(st.mean(v), 4) for pol, v in per_seed.items()},
                    "sd_over_seeds": {pol: round(st.stdev(v), 4) for pol, v in per_seed.items()},
                    "cpd_top_share": round(top / len(cs), 3), "replications": len(cs),
                    "cpd_minus": {pol: {"mean": round(st.mean(v), 4), "plants_pos": sum(x > 0 for x in v), "n": len(v)}
                                  for pol, v in diff.items()},
                    "cpd_best_mean_every_seed": all(per_seed[HEAD][i] >= max(per_seed[pol][i] for pol in pols) - 1e-12
                                                    for i in range(len(seeds_)))}
        res[data] = d
    out["seeds"] = res


def tie():
    rows = json.load(open(D / "round2_tie.json"))
    res = {}
    for data in ("gen", "sdr"):
        agg = defaultdict(list)
        for r in rows:
            if r["plant"].startswith("sdr:") == (data == "sdr"):
                agg[(r["policy"], r["p"])].append(r["pi"])
        res[data] = {f"{k[0]}|{k[1]}": round(st.mean(v), 4) for k, v in agg.items()}
    out["tie"] = res


if __name__ == "__main__":
    for f, fn in (("round2_tune.json", tune), ("round2_seeds.json", seeds), ("round2_tie.json", tie)):
        if (D / f).exists():
            fn()
    (D / "round2_numbers.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items()}, indent=1)[:6000])
