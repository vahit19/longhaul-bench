"""CPD against the decayed-support rule and the oracle headroom reference -> docs/eswa/rivals_stats.json.

Inputs: docs/eswa/grid_policies.json, grid_sdr.json, grid_budget.json (CPD rows) and grid_rivals.json.
Per data set: mean precision over the 26 feedback conditions, plant-level paired differences (mean, plants
with a positive difference, sign-flip p), conditions in which CPD has the higher mean, budgets, and the
oracle's gain over CPD.
"""

from __future__ import annotations

import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
D = REPO / "docs" / "eswa"
sys.path.insert(0, str(REPO / "scripts"))
from eswa_replay_stats import signflip  # noqa: E402

CPD, CPD2 = "rcpost_decay_ph0.2_tau1000", "rcpost_decay_ph0.2_tau2000"
DS, DS0, OR = "dsupport_lam0.999", "dsupport_lam0.995", "oracle_cpd"


def main():
    rng = random.Random(11)
    riv = json.load(open(D / "grid_rivals.json"))
    out = {}
    for data, f in (("gen", "grid_policies.json"), ("sdr", "grid_sdr.json")):
        is_sdr = data == "sdr"
        cell, bud = defaultdict(dict), defaultdict(dict)
        for r in json.load(open(D / f)):
            if r.get("delay") or "defense" in r or r["policy"] not in (CPD, CPD2):
                continue
            if "B" in r:
                if r.get("model", "iid") == "iid" and r.get("k", 3) == 3:
                    bud[(r["plant"], r["B"], r["p"])][r["policy"]] = r["pi"]
            else:
                cell[(r["plant"], r["model"], r["p"])][r["policy"]] = r["pi"]
        if not is_sdr:
            for r in json.load(open(D / "grid_budget.json")):
                if r["policy"] == CPD and r["k"] == 3:
                    bud[(r["plant"], r["B"], r["p"])][CPD] = r["pi"]
        for r in riv:
            if r["plant"].startswith("sdr:") != is_sdr:
                continue
            (bud[(r["plant"], r["B"], r["p"])] if "B" in r else cell[(r["plant"], r["model"], r["p"])])[r["policy"]] = r["pi"]
        res = {"mean": {k: round(st.mean(c[k] for c in cell.values()), 4) for k in (CPD, CPD2, DS, DS0, OR)}}
        for a, b in ((CPD, DS), (CPD2, DS), (CPD, DS0)):
            per = defaultdict(list)
            for (pl, m, p), c in cell.items():
                per[pl].append(c[a] - c[b])
            d = [st.mean(v) for v in per.values()]
            cm = defaultdict(lambda: defaultdict(list))
            for (pl, m, p), c in cell.items():
                cm[(m, p)][a].append(c[a])
                cm[(m, p)][b].append(c[b])
            res[f"{a}-{b}"] = {"mean": round(st.mean(d), 4), "pos": sum(x > 0 for x in d), "n": len(d),
                               "p": signflip(d, rng),
                               "conds_a_higher": sum(st.mean(v[a]) > st.mean(v[b]) for v in cm.values()),
                               "conds": len(cm),
                               "by_cond": {f"{m}{p}": round(st.mean(v[a]) - st.mean(v[b]), 4) for (m, p), v in sorted(cm.items())}}
        # oracle headroom over CPD
        noisy = [c for (pl, m, p), c in cell.items() if p > 0]
        res["oracle_gain_noisy"] = round(st.mean(c[OR] - c[CPD] for c in noisy), 4)
        res["oracle_gain_iid0.4"] = round(st.mean(c[OR] - c[CPD] for (pl, m, p), c in cell.items() if m == "iid" and p == 0.4), 4)
        res["oracle_iid0.4"] = round(st.mean(c[OR] for (pl, m, p), c in cell.items() if m == "iid" and p == 0.4), 4)
        res["cpd_iid0.4"] = round(st.mean(c[CPD] for (pl, m, p), c in cell.items() if m == "iid" and p == 0.4), 4)
        # budgets
        bm = defaultdict(lambda: defaultdict(list))
        for (pl, B, p), c in bud.items():
            for k, v in c.items():
                bm[(B, p)][k].append(v)
        res["budget"] = {f"B{B}_p{p}": {k: round(st.mean(v), 4) for k, v in d.items()} for (B, p), d in sorted(bm.items())}
        out[data] = res
    (D / "rivals_stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
