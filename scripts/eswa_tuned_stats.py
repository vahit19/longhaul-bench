"""Plant-level comparison of the tuned rules over all 26 feedback conditions -> docs/eswa/tuned_stats.json.

CPD at its tuned tau (2000, selected on the development plants and by every leave-one-operator-out fold)
against the tuned GA-style and MemoryBank-style rules (docs/eswa/grid_tuned.json): mean difference over
plants, plants with a positive difference, exact (10 plants) or Monte Carlo (40 plants) sign-flip p,
conditions in which each rule has the highest mean.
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

CPD = "rcpost_decay_ph0.2_tau2000"


def main():
    rng = random.Random(7)
    tuned = json.load(open(D / "grid_tuned.json"))
    out = {}
    for data, f in (("gen", "grid_policies.json"), ("sdr", "grid_sdr.json")):
        cell = defaultdict(dict)
        for r in json.load(open(D / f)):
            if r.get("delay") or "defense" in r or "B" in r:
                continue
            if r["policy"] in (CPD, "rcpost_decay_ph0.2_tau1000"):
                cell[(r["plant"], r["model"], r["p"])][r["policy"]] = r["pi"]
        for r in tuned:
            if r["plant"].startswith("sdr:") == (data == "sdr"):
                cell[(r["plant"], r["model"], r["p"])][r["policy"]] = r["pi"]
        res = {}
        for comp in ("genagents_tuned", "memorybank_tuned"):
            per = defaultdict(list)
            for (pl, m, p), c in cell.items():
                per[pl].append(c[CPD] - c[comp])
            d = [st.mean(v) for v in per.values()]
            conds = defaultdict(lambda: defaultdict(list))
            for (pl, m, p), c in cell.items():
                for k in (CPD, comp):
                    conds[(m, p)][k].append(c[k])
            res[comp] = {"mean_diff": round(st.mean(d), 4), "plants_pos": sum(x > 0 for x in d), "n": len(d),
                         "signflip_p": signflip(d, rng), "cells_won": sum(c[CPD] > c[comp] + 1e-12 for c in cell.values()),
                         "cells_lost": sum(c[CPD] < c[comp] - 1e-12 for c in cell.values()), "cells": len(cell),
                         "conds_cpd_higher": sum(st.mean(v[CPD]) > st.mean(v[comp]) for v in conds.values()),
                         "conds": len(conds),
                         "mean_cpd": round(st.mean(c[CPD] for c in cell.values()), 4),
                         "mean_comp": round(st.mean(c[comp] for c in cell.values()), 4)}
        out[data] = res
    (D / "tuned_stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
