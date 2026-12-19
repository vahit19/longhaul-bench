"""LaTeX rows and summary numbers for the ESWA manuscript, from the replay grids in docs/eswa.

Writes paper/eswa/tab_*.tex and docs/eswa/numbers.json (every number quoted in the text).
"""

from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
D, P = REPO / "docs" / "eswa", REPO / "paper" / "eswa"
MAIN = {"m4_night1", "repl_w43", "repl_w44", "repl_w45", "repl_w46"}
POLS = [("fifo", "FIFO"), ("compress", "Compress"), ("lru", "LRU"), ("lfu", "LFU"), ("rc", "RC"), ("enn", "ENN"),
        ("support", "Support-weighted ($w{=}2$)"), ("rcpost_ph0.2", "RC-posterior"),
        ("memorybank", "MemoryBank-style"), ("genagents", "GA-style"), ("dsupport_lam0.999", "Decayed support"),
        ("rcpost_decay_ph0.2_tau1000", "CPD")]
HEAD = "rcpost_decay_ph0.2_tau1000"
MODELS = [("iid", "Independent"), ("fault", "Fault-dependent"), ("burst", "Bursty"), ("systematic", "Systematic"),
          ("echo", "Self-reinforcing")]
num = {}


def row_cells(vals_by_plant):
    """Bold the row maximum and every policy not significantly below it (two-sided Wilcoxon signed-rank
    test over plants, p >= 0.05, ties counted as no difference)."""
    from scipy.stats import wilcoxon
    means = {k: st.mean(v) for k, v in vals_by_plant.items()}
    best = max(means, key=means.get)
    out = []
    for k, v in vals_by_plant.items():
        if k == best:
            bold = True
        else:
            d = [a - b for a, b in zip(vals_by_plant[best], v)]
            bold = all(abs(x) < 1e-12 for x in d) or wilcoxon(d, zero_method="zsplit").pvalue >= 0.05
        out.append(("\\textbf{%s}" if bold else "%s") % f3(means[k]))
    return out


def f3(x):
    return f"{x:.3f}"


def policies():
    rows = [r for r in json.load(open(D / "grid_policies.json")) if not r["delay"]]
    cell = defaultdict(dict)
    for r in rows:
        cell[(r["plant"], r["model"], r["p"])][r["policy"]] = r
    plants = sorted({r["plant"] for r in rows})
    num["replay_plants"] = len(plants)
    # main table: mean pi over 40 plants, per noise model at p = 0.2, 0.4, 0.6 (+ clean)
    lines = []
    for model, mname in [("iid", "Clean")] + MODELS:
        for p in ((0.0,) if mname == "Clean" else (0.2, 0.4, 0.6)):
            vals = {k: [cell[(pl, model, p)][k]["pi"] for pl in plants] for k, _ in POLS if k != "compress"}
            lab = mname if mname == "Clean" else f"{mname}, $p={p}$"
            lines.append(lab + " & " + " & ".join(row_cells(vals)) + " \\\\")
    (P / "tab_policies_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # paired wins of RC-posterior against each other policy over all noisy cells
    noisy = [c for (pl, m, p), c in cell.items() if p > 0]
    allc = list(cell.values())
    for k, _ in POLS:
        if k == HEAD:
            continue
        w = sum(c[HEAD]["pi"] > c[k]["pi"] + 1e-12 for c in allc)
        l = sum(c[HEAD]["pi"] < c[k]["pi"] - 1e-12 for c in allc)
        num[f"cpd_vs_{k}"] = {"wins": w, "losses": l, "ties": len(allc) - w - l, "cells": len(allc)}
    # best policy per cell
    best_count = defaultdict(int)
    for c in allc:
        b = max(POLS, key=lambda kp: c[kp[0]]["pi"])[0]
        best_count[b] += 1
    num["best_policy_count"] = dict(best_count)
    # weight and p-hat sensitivity
    num["support_equiv"] = {k: sum(abs(c[k]["pi"] - c["support"]["pi"]) > 1e-12 for c in allc)
                            for k in ("posterior_ph0.2", "posterior_oracle", "weighted_w0.25", "weighted_w0.5",
                                      "weighted_w1.0", "weighted_w4.0", "weighted_w8.0", "weighted_w16.0", "weighted_winf")}
    ph = {}
    for k in ("rcpost_ph0.05", "rcpost_ph0.1", "rcpost_ph0.2", "rcpost_ph0.4", "rcpost_oracle", "rcpost_decay_ph0.05_tau1000", "rcpost_decay_ph0.2_tau1000", "rcpost_decay_ph0.4_tau1000", "rcpost_decay_ph0.2_tau250", "rcpost_decay_ph0.2_tau500", "rcpost_decay_ph0.2_tau2000", "rcpost_decay_ph0.2_tau4000"):
        ph[k] = {str(p): round(st.mean(c[k]["pi"] for (pl, m, pp), c in cell.items() if pp == p), 4)
                 for p in (0.0, 0.2, 0.4, 0.6)}
    num["phat_sensitivity"] = ph
    num["max_abs_phat_spread"] = round(max(
        max(c[k]["pi"] for k in ("rcpost_decay_ph0.05_tau1000", "rcpost_decay_ph0.2_tau1000", "rcpost_decay_ph0.4_tau1000")) -
        min(c[k]["pi"] for k in ("rcpost_decay_ph0.05_tau1000", "rcpost_decay_ph0.2_tau1000", "rcpost_decay_ph0.4_tau1000")) for c in allc), 4)
    num["mean_abs_phat_spread"] = round(st.mean(
        max(c[k]["pi"] for k in ("rcpost_decay_ph0.05_tau1000", "rcpost_decay_ph0.2_tau1000", "rcpost_decay_ph0.4_tau1000")) -
        min(c[k]["pi"] for k in ("rcpost_decay_ph0.05_tau1000", "rcpost_decay_ph0.2_tau1000", "rcpost_decay_ph0.4_tau1000")) for c in allc), 4)
    # by plant group
    grp = lambda pl: "released" if pl in MAIN else ("calibrated" if pl.startswith("c") else "generated")
    g = {}
    for gname in ("released", "generated", "calibrated"):
        sub = [c for (pl, m, p), c in cell.items() if grp(pl) == gname]
        g[gname] = {"cells": len(sub), "rcpost_best_or_tied": sum(
            c[HEAD]["pi"] >= max(c[k]["pi"] for k, _ in POLS) - 1e-12 for c in sub)}
    num["by_group"] = g
    num["group_means"] = {gname: {k: {f"{m}|{p}": round(st.mean(c[k]["pi"] for (pl, mm, pp), c in cell.items()
                                                            if grp(pl) == gname and mm == m and pp == p), 4)
                                      for m, p in (("iid", 0.0), ("iid", 0.4), ("systematic", 0.4), ("echo", 0.4))}
                                  for k, _ in POLS} for gname in ("released", "generated", "calibrated")}
    # ablation, tie-breaking and refresh variants (2x2x2: coverage x posterior x decay)
    abl = ("rc", "posterior_ph0.2", "lru", "rcpost_ph0.2", "rc_decay_tau1000", "post_decay_ph0.2_tau1000", HEAD,
           "rcpost_tielru_ph0.2", "rcpost_decay_ph0.2_tau1000_conf", "rcpost_comp_decay_ph0.2_tau1000", "fifo")
    num["ablation"] = {k: {f"{m}|{p}": round(st.mean(c[k]["pi"] for (pl, mm, pp), c in cell.items() if mm == m and pp == p), 4)
                           for m, p in (("iid", 0.0), ("iid", 0.4), ("systematic", 0.4), ("echo", 0.4))} for k in abl
                       if all(k in c for c in allc)}
    num["ablation_mean_all"] = {k: round(st.mean(c[k]["pi"] for c in allc), 4) for k in abl if all(k in c for c in allc)}
    ev = [c[HEAD] for c in allc if c[HEAD].get("evictions")]
    num["decay_changed_share"] = round(sum(r["decay_changed"] for r in ev) / sum(r["evictions"] for r in ev), 4) if ev else None
    num["wrong_share_final"] = {k: {f"{m}|{p}": round(st.mean(c[k]["wrong_share"] for (pl, mm, pp), c in cell.items()
                                                               if mm == m and pp == p and c[k].get("wrong_share") is not None), 4)
                                    for m, p in (("iid", 0.4), ("systematic", 0.4), ("echo", 0.4))}
                                for k, _ in POLS if k != "compress"}
    # erosion law accuracy per policy (noisy cells, all models)
    law = []
    for k, name in POLS:
        v = [c[k] for (pl, m, p), c in cell.items() if p in (0.2, 0.4, 0.6) and m == "iid"]
        vs = [c[k] for (pl, m, p), c in cell.items() if p in (0.2, 0.4, 0.6) and m == "systematic"]
        e = [r["law"] - r["pi"] for r in v]
        es = [r["law"] - r["pi"] for r in vs]
        law.append(f"{name} & {st.mean(e):+.3f} & {st.mean(map(abs, e)):.3f} & {st.mean(r['displacement'] for r in v):.2f} & "
                   f"{st.mean(r['coincidental'] for r in v):.3f} & {st.mean(es):+.3f} & {st.mean(map(abs, es)):.3f} \\\\")
        num[f"law_{k}"] = {"bias": round(st.mean(e), 4), "mae": round(st.mean(map(abs, e)), 4),
                           "displacement": round(st.mean(r["displacement"] for r in v), 3),
                           "coincidental": round(st.mean(r["coincidental"] for r in v), 4),
                           "bias_sys": round(st.mean(es), 4), "mae_sys": round(st.mean(map(abs, es)), 4)}
    (P / "tab_law_rows.tex").write_text("\n".join(law) + "\n", encoding="utf-8")
    # delay
    drows = [r for r in json.load(open(D / "grid_policies.json")) if r["delay"] or (r["model"] == "iid" and r["p"] in (0.0, 0.4))]
    dl = defaultdict(list)
    for r in drows:
        if r["policy"] in ("fifo", "compress", "lfu", "rc", "support", "rcpost_ph0.2", HEAD):
            dl[(r["policy"], r["delay"], r["p"])].append(r["pi"])
    num["delay"] = {f"{k[0]}|d{k[1]}|p{k[2]}": round(st.mean(v), 4) for k, v in dl.items()}


def budget():
    rows = json.load(open(D / "grid_budget.json"))
    agg = defaultdict(list)
    for r in rows:
        agg[(r["policy"], r["B"], r["k"], r["p"])].append(r["pi"])
    num["budget"] = {f"{k[0]}|B{k[1]}|k{k[2]}|p{k[3]}": round(st.mean(v), 4) for k, v in agg.items()}
    cells = defaultdict(dict)
    for r in rows:
        cells[(r["plant"], r["B"], r["k"], r["p"])][r["policy"]] = r["pi"]
    num["budget_rcpost_best_or_tied"] = {"cells": len(cells), "n": sum(
        c[HEAD] >= max(c.values()) - 1e-12 for c in cells.values())}
    sub = {k: c for k, c in cells.items() if k[1] != 400}
    num["budget_cpd_best_or_tied_noB400"] = {"cells": len(sub), "n": sum(c[HEAD] >= max(c.values()) - 1e-12 for c in sub.values()),
                                             "strict": sum(c[HEAD] > max(v for kk, v in c.items() if kk != HEAD) + 1e-12 for c in sub.values())}
    num["budget_cpd_vs_noB400"] = {k: sum(c[HEAD] > c[k] + 1e-12 for c in sub.values())
                                   for k in {kk for c in sub.values() for kk in c} if k != HEAD}


def sdr():
    f = D / "grid_sdr.json"
    if not f.exists():
        return
    rows = json.load(open(f))
    base = [r for r in rows if not r.get("delay") and "defense" not in r and "B" not in r]
    cell = defaultdict(dict)
    for r in base:
        cell[(r["plant"], r["model"], r["p"])][r["policy"]] = r
    meta = json.load(open(REPO / "runs/sdr_plants/plants.json"))
    lines = []
    for model, mname in [("iid", "Clean")] + MODELS:
        for p in ((0.0,) if mname == "Clean" else (0.2, 0.4, 0.6)):
            pl = sorted(k for k in cell if k[1] == model and k[2] == p)
            vals = {k: [cell[c][k]["pi"] for c in pl] for k, _ in POLS if k != "compress"}
            lab = mname if mname == "Clean" else f"{mname}, $p={p}$"
            lines.append(lab + " & " + " & ".join(row_cells(vals)) + " \\\\")
    (P / "tab_sdr_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    allc = list(cell.values())
    num["sdr_rcpost_vs"] = {k: {"wins": sum(c[HEAD]["pi"] > c[k]["pi"] + 1e-12 for c in allc),
                                "losses": sum(c[HEAD]["pi"] < c[k]["pi"] - 1e-12 for c in allc),
                                "cells": len(allc)} for k, _ in POLS if k != HEAD}
    num["sdr_law"] = {k: {"bias": round(st.mean(c[k]["law"] - c[k]["pi"] for (pl, m, p), c in cell.items() if p in (0.2, 0.4, 0.6) and m == "iid"), 4),
                          "mae": round(st.mean(abs(c[k]["law"] - c[k]["pi"]) for (pl, m, p), c in cell.items() if p in (0.2, 0.4, 0.6) and m == "iid"), 4)}
                      for k, _ in POLS}
    num["sdr_plants"] = meta
    abl = ("rc", "posterior_ph0.2", "lru", "rcpost_ph0.2", "rc_decay_tau1000", "post_decay_ph0.2_tau1000", HEAD,
           "rcpost_tielru_ph0.2", "rcpost_decay_ph0.2_tau1000_conf", "rcpost_comp_decay_ph0.2_tau1000", "fifo", "enn")
    num["sdr_ablation"] = {k: {f"{m}|{p}": round(st.mean(c[k]["pi"] for (pl, mm, pp), c in cell.items() if mm == m and pp == p), 4)
                               for m, p in (("iid", 0.0), ("iid", 0.4), ("systematic", 0.4), ("echo", 0.4))} for k in abl
                           if all(k in c for c in allc)}
    ev = [c[HEAD] for c in allc if c[HEAD].get("evictions")]
    num["sdr_decay_changed_share"] = round(sum(r["decay_changed"] for r in ev) / sum(r["evictions"] for r in ev), 4) if ev else None
    dfs = defaultdict(list)
    for r in rows:
        if "defense" in r:
            dfs[(r["policy"], r["defense"], r["p"])].append(r["pi"])
    num["sdr_defense"] = {f"{k[0]}|{k[1]}|p{k[2]}": round(st.mean(v), 4) for k, v in dfs.items()}
    bud = defaultdict(list)
    for r in rows:
        if "B" in r:
            bud[(r["policy"], r["B"], r["p"])].append(r["pi"])
    num["sdr_budget"] = {f"{k[0]}|B{k[1]}|p{k[2]}": round(st.mean(v), 4) for k, v in bud.items()}


if __name__ == "__main__":
    policies()
    budget()
    sdr()
    (D / "numbers.json").write_text(json.dumps(num, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in num.items() if k not in ("budget", "delay", "sdr_plants", "sdr_budget")}, indent=1))
