"""Ablation table of CPD (coverage x posterior x decay) and its variants -> paper/eswa/tab_ablation_rows.tex.

Mean recall precision over all feedback conditions (clean + 5 noise models x 5 rates) on the 40 generated
plants and the 10 SDR operators, plus independent p=0.4, and the share of records without a single
truthful confirmation at the end of the stream (independent p=0.4, generated plants).
"""

from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
D, P = REPO / "docs" / "eswa", REPO / "paper" / "eswa"
ROWS = [("fifo", "--", "--", "--", "FIFO"), ("lru", "--", "--", "recency", "LRU"),
        ("rc", "yes", "--", "--", "RC"), ("posterior_ph0.2", "--", "yes", "--", "Posterior"),
        ("rc_decay_tau1000", "yes", "--", "yes", "RC $\\times$ decay"),
        ("post_decay_ph0.2_tau1000", "--", "yes", "yes", "Posterior $\\times$ decay"),
        ("rcpost_ph0.2", "yes", "yes", "--", "RC-posterior"),
        ("rcpost_decay_ph0.2_tau1000", "yes", "yes", "yes", "CPD"),
        ("rcpost_decay_ph0.2_tau1000_conf", "yes", "yes", "conf.", "CPD, age from confirmations only"),
        ("rcpost_tielru_ph0.2", "yes", "yes", "ties", "RC-posterior, recency ties"),
        ("rcpost_comp_decay_ph0.2_tau1000", "yes", "rivals", "yes", "CPD, rival-record posterior"),
        ("dsupport_lam0.999", "--", "support", "per conf.", "Decayed support")]


def load(f):
    rows = [r for r in json.load(open(D / f)) if not r.get("delay") and "defense" not in r and "B" not in r]
    agg, a4, ws = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        agg[r["policy"]].append(r["pi"])
        if r["model"] == "iid" and r["p"] == 0.4:
            a4[r["policy"]].append(r["pi"])
            if r.get("wrong_share") is not None:
                ws[r["policy"]].append(r["wrong_share"])
    return agg, a4, ws


def main():
    g, g4, gw = load("grid_policies.json")
    s, s4, _ = load("grid_sdr.json")
    lines, out = [], {}
    for k, rc, post, dec, lab in ROWS:
        v = [st.mean(g[k]), st.mean(g4[k]), st.mean(gw[k]), st.mean(s[k]), st.mean(s4[k])]
        out[k] = [round(x, 4) for x in v]
        lines.append(f"{lab} & {rc} & {post} & {dec} & {v[0]:.3f} & {v[1]:.3f} & {v[2]:.2f} & {v[3]:.3f} & {v[4]:.3f} \\\\")
    (P / "tab_ablation_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (D / "ablation.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
