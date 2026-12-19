"""Plant-level paired statistics for the replay comparisons -> docs/eswa/replay_stats.json, paper/eswa/tab_replay_stats_rows.tex.

For each data set (40 generated plants, 10 SDR operators) and each comparator policy, the per-plant
difference CPD - comparator is averaged over all feedback conditions (clean + 4 noise models x rates).
Reported: mean difference, 95% percentile bootstrap interval over plants (10,000 resamples), number of
plants with a positive difference, two-sided sign-flip permutation p (exact for 10 plants, 200,000 Monte
Carlo sign patterns for 40), Holm-corrected within each data set.
"""

from __future__ import annotations

import itertools
import json
import re
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
D, P = REPO / "docs" / "eswa", REPO / "paper" / "eswa"
HEADS = [("rcpost_decay_ph0.2_tau1000", "CPD"), ("dsupport_lam0.999", "Decayed support")]
COMP = [("fifo", "FIFO/compress"), ("lru", "LRU"), ("lfu", "LFU"), ("rc", "RC"), ("enn", "ENN"), ("support", "Support-weighted"),
        ("memorybank", "MemoryBank-style"), ("genagents", "GA-style"), ("rcpost_ph0.2", "RC-posterior"),
        ("rcpost_decay_ph0.2_tau1000", "CPD"), ("dsupport_lam0.999", "Decayed support")]
GRIDS = {"policies": "grid_policies.json", "sdr": "grid_sdr.json"}


def per_plant(f, head):
    """Per plant: head minus comparator, averaged over the 26 feedback conditions."""
    rows = [r for r in json.load(open(D / f)) if not r.get("delay") and "defense" not in r and "B" not in r]
    acc = defaultdict(lambda: defaultdict(list))
    cell = defaultdict(dict)
    for r in rows:
        cell[(r["plant"], r["model"], r["p"])][r["policy"]] = r["pi"]
    for (pl, m, p), c in cell.items():
        for k, _ in COMP:
            if k != head:
                acc[k][pl].append(c[head] - c[k])
    return {k: [st.mean(v) for v in d.values()] for k, d in acc.items()}


def signflip(d, rng, mc=200_000):
    obs = abs(sum(d))
    n = len(d)
    if n <= 16:
        pats = itertools.product((1, -1), repeat=n)
        tot = hit = 0
        for s in pats:
            tot += 1
            hit += abs(sum(a * b for a, b in zip(s, d))) >= obs - 1e-12
        return hit / tot
    hit = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12 for _ in range(mc))
    return (hit + 1) / (mc + 1)


def boot(d, rng, b=10_000):
    m = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(b))
    return m[int(0.025 * b)], m[int(0.975 * b) - 1]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    """Two reference rules; each is compared with the ten other policies (Holm within data set and reference).
    Contrasts with decayed support as reference or comparator were added after the other results were known."""
    rng = random.Random(2026)
    out, lines = {}, []
    for f, name in (("grid_policies.json", "Generated plants (40)"), ("grid_sdr.json", "Service difficulty reports (10)")):
        out[f] = {}
        for head, hlab in HEADS:
            pp = per_plant(f, head)
            res = []
            for k, lab in COMP:
                if k == head:
                    continue
                d = pp[k]
                lo, hi = boot(d, rng)
                res.append({"policy": k, "label": lab, "mean": st.mean(d), "lo": lo, "hi": hi,
                            "pos": sum(x > 0 for x in d), "n": len(d), "p": signflip(d, rng)})
            for r, a in zip(res, holm([r["p"] for r in res])):
                r["p_holm"] = a
            out[f][head] = res
        lines.append(r"\multicolumn{9}{l}{\textit{%s}} \\" % name)
        for k, lab in COMP:
            cells = []
            for head, _ in HEADS:
                r = next((x for x in out[f][head] if x["policy"] == k), None)
                if r is None:
                    cells.append("\\multicolumn{4}{c}{--}")
                    continue
                pv = "$<$0.001" if r["p_holm"] < 0.001 else f"{r['p_holm']:.3f}"
                cells.append(f"{r['mean']:+.3f} & [{r['lo']:+.3f}, {r['hi']:+.3f}] & {r['pos']}/{r['n']} & {pv}")
            lines.append(f"\\quad {lab} & " + " & ".join(cells) + " \\\\")
    (D / "replay_stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    lines = [re.sub(r"(?<![\w$])-(?=\d)", "$-$", ln) for ln in lines]  # typographic minus
    (P / "tab_replay_stats_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
