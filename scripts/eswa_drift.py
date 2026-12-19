"""Is there drift or temporal clustering in the solution streams? -> docs/eswa/drift.json

Problem = (machine, set of problem codes); solution = (component, failure mode).
1. Modal-solution change: for problems with at least 3 reports in each half of the stream, the share
   whose most frequent solution differs between halves; null distribution from 500 random
   permutations of the stream order (no drift, same problem/solution counts).
2. Sequential prediction with an unbounded memory of the same problem (top-1 accuracy over episodes
   whose problem was seen before): most frequent earlier solution vs most recent earlier solution.
   Under a stationary stream the most frequent solution is the better predictor.
Computed for the 10 SDR operators and the 40 generated plants.
"""

from __future__ import annotations

import json
import random
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
import eswa_replay_grid as G  # noqa: E402


def stream(name):
    setup, all_eps, ids, _, _ = G.load(name)
    by = {e["episode_id"]: e for e in all_eps}
    amap = setup["alarm_symptom"]
    out = []
    for i in ids:
        e = by[i]
        prob = (e["machine_id"], tuple(sorted({amap.get(a["code"], a["code"]) for a in e["alarms"]})))
        out.append((prob, (e["ground_truth"]["component"], e["ground_truth"]["failure_mode"])))
    return out


def modal_change(seq, min_n=3):
    h = len(seq) // 2
    a, b = defaultdict(Counter), defaultdict(Counter)
    for pr, so in seq[:h]:
        a[pr][so] += 1
    for pr, so in seq[h:]:
        b[pr][so] += 1
    probs = [p for p in a if sum(a[p].values()) >= min_n and sum(b[p].values()) >= min_n]
    if not probs:
        return None, 0
    ch = sum(a[p].most_common(1)[0][0] != b[p].most_common(1)[0][0] for p in probs)
    return ch / len(probs), len(probs)


def predictors(seq):
    freq, last = defaultdict(Counter), {}
    n = hf = hr = 0
    for pr, so in seq:
        if pr in last:
            n += 1
            hf += freq[pr].most_common(1)[0][0] == so
            hr += last[pr] == so
        freq[pr][so] += 1
        last[pr] = so
    return hf / n, hr / n, n


def main():
    rng = random.Random(2026)
    res = {}
    for name in ["sdr:" + s for s in G.SDR] + G.MAIN + G.EXTRA + G.CALIB:
        seq = stream(name)
        obs, nprob = modal_change(seq)
        null = []
        for _ in range(500):
            s2 = seq[:]
            rng.shuffle(s2)
            null.append(modal_change(s2)[0])
        f, r, n = predictors(seq)
        res[name] = {"modal_change": obs, "n_problems": nprob, "null_mean": st.mean(null),
                     "p_perm": (sum(x >= obs for x in null) + 1) / 501, "freq_acc": f, "recent_acc": r, "n_pred": n}
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in res[name].items()}, flush=True)
    (REPO / "docs" / "eswa" / "drift.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
