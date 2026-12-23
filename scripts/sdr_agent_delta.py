"""Conditional effects and model-free baselines for the agent runs on the real records.

Three quantities the manuscript needs for the service difficulty reports, none of which the
contrast tables carry:

1. The conditional effects of Lemma 1 measured on these records: the recall precision pi, the
   knowledge-bearing share omega, the accuracy a correct block adds (Delta+), the accuracy a
   misleading block removes (Delta-) and the break-even precision pi* = -Delta- / (Delta+ - Delta-),
   at three and at one recalled record. They were measured on the generated plants only.

2. What the case base is worth without the model: the accuracy of answering every episode with the
   top-ranked recalled record. This is the same bounded case base, read by a lookup instead of by
   the agent, so it separates what the retention rule supplies from what the model does with it.

3. What an unbounded memory is worth without the model: the most recent earlier solution of the
   same problem, and the most frequent one, scored over the whole stream (an episode whose problem
   has not been seen counts as wrong). This is the predictor of the drift analysis, scored on the
   agent's own episodes so that it is comparable with the agent's accuracy.

The replay here uses the agent plants and the agent's probe settings, not those of the replay grid.

Usage:
    python scripts/sdr_agent_delta.py --out docs/neuro/sdr_agent_delta.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
import replay_engine as R  # noqa: E402
from eswa_agent_stats import cluster_boot, load, signflip_p  # noqa: E402

PLANTS = REPO / "runs" / "sdr_agent_plants"
RUNS = REPO / "runs" / "sdr_agent_final" / "lh" / "runs" / "sdr_agent"
PROBE_SIZE, PROBE_EVERY, LIMIT = 5, 100, 2000

# arm directory -> replay keyword arguments (the flags of scripts/sdr_campaign.py)
ARMS = {
    "compress-p0": dict(policy="compress", p=0.0, k=3),
    "compress-p0.4": dict(policy="compress", p=0.4, k=3),
    "rcdecay-p0": dict(policy="rcpost_decay", p_hat=0.2, tau=1000.0, p=0.0, k=3),
    "rcdecay-p0.4": dict(policy="rcpost_decay", p_hat=0.2, tau=1000.0, p=0.4, k=3),
    "dsupport-p0": dict(policy="dsupport", lam=0.999, p=0.0, k=3),
    "dsupport-p0.4": dict(policy="dsupport", lam=0.999, p=0.4, k=3),
    "compress-p0-k1": dict(policy="compress", p=0.0, k=1),
    "compress-p0.4-k1": dict(policy="compress", p=0.4, k=1),
    "rcdecay-p0-k1": dict(policy="rcpost_decay", p_hat=0.2, tau=1000.0, p=0.0, k=1),
    "rcdecay-p0.4-k1": dict(policy="rcpost_decay", p_hat=0.2, tau=1000.0, p=0.4, k=1),
    "dsupport-p0.4-k1": dict(policy="dsupport", lam=0.999, p=0.4, k=1),
}

OPERATORS = sorted(p.name for p in PLANTS.iterdir() if p.is_dir() and (p / "world.json").exists())


def setup_of(op):
    return R.generated_plant(PLANTS / op, probe_size=PROBE_SIZE, probe_every=PROBE_EVERY, limit=LIMIT)


def mean_pct(rows, field="exact_correct"):
    return 100 * sum(r[field] for r in rows) / len(rows)


def conditional_effects() -> dict:
    """pi, omega, Delta+, Delta- and pi* per arm and operator, against the memoryless arm."""
    per_arm = defaultdict(dict)
    mismatch = 0
    for op in OPERATORS:
        args = setup_of(op)
        frozen = load(RUNS / op / "frozen")
        fz = {r["episode_id"]: r["exact_correct"] for r in frozen}
        for arm, kw in ARMS.items():
            rows = load(RUNS / op / arm)
            if rows is None:
                continue
            recs = {r["id"]: r for r in R.replay(*args, operator="reflect", trace=False, **kw)}
            mismatch += sum((recs[r["episode_id"]]["n_rec"] > 0) != bool(r["memory_used"]) for r in rows)
            g = defaultdict(list)
            for r in rows:
                g[recs[r["episode_id"]]["label"]].append(r)

            def delta(rs):
                rs = [r for r in rs if r["episode_id"] in fz]
                if not rs:
                    return None
                return 100 * (sum(r["exact_correct"] for r in rs)
                              - sum(fz[r["episode_id"]] for r in rs)) / len(rs)

            kb = len(g["correct"]) + len(g["misleading"])
            dp, dm = delta(g["correct"]), delta(g["misleading"])
            per_arm[arm][op] = {
                "pi": round(len(g["correct"]) / kb, 4) if kb else None,
                "omega": round(kb / len(rows), 4),
                "d_plus": None if dp is None else round(dp, 2),
                "d_minus": None if dm is None else round(dm, 2),
                "pi_star": (round(-dm / (dp - dm), 4) if dp is not None and dm is not None
                            and dp > dm else None),
                # accuracy of answering with the top recalled record, no model
                "top1_pct": round(100 * sum(recs[r["episode_id"]]["label"] == "correct"
                                            and recs[r["episode_id"]]["rank"] == 1
                                            for r in rows) / len(rows), 2),
                "agent_pct": round(mean_pct(rows), 2),
            }
    out = {"replay_mismatch": mismatch, "arms": {}}
    for arm, per in per_arm.items():
        vals = {f: [v[f] for v in per.values() if v[f] is not None] for f in
                ("pi", "omega", "d_plus", "d_minus", "pi_star", "top1_pct", "agent_pct")}
        out["arms"][arm] = {"n": len(per),
                            **{f: round(float(np.mean(v)), 4) for f, v in vals.items() if v},
                            "per_operator": per}
    return out


def unbounded_lookup() -> dict:
    """Most recent and most frequent earlier solution of the same problem, scored over the whole
    stream of the agent's own episodes; an unseen problem counts as a wrong answer."""
    per = {}
    for op in OPERATORS:
        setup, all_eps, ids, _, _ = setup_of(op)
        by = {e["episode_id"]: e for e in all_eps}
        amap = setup["alarm_symptom"]
        freq, last = defaultdict(Counter), {}
        n = seen = hit_recent = hit_freq = 0
        for eid in ids:
            e = by[eid]
            prob = (e["machine_id"], tuple(sorted({amap.get(a["code"], a["code"]) for a in e["alarms"]})))
            sol = (e["ground_truth"]["component"], e["ground_truth"]["failure_mode"])
            n += 1
            if prob in last:
                seen += 1
                hit_recent += last[prob] == sol
                hit_freq += freq[prob].most_common(1)[0][0] == sol
            freq[prob][sol] += 1
            last[prob] = sol
        per[op] = {"episodes": n, "seen_before_pct": round(100 * seen / n, 2),
                   "recent_whole_pct": round(100 * hit_recent / n, 2),
                   "frequent_whole_pct": round(100 * hit_freq / n, 2),
                   "recent_cond": round(hit_recent / seen, 4) if seen else None}
    def agg(f):
        v = [per[o][f] for o in OPERATORS]
        return {"mean": round(float(np.mean(v)), 2), "ci95": [round(x, 2) for x in cluster_boot(v)],
                "min": min(v), "max": max(v)}
    return {"per_operator": per, "recent_whole_pct": agg("recent_whole_pct"),
            "frequent_whole_pct": agg("frequent_whole_pct"),
            "seen_before_pct": agg("seen_before_pct")}


def lookup_vs_agent(cond: dict, look: dict) -> dict:
    """Paired difference between the unbounded lookup and the best agent arm, per operator."""
    out = {}
    for arm in ("compress-p0", "rcdecay-p0"):
        d = [look["per_operator"][o]["recent_whole_pct"] - cond["arms"][arm]["per_operator"][o]["agent_pct"]
             for o in OPERATORS]
        m = float(np.mean(d))
        out[arm] = {"mean_diff": round(m, 2), "ci95": [round(v, 2) for v in cluster_boot(d)],
                    "same_sign": int(sum(np.sign(x) == np.sign(m) for x in d)),
                    "signflip_p": signflip_p(d), "n": len(d)}
    return out


def top1_contrasts(cond: dict) -> list:
    """The same rule comparisons as the agent contrasts, but on the model-free lookup: answer with
    the top recalled record. If the retention rule is what the replay study says it is, the ordering
    must survive the removal of the model."""
    pairs = [("CPD vs compress, clean", "rcdecay-p0", "compress-p0"),
             ("CPD vs compress, $p=0.4$", "rcdecay-p0.4", "compress-p0.4"),
             ("Decayed support vs compress, clean", "dsupport-p0", "compress-p0"),
             ("Decayed support vs compress, $p=0.4$", "dsupport-p0.4", "compress-p0.4"),
             ("Miscoding: compress $p=0.4$ vs clean", "compress-p0.4", "compress-p0")]
    out = []
    for name, a, b in pairs:
        d = [cond["arms"][a]["per_operator"][o]["top1_pct"]
             - cond["arms"][b]["per_operator"][o]["top1_pct"] for o in OPERATORS]
        m = float(np.mean(d))
        out.append({"contrast": name, "mean_diff": round(m, 2),
                    "ci95": [round(v, 2) for v in cluster_boot(d)],
                    "same_sign": int(sum(np.sign(x) == np.sign(m) for x in d)),
                    "signflip_p": signflip_p(d), "n": len(d)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "neuro" / "sdr_agent_delta.json")
    args = ap.parse_args()

    cond = conditional_effects()
    look = unbounded_lookup()
    report = {"operators": OPERATORS, "conditional": cond, "unbounded_lookup": look,
              "lookup_vs_agent": lookup_vs_agent(cond, look),
              "top1_contrasts": top1_contrasts(cond)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"replay/agent recall mismatches: {cond['replay_mismatch']}")
    print(f"{'arm':<20}{'pi':>8}{'omega':>8}{'D+':>8}{'D-':>8}{'pi*':>8}{'top1%':>8}{'agent%':>8}")
    for arm, v in cond["arms"].items():
        print(f"{arm:<20}{v.get('pi',0):>8.3f}{v.get('omega',0):>8.3f}{v.get('d_plus',0):>8.2f}"
              f"{v.get('d_minus',0):>8.2f}{v.get('pi_star',0):>8.3f}{v.get('top1_pct',0):>8.2f}"
              f"{v.get('agent_pct',0):>8.2f}")
    print("\nunbounded lookup over the whole stream (no model):")
    for f in ("recent_whole_pct", "frequent_whole_pct", "seen_before_pct"):
        a = look[f]
        print(f"  {f:<20} {a['mean']:>6.2f}%  95% [{a['ci95'][0]}, {a['ci95'][1]}]  "
              f"range {a['min']}-{a['max']}")
    print("\nlookup minus agent, paired by operator:")
    for arm, v in report["lookup_vs_agent"].items():
        print(f"  vs {arm:<16} {v['mean_diff']:>7.2f} pts  95% {v['ci95']}  "
              f"{v['same_sign']}/{v['n']}  P={v['signflip_p']:.4f}")
    print("\nrule contrasts on the model-free top-1 lookup, paired by operator:")
    for c in report["top1_contrasts"]:
        print(f"  {c['contrast']:<38}{c['mean_diff']:>7.2f} pts  95% {c['ci95']}  "
              f"{c['same_sign']}/{c['n']}  P={c['signflip_p']:.4f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
