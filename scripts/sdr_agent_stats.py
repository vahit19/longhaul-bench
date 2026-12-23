"""Statistics for the agent campaign on the real service difficulty reports (runs/sdr_agent_final).

Same design and the same estimators as scripts/eswa_agent_stats.py, which this module imports, so
the real-record contrasts are computed exactly as the generated-plant ones: the unit of replication
is the operator, and every contrast reports the mean paired difference in accuracy points, a 95%
cluster-bootstrap interval over operators, an exact sign-flip permutation p over all 2^10 sign
patterns, Holm correction within the contrast family, the number of operators carrying the sign of
the mean, and an episode-level logistic GEE clustered by operator.

The two arms of every contrast ran on one host; the fourteen arms that overran the per-slot context
of the first pass were rerun on a second RTX 4090 with a larger context, which is recorded in
provenance.txt and stated in the manuscript.

Usage:
    python scripts/sdr_agent_stats.py --out docs/neuro/sdr_agent_stats.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from eswa_agent_stats import acc, cluster_boot, gee, holm, load, signflip_p  # noqa: E402

ROOT = REPO / "runs" / "sdr_agent_final" / "lh" / "runs" / "sdr_agent"

# arm directory -> (retention rule, miscoding rate, recalled records)
ARMS = {
    "frozen": ("frozen", None, 0),
    "compress-p0": ("compress", 0.0, 3), "compress-p0.4": ("compress", 0.4, 3),
    "rcdecay-p0": ("CPD", 0.0, 3), "rcdecay-p0.4": ("CPD", 0.4, 3),
    "dsupport-p0": ("decayed support", 0.0, 3), "dsupport-p0.4": ("decayed support", 0.4, 3),
    "compress-p0-k1": ("compress", 0.0, 1), "compress-p0.4-k1": ("compress", 0.4, 1),
    "rcdecay-p0-k1": ("CPD", 0.0, 1), "rcdecay-p0.4-k1": ("CPD", 0.4, 1),
    "dsupport-p0.4-k1": ("decayed support", 0.4, 1),
}  # twelve arms per operator: decayed support at one recalled record was run only under miscoding

CONTRASTS = {
    "core": [
        ("Learning (compress, clean) - frozen", "compress-p0", "frozen"),
        ("Miscoding: compress $p=0.4$ - clean", "compress-p0.4", "compress-p0"),
        ("CPD - frozen, $p=0.4$", "rcdecay-p0.4", "frozen"),
        ("Decayed support - frozen, $p=0.4$", "dsupport-p0.4", "frozen"),
    ],
    "rules": [
        ("CPD - compress, clean", "rcdecay-p0", "compress-p0"),
        ("CPD - compress, $p=0.4$", "rcdecay-p0.4", "compress-p0.4"),
        ("Decayed support - compress, clean", "dsupport-p0", "compress-p0"),
        ("Decayed support - compress, $p=0.4$", "dsupport-p0.4", "compress-p0.4"),
        ("Decayed support - CPD, $p=0.4$", "dsupport-p0.4", "rcdecay-p0.4"),
    ],
    "depth": [
        ("compress: $k=3$ - $k=1$, $p=0.4$", "compress-p0.4", "compress-p0.4-k1"),
        ("CPD: $k=3$ - $k=1$, $p=0.4$", "rcdecay-p0.4", "rcdecay-p0.4-k1"),
        ("Decayed support: $k=3$ - $k=1$, $p=0.4$", "dsupport-p0.4", "dsupport-p0.4-k1"),
        ("CPD - compress at $k=1$, $p=0.4$", "rcdecay-p0.4-k1", "compress-p0.4-k1"),
        ("Decayed support - compress at $k=1$, $p=0.4$", "dsupport-p0.4-k1", "compress-p0.4-k1"),
    ],
}

OPERATORS = sorted(p.name for p in ROOT.iterdir() if p.is_dir())


def rows(op: str, arm: str):
    return load(ROOT / op / arm)


def contrast(name: str, a: str, b: str) -> dict:
    diffs, pairs, per = [], [], {}
    for op in OPERATORS:
        ra, rb = rows(op, a), rows(op, b)
        if ra is None or rb is None:
            continue
        d = acc(ra) - acc(rb)
        diffs.append(d)
        pairs.append((ra, rb))
        per[op] = {"a": round(acc(ra), 2), "b": round(acc(rb), 2), "diff": round(d, 2)}
    mean = float(np.mean(diffs))
    return {"contrast": name, "a": a, "b": b, "n_operators": len(diffs),
            "mean_diff": round(mean, 2), "ci95": [round(v, 2) for v in cluster_boot(diffs)],
            "signflip_p": signflip_p(diffs),
            "same_sign": int(sum(np.sign(d) == np.sign(mean) for d in diffs)),
            "gee": gee(pairs), "per_operator": per}


def erosion() -> dict:
    """Relative accuracy lost when 40% of the confirmations are miscoded, per rule, paired."""
    out = {}
    for rule, tag in (("compress", "compress"), ("CPD", "rcdecay"), ("decayed support", "dsupport")):
        rel, absolute = [], []
        for op in OPERATORS:
            clean, noisy = rows(op, tag + "-p0"), rows(op, tag + "-p0.4")
            if clean is None or noisy is None:
                continue
            c, n = acc(clean), acc(noisy)
            absolute.append(c - n)
            rel.append(100.0 * (c - n) / c)
        out[rule] = {"n": len(rel), "mean_rel_loss_pct": round(float(np.mean(rel)), 1),
                     "median_rel_loss_pct": round(float(np.median(rel)), 1),
                     "ci95_rel": [round(v, 1) for v in cluster_boot(rel)],
                     "mean_abs_loss_points": round(float(np.mean(absolute)), 2),
                     "signflip_p": signflip_p(absolute),
                     "same_sign": int(sum(1 for v in absolute if v > 0))}
    return out


def interaction() -> dict:
    """Does the retention rule matter more under miscoded feedback than under clean feedback?

    Per operator the quantity is a difference of differences: the accuracy the compress baseline
    loses when 40% of the confirmations are miscoded, minus the accuracy the rule loses. It is
    positive when the rule erodes less than compress. This is the test behind the claim that the
    choice of rule is specific to the noisy regime; the ratio of relative losses is descriptive.
    """
    out = {}
    base_clean, base_noisy = "compress-p0", "compress-p0.4"
    for rule, tag in (("CPD", "rcdecay"), ("decayed support", "dsupport")):
        d, per = [], {}
        for op in OPERATORS:
            bc, bn = rows(op, base_clean), rows(op, base_noisy)
            rc, rn = rows(op, tag + "-p0"), rows(op, tag + "-p0.4")
            if None in (bc, bn, rc, rn):
                continue
            v = (acc(bc) - acc(bn)) - (acc(rc) - acc(rn))
            d.append(v)
            per[op] = round(v, 2)
        out[rule] = {"n": len(d), "mean_diff_of_losses": round(float(np.mean(d)), 2),
                     "ci95": [round(v, 2) for v in cluster_boot(d)],
                     "signflip_p": signflip_p(d),
                     "same_sign": int(sum(1 for v in d if v > 0)), "per_operator": per}
    return out


def per_arm() -> dict:
    out = {}
    for arm, (rule, p, k) in ARMS.items():
        vals, hits, entries = [], [], []
        for op in OPERATORS:
            r = rows(op, arm)
            if r is None:
                continue
            vals.append(acc(r))
            s = json.loads((ROOT / op / arm / "summary.json").read_text(encoding="utf-8"))
            hits.append(s["memory_hit_rate"])
            entries.append(s["final_memory"]["entries"])
        out[arm] = {"rule": rule, "miscoding": p, "k": k, "n": len(vals),
                    "mean_accuracy": round(float(np.mean(vals)), 2),
                    "ci95": [round(v, 2) for v in cluster_boot(vals)],
                    "per_operator": {op: round(acc(rows(op, arm)), 2) for op in OPERATORS
                                     if rows(op, arm) is not None},
                    "mean_memory_hit_rate": round(float(np.mean(hits)), 3),
                    "mean_entries": round(float(np.mean(entries)), 1)}
    return out


PASS2_LOG = REPO / "runs" / "sdr_agent_final" / "campaign.log"


def second_batch() -> set:
    """(operator, arm) pairs rerun with a larger per-slot context, read from the campaign log."""
    out = set()
    for line in PASS2_LOG.read_text(encoding="utf-8").splitlines():
        if " skip" in line or " rc=" not in line:
            continue
        op, arm = line.split()[1].split("/")[-2:]
        out.add((op, arm))
    return out


def batch_check() -> dict:
    """Every contrast whose two arms fall in different batches for some operator, recomputed
    without those operators. Within an operator the batches must not be mixed silently."""
    rerun = second_batch()
    out = {"rerun_arms": sorted(f"{op}/{arm}" for op, arm in rerun), "contrasts": []}
    for fam, items in CONTRASTS.items():
        for name, a, b in items:
            split = [op for op in OPERATORS if ((op, a) in rerun) != ((op, b) in rerun)]
            if not split:
                continue
            kept = [op for op in OPERATORS if op not in split]
            diffs = [acc(rows(op, a)) - acc(rows(op, b)) for op in kept]
            mean = float(np.mean(diffs))
            out["contrasts"].append({
                "contrast": name, "family": fam, "dropped": split, "n_operators": len(kept),
                "mean_diff": round(mean, 2),
                "ci95": [round(v, 2) for v in cluster_boot(diffs)],
                "signflip_p": signflip_p(diffs),
                "same_sign": int(sum(np.sign(d) == np.sign(mean) for d in diffs))})
    return out


def latency() -> dict:
    lat = []
    for op in OPERATORS:
        for arm in ARMS:
            s = ROOT / op / arm / "summary.json"
            if s.exists():
                lat.append(json.loads(s.read_text(encoding="utf-8"))["latency_p50_s"])
    return {"median_p50_s": round(float(np.median(lat)), 2), "n_arms": len(lat)}


def episodes() -> dict:
    counts = {op: len(rows(op, "frozen")) for op in OPERATORS}
    return {"per_operator": counts, "total_arm_episodes": sum(counts.values()) * len(ARMS)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "neuro" / "sdr_agent_stats.json")
    args = ap.parse_args()

    report = {"operators": OPERATORS, "episodes": episodes(), "arms": per_arm(),
              "erosion": erosion(), "interaction": interaction(), "latency": latency(),
              "batch_check": batch_check(),
              "contrasts": {}}
    for fam, items in CONTRASTS.items():
        res = [contrast(*c) for c in items]
        for r, p in zip(res, holm([r["signflip_p"] for r in res])):
            r["holm_p"] = round(p, 4)
        report["contrasts"][fam] = res

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"operators {len(OPERATORS)}  episodes/operator "
          f"{sorted(set(report['episodes']['per_operator'].values()))}")
    print(f"\n{'arm':22}{'acc %':>8}{'95% interval':>18}{'hit':>7}{'entries':>9}")
    for arm, d in report["arms"].items():
        print(f"{arm:22}{d['mean_accuracy']:8.2f}  [{d['ci95'][0]:5.2f},{d['ci95'][1]:6.2f}]"
              f"{d['mean_memory_hit_rate']:9.3f}{d['mean_entries']:9.1f}")
    print(f"\n{'contrast':46}{'diff':>7}{'95% interval':>17}{'n+-':>6}{'Holm':>8}{'OR':>7}")
    for fam, res in report["contrasts"].items():
        print(f"-- {fam}")
        for r in res:
            orv = r["gee"]["odds_ratio"] if r["gee"] else float("nan")
            print(f"{r['contrast']:46}{r['mean_diff']:7.2f}  [{r['ci95'][0]:5.2f},{r['ci95'][1]:6.2f}]"
                  f"{r['same_sign']:4d}/{r['n_operators']}{r['holm_p']:8.3f}{orv:7.2f}")
    print("\nerosion (accuracy lost at p=0.4, relative to clean feedback)")
    for rule, d in report["erosion"].items():
        print(f"  {rule:16} {d['mean_rel_loss_pct']:5.1f}%  95% [{d['ci95_rel'][0]}, {d['ci95_rel'][1]}]"
              f"  absolute {d['mean_abs_loss_points']:.2f} pts  {d['same_sign']}/{d['n']}")
    print("\ninteraction: loss of compress minus loss of the rule (points, paired by operator)")
    for rule, d in report["interaction"].items():
        print(f"  {rule:16} {d['mean_diff_of_losses']:5.2f}  95% [{d['ci95'][0]}, {d['ci95'][1]}]"
              f"  {d['same_sign']}/{d['n']}  sign-flip P={d['signflip_p']:.3f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
