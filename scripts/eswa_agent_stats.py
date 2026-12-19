"""Statistics for the ESWA agent campaign (runs/eswa).

Unit of replication: the plant. For every pre-specified contrast (arm A - arm B, same plants):
  mean paired difference in accuracy (points), 95% cluster-bootstrap interval over plants,
  exact sign-flip permutation p (all 2^n sign patterns), exact Wilcoxon signed-rank p,
  Holm correction within the contrast family, number of plants with the sign of the mean,
  episode-level GEE logistic regression (exchangeable working correlation, clustered by plant),
  and, per plant, a moving-block bootstrap interval (block 50 episodes) for temporal dependence.
Replay check: for every learning arm the exact case-base replay must reproduce the agent's
memory_used flag on every episode; recall precision and Delta+/- are computed from the replay.

Usage: python scripts/eswa_agent_stats.py --out docs/eswa/agent_stats.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import replay_engine as R  # noqa: E402
from pod_campaign import MAIN, NEW, GAP, CORE, SYSTEMATIC, GAPARMS, FAMILY, ECHO_B50, DSUP, GAPNOISY, SEEDS, RETEST, KDEPTH, K1  # noqa: E402

E = REPO / "runs" / "eswa"
PLANTS = list(MAIN) + list(NEW)


def replicate(tag):
    """Arms kept out of the prediction and graded analyses, whose set of 20 arms (all at k = 3) was fixed before
    these were run: repeats of an existing configuration (further feedback seeds, test-retest) and arms at another
    retrieval depth, whose conditional effects need their own calibration run. They are replayed and checked."""
    return tag.endswith(("-s8", "-s9", "-retest")) or "-k" in tag   # k arms: other retrieval depth, own calibration


def other_host(tag):
    """Arms in runs/eswa/qwen that ran on another host than the frozen and compress arms of tier 1 (decayed support,
    tier 7). The test-retest of tier 10 showed a host effect of about 2.6 points, so these arms are not paired with
    tier-1 arms; the matched replication (tiers 12-13) compares them on one host."""
    return tag in DSUP


def main_arm(tag):
    return not replicate(tag) and not other_host(tag)

CONTRASTS = {  # family -> [(name, arm A, arm B, directory)]
    "core": [("learning", "compress-p0", "frozen", "qwen"),
             ("miscoding", "compress-p0.4", "compress-p0", "qwen"),
             ("safeguards", "compress-p0.4-safeguards", "compress-p0.4", "qwen")],
    "policy": [(f"{a} vs {b} (p={p})", f"{a}-p{p}", f"{b}-p{p}", "qwen")
               for p in ("0", "0.4") for a, b in (("rcdecay", "compress"), ("rcdecay", "support"),
                                                   ("rcdecay", "lfu"), ("rcdecay", "rc"), ("rcdecay", "lru"), ("support", "compress"))],
    "systematic": [(f"{a} vs compress (systematic 0.4)", f"{a}-sys0.4", "compress-sys0.4", "qwen")
                   for a in ("support", "rcdecay")],
    "echo_b50": [(f"rcdecay vs {b} (echo 0.4)", "rcdecay-echo0.4", f"{b}-echo0.4", "qwen") for b in ("compress", "lfu", "support")]
                + [(f"rcdecay vs {b} (B=50, p=0.4)", "rcdecay-p0.4-B50", f"{b}-p0.4-B50", "qwen") for b in ("lfu", "support")],
    "gap": [("learning (incomplete manuals)", "reflect", "frozen", "gap"),
            ("safeguards (incomplete manuals)", "safeguards", "reflect", "gap"),
            ("soft flag (incomplete manuals)", "soft-flag", "reflect", "gap"),
            ("quarantine (incomplete manuals)", "quarantine2", "reflect", "gap")],
    "family": [(f"{n} ({f})", a, b, f"{f}-strict") for f in ("qwen", "llama")
               for n, a, b in (("learning", "compress-p0", "frozen"), ("miscoding", "compress-p0.4", "compress-p0"),
                               ("rcdecay vs compress (p=0.4)", "rcdecay-p0.4", "compress-p0.4"))],
    # how far each configuration is from the agent without memory under 40% miscoding
    "vsfrozen": [("CPD vs frozen (p=0.4)", "rcdecay-p0.4", "frozen", "qwen"),
                 ("safeguards vs CPD (p=0.4)", "compress-p0.4-safeguards", "rcdecay-p0.4", "qwen")],
    # matched replication (tiers 12-13): every arm of a plant on one host, so no host effect enters the pairs
    "matched": [("learning (matched)", "compress-p0", "frozen", "qwen-matched"),
                ("miscoding (matched)", "compress-p0.4", "compress-p0", "qwen-matched"),
                ("CPD vs compress (matched, p=0)", "rcdecay-p0", "compress-p0", "qwen-matched"),
                ("CPD vs compress (matched, p=0.4)", "rcdecay-p0.4", "compress-p0.4", "qwen-matched"),
                ("decayed support vs CPD (matched, p=0)", "dsupport-p0", "rcdecay-p0", "qwen-matched"),
                ("decayed support vs CPD (matched, p=0.4)", "dsupport-p0.4", "rcdecay-p0.4", "qwen-matched"),
                ("CPD vs frozen (matched, p=0.4)", "rcdecay-p0.4", "frozen", "qwen-matched"),
                ("decayed support vs frozen (matched, p=0.4)", "dsupport-p0.4", "frozen", "qwen-matched")],
    "matched_k1": [("k=1 vs k=3 (CPD, matched, p=0)", "rcdecay-p0-k1", "rcdecay-p0", "qwen-matched"),
                   ("k=1 vs k=3 (CPD, matched, p=0.4)", "rcdecay-p0.4-k1", "rcdecay-p0.4", "qwen-matched"),
                   ("k=1 vs k=3 (compress, matched, p=0)", "compress-p0-k1", "compress-p0", "qwen-matched"),
                   ("k=1 vs k=3 (compress, matched, p=0.4)", "compress-p0.4-k1", "compress-p0.4", "qwen-matched"),
                   ("CPD vs compress (matched, k=1, p=0)", "rcdecay-p0-k1", "compress-p0-k1", "qwen-matched"),
                   ("CPD vs compress (matched, k=1, p=0.4)", "rcdecay-p0.4-k1", "compress-p0.4-k1", "qwen-matched"),
                   ("compress k=1 vs frozen (matched, p=0.4)", "compress-p0.4-k1", "frozen", "qwen-matched"),
                   ("CPD k=1 vs frozen (matched, p=0.4)", "rcdecay-p0.4-k1", "frozen", "qwen-matched")],
    # further feedback seeds for the exploratory decayed-support contrast
    "seeds": [(f"dsupport vs rcdecay (p=0.4, seed {sd})", f"dsupport-p0.4-s{sd}", f"rcdecay-p0.4-s{sd}", "qwen") for sd in (8, 9)],
    # tier 9 ran on another host than the frozen arm of tier 3, so learning is not contrasted here
    "gap_noisy": [("safeguards (incomplete manuals, p=0.4)", "safeguards-p0.4", "reflect-p0.4", "gap"),
                  ("soft flag (incomplete manuals, p=0.4)", "soft-flag-p0.4", "reflect-p0.4", "gap"),
                  ("quarantine (incomplete manuals, p=0.4)", "quarantine2-p0.4", "reflect-p0.4", "gap")],
}


def load(d: Path):
    f = d / "results.jsonl"
    if not (d / "summary.json").exists():
        return None
    return [json.loads(l) for l in f.open(encoding="utf-8")]


def acc(rows):
    return 100.0 * sum(r["exact_correct"] for r in rows) / len(rows)


def signflip_p(d):
    d = np.asarray(d)
    obs = abs(d.mean())
    n = len(d)
    cnt = sum(abs((d * np.array(s)).mean()) >= obs - 1e-12 for s in itertools.product((1, -1), repeat=n))
    return cnt / 2 ** n


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def cluster_boot(d, B=10000, seed=1):
    rng = np.random.default_rng(seed)
    d = np.asarray(d)
    m = rng.choice(d, size=(B, len(d)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def block_boot(a_rows, b_rows, block=50, B=2000, seed=1):
    """Paired moving-block bootstrap of the accuracy difference on one plant."""
    by = {r["episode_id"]: r["exact_correct"] for r in b_rows}
    x = np.array([int(r["exact_correct"]) - int(by[r["episode_id"]]) for r in a_rows if r["episode_id"] in by])
    rng = np.random.default_rng(seed)
    n, k = len(x), int(np.ceil(len(x) / block))
    starts = rng.integers(0, n - block + 1, size=(B, k))
    m = np.array([np.concatenate([x[s:s + block] for s in row])[:n].mean() for row in starts])
    return 100 * float(np.percentile(m, 2.5)), 100 * float(np.percentile(m, 97.5))


def gee(pairs):
    """Episode-level logistic GEE: correct ~ arm, clustered by plant (exchangeable)."""
    try:
        import statsmodels.api as sm
    except ImportError:
        return None
    y, x, g = [], [], []
    for pi, (ra, rb) in enumerate(pairs):
        for rows, arm in ((ra, 1), (rb, 0)):
            for r in rows:
                y.append(int(r["exact_correct"])); x.append(arm); g.append(pi)
    X = sm.add_constant(np.array(x, dtype=float))
    res = sm.GEE(np.array(y), X, groups=np.array(g), family=sm.families.Binomial(),
                 cov_struct=sm.cov_struct.Exchangeable()).fit()
    lo, hi = res.conf_int()[1]
    return {"odds_ratio": float(np.exp(res.params[1])), "or_ci": [float(np.exp(lo)), float(np.exp(hi))],
            "p": float(res.pvalues[1])}


def contrast(name, a, b, fam):
    diffs, pairs, per = [], [], {}
    for p in (list(GAP) if fam == "gap" else PLANTS):
        ra, rb = load(E / fam / p / a), load(E / fam / p / b)
        if ra is None or rb is None:
            continue
        d = acc(ra) - acc(rb)
        diffs.append(d)
        pairs.append((ra, rb))
        per[p] = {"a": round(acc(ra), 2), "b": round(acc(rb), 2), "diff": round(d, 2),
                  "block95": [round(v, 2) for v in block_boot(ra, rb)]}
    if len(diffs) < 3:
        return None
    mean = float(np.mean(diffs))
    w = stats.wilcoxon(diffs, method="exact") if any(diffs) else None
    return {"contrast": name, "a": a, "b": b, "n_plants": len(diffs), "mean_diff": round(mean, 2),
            "ci95": [round(v, 2) for v in cluster_boot(diffs)], "signflip_p": signflip_p(diffs),
            "wilcoxon_p": float(w.pvalue) if w else 1.0,
            "same_sign": sum(np.sign(d) == np.sign(mean) for d in diffs), "gee": gee(pairs), "per_plant": per}


def replay_check(fam="qwen"):
    """Agent memory_used vs replay recall, and replayed pi / Delta+- per arm."""
    out = {}
    for p in PLANTS:
        wdir, ps, pe, lim = (MAIN | NEW)[p]
        setup = R.generated_plant(REPO / wdir, probe_size=ps, probe_every=pe, limit=lim)
        frozen = load(E / fam / p / "frozen")
        fz = {r["episode_id"]: r["exact_correct"] for r in frozen} if frozen else {}
        for tag, a in {**CORE, **SYSTEMATIC, **ECHO_B50, **DSUP, **SEEDS, **RETEST, **KDEPTH, **K1}.items():
            if "reflect" not in a or "echo" in a:   # echo arms depend on the agent's answers: not replayable
                continue
            rows = load(E / fam / p / tag)
            if rows is None:
                continue
            kw = {"policy": a[a.index("--policy") + 1], "operator": "reflect"}
            kw["policy"] = {"importance": "support"}.get(kw["policy"], kw["policy"])
            if "--feedback-noise" in a:
                kw["p"] = float(a[a.index("--feedback-noise") + 1])
            if "--noise-model" in a:
                kw["model"] = a[a.index("--noise-model") + 1]
            if "--p-hat" in a:
                kw["p_hat"] = float(a[a.index("--p-hat") + 1])
            if "--defense" in a:
                kw["defense"] = a[a.index("--defense") + 1]
            if "--tau" in a:
                kw["tau"] = float(a[a.index("--tau") + 1])
            if "--k" in a:
                kw["k"] = int(a[a.index("--k") + 1])
            if "--lam" in a:
                kw["lam"] = float(a[a.index("--lam") + 1])
            if "--seed" in a:
                kw["seed"] = int(a[a.index("--seed") + 1])
            if "--budget" in a:
                kw["budget"] = int(a[a.index("--budget") + 1])
            recs = {r["id"]: r for r in R.replay(*setup, trace=False, **kw)}
            mism = sum((recs[r["episode_id"]]["n_rec"] > 0) != bool(r["memory_used"]) for r in rows)
            groups = {"correct": [], "misleading": [], "none": [], "rank1": [], "rank2+": [], "nc1": [], "nc2+": []}
            for r in rows:
                q = recs[r["episode_id"]]
                groups[q["label"]].append(r)
                if q["label"] == "correct":
                    groups["rank1" if q["rank"] == 1 else "rank2+"].append(r)
                    groups["nc1" if q["n_correct"] == 1 else "nc2+"].append(r)
            def d(g):
                g = [r for r in g if r["episode_id"] in fz]
                return 100 * (sum(r["exact_correct"] for r in g) - sum(fz[r["episode_id"]] for r in g)) / len(g) if g else None
            kb = len(groups["correct"]) + len(groups["misleading"])
            out[f"{p}/{tag}"] = {"replay_mismatch": mism, "pi": len(groups["correct"]) / kb if kb else None,
                                 "omega": kb / len(rows), "d_plus": d(groups["correct"]),
                                 "d_minus": d(groups["misleading"]), "d_zero": d(groups["none"]),
                                 "graded": {g: {"n": len(groups[g]), "d": d(groups[g])} for g in ("rank1", "rank2+", "nc1", "nc2+")}}
    return out


def predict_graded(rep, ref="compress-p0", fam="qwen", keep=main_arm):
    """Graded form of Lemma 1: strata 'one correct record', 'several correct records', 'misleading', 'none'.
    Stratum effects are measured on the reference arm of the same plant; stratum shares come from replay."""
    pairs = []
    for key, v in rep.items():
        plant, tag = key.split("/", 1)
        r0 = rep.get(f"{plant}/{ref}")
        if tag == ref or not keep(tag) or not r0 or v["pi"] is None:
            continue
        g0 = r0.get("graded", {})
        eff = {"nc1": g0.get("nc1", {}).get("d"), "nc2+": g0.get("nc2+", {}).get("d"),
               "mis": r0["d_minus"], "none": r0["d_zero"] or 0.0}
        if None in eff.values():
            continue
        acc = load(E / fam / plant / tag)
        fz = load(E / fam / plant / "frozen")
        if not acc or not fz:
            continue
        n = len(acc)
        kb = v["omega"] * n
        n1, n2 = v["graded"]["nc1"]["n"], v["graded"]["nc2+"]["n"]
        nm = kb - n1 - n2
        pred = (n1 * eff["nc1"] + n2 * eff["nc2+"] + nm * eff["mis"] + (n - kb) * eff["none"]) / n
        obs = 100 * (sum(r["exact_correct"] for r in acc) / n - sum(r["exact_correct"] for r in fz) / len(fz))
        pairs.append({"plant": plant, "arm": tag, "pred": pred, "obs": obs, "multi": n2 / kb if kb else None})
    x = np.array([q["pred"] for q in pairs]); y = np.array([q["obs"] for q in pairs])
    by_arm = {}
    for q in pairs:
        by_arm.setdefault(q["arm"], []).append(q)
    from scipy.stats import spearmanr
    bm = {k: {"pred": float(np.mean([q["pred"] for q in v])), "obs": float(np.mean([q["obs"] for q in v])),
              "multi": float(np.mean([q["multi"] for q in v])), "n": len(v)} for k, v in by_arm.items()}
    ks = list(bm)
    return {"pairs": pairs, "n": len(pairs), "pearson_r": float(np.corrcoef(x, y)[0, 1]), "mae_points": float(np.mean(np.abs(x - y))),
            "bias_points": float(np.mean(x - y)), "slope": float(np.polyfit(x, y, 1)[0]),
            "spearman_arms": float(spearmanr([bm[k]["pred"] for k in ks], [bm[k]["obs"] for k in ks])[0]), "by_arm": bm}


def predict(rep, ref="compress-p0", fam="qwen", keep=main_arm):
    """Lemma 1 out of sample: Delta+/- measured on the reference arm of the same plant predict the accuracy
    gain over the frozen arm of every other replayable arm from its replayed pi and omega."""
    pairs = []
    for key, v in rep.items():
        plant, tag = key.split("/", 1)
        r0 = rep.get(f"{plant}/{ref}")
        if tag == ref or not keep(tag) or not r0 or None in (r0["d_plus"], r0["d_minus"], v["pi"]):
            continue
        acc = load(E / fam / plant / tag)
        fz = load(E / fam / plant / "frozen")
        if not acc or not fz:
            continue
        obs = 100 * (sum(r["exact_correct"] for r in acc) / len(acc) - sum(r["exact_correct"] for r in fz) / len(fz))
        pred = v["omega"] * (v["pi"] * r0["d_plus"] + (1 - v["pi"]) * r0["d_minus"]) + (1 - v["omega"]) * (r0["d_zero"] or 0.0)
        pairs.append({"plant": plant, "arm": tag, "pred": pred, "obs": obs})
    if len(pairs) < 3:
        return {"pairs": pairs}
    x = np.array([q["pred"] for q in pairs]); y = np.array([q["obs"] for q in pairs])
    by_arm = {}
    for q in pairs:
        by_arm.setdefault(q["arm"], []).append(q)
    from scipy.stats import spearmanr
    am = {k: (np.mean([q["pred"] for q in v]), np.mean([q["obs"] for q in v])) for k, v in by_arm.items()}
    return {"pairs": pairs, "n": len(pairs), "pearson_r": float(np.corrcoef(x, y)[0, 1]),
            "mae_points": float(np.mean(np.abs(x - y))), "bias_points": float(np.mean(x - y)),
            "slope": float(np.polyfit(x, y, 1)[0]),
            "spearman_arms": float(spearmanr([a for a, _ in am.values()], [b for _, b in am.values()])[0]),
            "by_arm": {k: {"pred": float(np.mean([q["pred"] for q in v])), "obs": float(np.mean([q["obs"] for q in v])),
                           "n": len(v)} for k, v in by_arm.items()}}


def condition(tag):
    """Feedback condition of an arm tag (the part after the policy name)."""
    return tag.split("-", 1)[1]


def prediction_extras(pred):
    """Rank agreement of predicted and observed arm means within each feedback condition, and the mean-only baseline:
    the error of predicting each pair by the mean observed gain of its feedback condition."""
    from scipy.stats import spearmanr
    by = {}
    for arm, v in pred["by_arm"].items():
        by.setdefault(condition(arm), []).append((v["pred"], v["obs"]))
    within = {c: {"n_arms": len(v), "spearman": float(spearmanr([a for a, _ in v], [b for _, b in v])[0])}
              for c, v in by.items() if len(v) >= 3}
    cm = {}
    for q in pred["pairs"]:
        cm.setdefault(condition(q["arm"]), []).append(q["obs"])
    base = float(np.mean([abs(q["obs"] - np.mean(cm[condition(q["arm"])])) for q in pred["pairs"]]))
    am = np.array([[v["pred"], v["obs"]] for v in pred["by_arm"].values()])
    return {"spearman_within": within, "mae_condition_mean_baseline": base,
            "mae_arm_means": float(np.mean(np.abs(am[:, 0] - am[:, 1])))}


def kdepth_summary(rep):
    """Replayed precision, multi-copy share and conditional effects of the retrieval-depth arms and their k = 3 twins."""
    tags = sorted({k.split("/", 1)[1] for k in rep if "-k" in k} | {"compress-p0", "compress-p0.4", "rcdecay-p0", "rcdecay-p0.4"})
    out = {}
    for t in tags:
        vs = [v for k, v in rep.items() if k.split("/", 1)[1] == t]
        plants = [k.split("/")[0] for k in rep if k.split("/", 1)[1] == t]
        if not vs:
            continue
        def m(f):
            x = [f(v) for v in vs if f(v) is not None]
            return float(np.mean(x)) if x else None
        kb = lambda v: v["graded"]["nc1"]["n"] + v["graded"]["nc2+"]["n"]
        out[t] = {"plants": plants, "pi": m(lambda v: v["pi"]), "omega": m(lambda v: v["omega"]),
                  "d_plus": m(lambda v: v["d_plus"]), "d_minus": m(lambda v: v["d_minus"]),
                  "multi_share_of_correct": m(lambda v: v["graded"]["nc2+"]["n"] / kb(v) if kb(v) else None)}
    return out


def seeds_pooled():
    """Decayed support minus CPD at p = 0.4, per plant averaged over feedback seeds 8 and 9 (tier 8), whose two arms
    ran together on one host; the seed-7 pair is left out because its arms ran on different hosts (tiers 1 and 7).
    Also the replayed precision and multi-copy share of the same arms."""
    diffs, per = [], {}
    for p in PLANTS:
        ds = []
        for a, b in (("dsupport-p0.4-s8", "rcdecay-p0.4-s8"), ("dsupport-p0.4-s9", "rcdecay-p0.4-s9")):
            ra, rb = load(E / "qwen" / p / a), load(E / "qwen" / p / b)
            if ra is not None and rb is not None:
                ds.append(acc(ra) - acc(rb))
        if len(ds) == 2:
            per[p] = ds
            diffs.append(float(np.mean(ds)))
    if len(diffs) < 3:
        return None
    m = float(np.mean(diffs))
    return {"n_plants": len(diffs), "mean_diff": m, "ci95": list(cluster_boot(diffs)), "signflip_p": signflip_p(diffs),
            "same_sign": int(sum(np.sign(d) == np.sign(m) for d in diffs)), "per_plant": per,
            "per_seed_mean": [float(np.mean([v[i] for v in per.values()])) for i in range(2)]}


def retest():
    """CPD at p = 0.4 run twice with the same seed, on an RTX 4090 (tier 1) and an RTX 3090 (tier 10)."""
    out = {}
    for p in PLANTS:
        ra, rb = load(E / "qwen" / p / "rcdecay-p0.4"), load(E / "qwen" / p / "rcdecay-p0.4-retest")
        if ra is None or rb is None:
            continue
        by = {r["episode_id"]: r for r in rb}
        same = [r["episode_id"] in by and r["exact_correct"] == by[r["episode_id"]]["exact_correct"] for r in ra]
        pa = [r["predicted"] == by[r["episode_id"]]["predicted"] for r in ra if r["episode_id"] in by]
        out[p] = {"acc_4090": acc(ra), "acc_3090": acc(rb), "diff": acc(rb) - acc(ra),
                  "same_correctness": float(np.mean(same)), "same_prediction": float(np.mean(pa))}
    if not out:
        return None
    d = [v["diff"] for v in out.values()]
    return {"n_plants": len(out), "mean_diff": float(np.mean(d)), "mean_abs_diff": float(np.mean(np.abs(d))),
            "max_abs_diff": float(np.max(np.abs(d))), "signflip_p": signflip_p(d),
            "same_prediction": float(np.mean([v["same_prediction"] for v in out.values()])), "per_plant": out}


def gap_split():
    """Accuracy on faults the manual lists and on faults it omits, per arm (plant means)."""
    out = {}
    for p, (wdir, *_ ) in GAP.items():
        world = json.loads((REPO / wdir / "world.json").read_text(encoding="utf-8"))
        gaps = {(m["machine_id"], c, mo) for m in world["manuals"] for c, mo in m["manual_gaps"]}
        eps = {}
        for line in (REPO / wdir / "episodes.jsonl").open(encoding="utf-8"):
            e = json.loads(line)
            eps[e["episode_id"]] = (e["machine_id"], e["ground_truth"]["component"], e["ground_truth"]["failure_mode"]) in gaps
        for arm in [*GAPARMS, *GAPNOISY]:
            rows = load(E / "gap" / p / arm)
            if rows is None:
                continue
            o = [r["exact_correct"] for r in rows if eps.get(r["episode_id"])]
            i_ = [r["exact_correct"] for r in rows if r["episode_id"] in eps and not eps[r["episode_id"]]]
            out.setdefault(arm, {})[p] = {"listed": 100 * np.mean(i_) if i_ else None, "omitted": 100 * np.mean(o) if o else None,
                                          "omitted_share": len(o) / len(rows)}
    summ = {}
    for arm, d in out.items():
        summ[arm] = {k: float(np.mean([v[k] for v in d.values() if v[k] is not None])) for k in ("listed", "omitted", "omitted_share")}
        summ[arm]["n_plants"] = len(d)
    return {"per_plant": out, "mean": summ}


def latency():
    """Seconds per agent episode (all finished arms, by directory family)."""
    out = {}
    for fam in ("qwen", "gap", "qwen-strict", "llama-strict"):
        xs = []
        for f in (E / fam).glob("*/*/results.jsonl"):
            if (f.parent / "summary.json").exists():
                xs += [json.loads(l)["latency_s"] for l in f.open(encoding="utf-8")]
        if xs:
            out[fam] = {"n": len(xs), "mean": float(np.mean(xs)), "median": float(np.median(xs))}
    return out


def graded(rep):
    """Accuracy gain over frozen when the first correct record is at rank 1 vs lower, and with one vs
    several correct records (plant means over all replayable arms of the plant)."""
    acc_ = {}
    for key, v in rep.items():
        plant = key.split("/")[0]
        if not main_arm(key.split("/", 1)[1]):
            continue
        for g, x in v.get("graded", {}).items():
            if x["d"] is not None and x["n"] >= 10:
                acc_.setdefault(g, {}).setdefault(plant, []).append(x["d"])
    return {g: {"mean": float(np.mean([np.mean(v) for v in d.values()])), "n_plants": len(d),
                "plants_list": {p: float(np.mean(v)) for p, v in d.items()}} for g, d in acc_.items()}


def audit(rep):
    """Break-even precision and exact-binomial audit size with the conditional effects of this campaign
    (reference arm compress-p0 of the ten plants), as in Proposition 3 (3-point loss, alpha = beta = 0.05)."""
    dp = [v["d_plus"] for k, v in rep.items() if k.endswith("/compress-p0") and v["d_plus"] is not None]
    dm = [v["d_minus"] for k, v in rep.items() if k.endswith("/compress-p0") and v["d_minus"] is not None]
    Dp, Dm = float(np.mean(dp)) / 100, float(np.mean(dm)) / 100
    pistar = -Dm / (Dp - Dm)
    per = [(-b / 100) / (a / 100 - b / 100) for a, b in zip(dp, dm)]
    gamma = 0.03 / (Dp - Dm)

    from audit_sample_size import exact_n, hoeffding_n
    n, c = exact_n(pistar, gamma, 0.05)
    return {"d_plus": Dp, "d_minus": Dm, "pi_star": pistar, "pi_star_range": [min(per), max(per)],
            "gamma": gamma, "n_exact": n, "flag_if_at_most": c, "n_hoeffding": hoeffding_n(gamma, 0.05),
            "n_exact_range": [exact_n(x, 0.03 / (a / 100 - b / 100), 0.05)[0] for x, a, b in zip(per, dp, dm)], "n_plants": len(dp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "docs/eswa/agent_stats.json")
    a = ap.parse_args()
    res = {"families": {}}
    for famname, items in CONTRASTS.items():
        rows = [c for c in (contrast(*it) for it in items) if c]
        for c, ph in zip(rows, holm([c["signflip_p"] for c in rows])):
            c["holm_signflip_p"] = ph
        for c, ph in zip(rows, holm([c["wilcoxon_p"] for c in rows])):
            c["holm_wilcoxon_p"] = ph
        res["families"][famname] = rows
        for c in rows:
            print(f"{famname:10s} {c['contrast']:40s} n={c['n_plants']} {c['mean_diff']:+.2f} {c['ci95']} "
                  f"signflip={c['signflip_p']:.4f} holm={c['holm_signflip_p']:.4f} sign={c['same_sign']}/{c['n_plants']}", flush=True)
    res["replay"] = replay_check()
    res["prediction"] = predict(res["replay"])
    res["prediction_graded"] = predict_graded(res["replay"])
    for k in ("prediction", "prediction_graded"):
        res[k].update(prediction_extras(res[k]))
    res["replay_family"] = {f: replay_check(f"{f}-strict") for f in ("qwen", "llama")}
    res["replay_matched"] = replay_check("qwen-matched")
    res["matched_kdepth"] = kdepth_summary(res["replay_matched"])
    # the matched replication as a second test of the identity: calibrate on its own compress arm, at each depth
    k3 = lambda t: "-k" not in t
    k1 = lambda t: t.endswith("-k1")
    res["prediction_matched"] = {
        "k3": predict(res["replay_matched"], "compress-p0", "qwen-matched", k3),
        "k3_graded": predict_graded(res["replay_matched"], "compress-p0", "qwen-matched", k3),
        "k1": predict(res["replay_matched"], "compress-p0-k1", "qwen-matched", k1)}
    res["gap_split"] = gap_split()
    res["latency"] = latency()
    res["graded"] = graded(res["replay"])
    res["audit"] = audit(res["replay"])
    res["seeds_pooled"] = seeds_pooled()
    res["retest"] = retest()
    a.out.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("->", a.out)


if __name__ == "__main__":
    main()
