"""Exact case-base replay engine (no language model) for the ESWA analyses.

The case base of an agent run depends only on the episode stream, the feedback seed and the
configuration, never on the model's answers, so every recalled block can be recomputed exactly.
This engine generalises scripts/cbm_baselines.py: any maintenance policy and feedback model of
agents/maintenance.py, any budget B, retrieval depth k, support weight w, assumed miscoding rate
p_hat, feedback delay d, and the manual-consistency safeguards. With the default settings it
reproduces scripts/cbm_baselines.py exactly (checked by --selftest).

Per episode it records: recall label (correct / misleading / none), the problem keys of the
recalled records, the number and best rank of recalled records naming the true solution, the
support S_e of the true solution among them, whether a correct recall rests only on miscoded
confirmations (coincidental), and the purity of the case base (share of records with at least
one truthful confirmation).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from agents.maintenance import MaintainedStore, FeedbackModel, write  # noqa: E402
from memory_replay import world_setup, run_params, SEED  # noqa: E402
from recall_precision import WORLDS, load_jsonl  # noqa: E402

ENN_EVERY = 50


def key(rec) -> tuple:
    return (rec["machine_id"], tuple(rec["symptoms"]))


def replay(setup, all_eps, stream_ids, probe_size, probe_every, policy="fifo", model="iid", p=0.0,
           budget=100, k=3, w=2.0, p_hat=0.2, delay=0, defense="none", operator="reflect",
           struct_seed=1234, trace=True, tau=float("inf"), seed=SEED, ga_decay=0.995, mb_gain=1.0,
           refresh="any", tie="support", lam=0.99):
    sym = lambda ep: [setup["alarm_symptom"][a["code"]] for a in ep["alarms"]
                      if a["code"] in setup["alarm_symptom"]]

    def consistent(mid, symptoms, comp, mode):
        cause = f"{comp} ({mode})"
        return any(r["symptom"] in symptoms and cause in r["possible_causes"]
                   for r in setup["manual_rows"].get(mid, []))

    n_sol = {m: len(v) for m, v in setup["plausible"].items()}
    store = MaintainedStore(budget, {"support": "importance", "enn": "fifo", "enn+support": "importance"}.get(policy, policy), k=k,
                            support_weight=w, p_hat=p_hat, n_solutions=n_sol, tau=tau, ga_decay=ga_decay,
                            mb_gain=mb_gain, refresh=refresh, tie=tie, tie_seed=seed, lam=lam)
    fb = FeedbackModel(model, p, setup["plausible"], seed=seed, struct_seed=struct_seed)
    by_id = {e["episode_id"]: e for e in all_eps}
    probes = all_eps[:probe_size]
    pending = []  # (due index, machine, symptoms, comp, mode, truthful)
    out = []

    def recall_block(ep):
        s = sym(ep)
        cases = store.recall(ep["machine_id"], s)
        if defense in ("read", "both"):
            cases = [c for c in cases if consistent(ep["machine_id"], s, c["component"], c["mode"])]
        return cases

    def flush(upto):
        while pending and pending[0][0] <= upto:
            _, mid, s, comp, mode, truthful = pending.pop(0)
            validator = (lambda c, m_, _mid=mid, _s=s: consistent(_mid, _s, c, m_)) \
                if defense in ("write", "both") else None
            store.next_truthful = truthful
            write(operator, store, mid, s, comp, mode, validator)
            for e in store.entries:
                if e["machine_id"] == mid and e["symptoms"] == sorted(s) and \
                        (e["component"], e["mode"]) == (comp, mode):
                    e["tc"] = e.get("tc", 0) + int(truthful)
                    break

    for i, eid in enumerate(stream_ids, 1):
        ep = by_id[eid]
        cases = recall_block(ep)
        gt = (ep["ground_truth"]["component"], ep["ground_truth"]["failure_mode"])
        hits = [r for r, c in enumerate(cases) if (c["component"], c["mode"]) == gt]
        label = "none" if not cases else ("correct" if hits else "misleading")
        rec = {"id": eid, "label": label, "n_rec": len(cases), "n_correct": len(hits),
               "rank": (hits[0] + 1) if hits else None,
               "S": sum(cases[r]["count"] for r in hits),
               "coincidental": bool(hits) and all(cases[r].get("tc", 0) == 0 for r in hits),
               "fault": gt, "machine": ep["machine_id"]}
        if trace:
            rec["keys"] = sorted({key(c) for c in cases})
        out.append(rec)
        sug = (cases[0]["component"], cases[0]["mode"]) if cases else None
        comp, mode, _ = fb(ep["machine_id"], ep["ground_truth"], sug)
        pending.append((i + delay, ep["machine_id"], sym(ep), comp, mode, (comp, mode) == gt))
        flush(i)
        if policy.startswith("enn") and i % ENN_EVERY == 0:
            store.enn_edit()
        if i % probe_every == 0 or i == len(stream_ids):
            for pe in probes:
                recall_block(pe)
        if trace and i % 50 == 0:
            n = len(store.entries)
            out[-1]["purity"] = sum(e.get("tc", 0) > 0 for e in store.entries) / n if n else None
    out[-1]["evictions"] = store.decay_evictions
    out[-1]["decay_changed"] = store.decay_changed
    out[-1]["wrong_share"] = (sum(e.get("tc", 0) == 0 for e in store.entries) / len(store.entries)
                              if store.entries else None)
    return out


def summarize(recs) -> dict:
    c = sum(r["label"] == "correct" for r in recs)
    w = sum(r["label"] == "misleading" for r in recs)
    kb = c + w
    co = sum(r["coincidental"] for r in recs)
    return {"pi": c / kb if kb else None, "omega": kb / len(recs),
            "coincidental": co / kb if kb else None,
            "pi_truthful": (c - co) / kb if kb else None}


def thinning_law(clean_recs, p) -> float:
    """Erosion law (Proposition 1) from the clean run's support of the true solution."""
    kb = [r for r in clean_recs if r["label"] != "none"]
    return sum(1 - p ** r["S"] for r in kb if r["S"] >= 1) / len(kb)


def displacement(clean_recs, noisy_recs) -> float:
    """Share of knowledge-bearing episodes whose recalled problem keys differ from the clean run."""
    pairs = [(a, b) for a, b in zip(clean_recs, noisy_recs) if a["label"] != "none" or b["label"] != "none"]
    return sum(a["keys"] != b["keys"] for a, b in pairs) / len(pairs)


def plant(world: str):
    """(setup, all_eps, stream_ids, probe_size, probe_every) for a released plant name."""
    ep_path = WORLDS[world]
    all_eps = load_jsonl(ep_path)
    stream_ids = [r["episode_id"] for r in load_jsonl(REPO / "runs" / world / "frozen" / "results.jsonl")]
    ps, pe = run_params(world, all_eps, stream_ids)
    return world_setup(ep_path.parent), all_eps, stream_ids, ps, pe


def generated_plant(world_dir: Path, probe_size=5, probe_every=50, limit=995):
    all_eps = load_jsonl(world_dir / "episodes.jsonl")
    stream_ids = [e["episode_id"] for e in all_eps[probe_size:probe_size + limit]]
    return world_setup(world_dir), all_eps, stream_ids, probe_size, probe_every


if __name__ == "__main__" and "--selftest" in sys.argv:
    ref = json.loads((REPO / "docs/paper/cbm_baselines.json").read_text(encoding="utf-8"))["per_plant"]
    bad = 0
    for world in WORLDS:
        args = plant(world)
        for pol in ("fifo", "lru", "lfu", "rc", "enn", "support", "enn+support"):
            for p in (0.0, 0.2, 0.4):
                eng_pol = {"enn+support": "enn+support"}.get(pol, pol)
                s = summarize(replay(*args, policy=pol, p=p, trace=False))
                r = ref[world][f"{pol}|{p}"]
                ok = abs(s["pi"] - r["pi"]) < 1e-12 and abs(s["omega"] - r["omega"]) < 1e-12
                bad += not ok
                print(world, pol, p, round(s["pi"], 4), round(r["pi"], 4), "OK" if ok else "MISMATCH", flush=True)
    print("mismatches:", bad)
