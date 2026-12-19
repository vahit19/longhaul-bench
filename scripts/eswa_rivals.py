"""Two further references over all 26 feedback conditions -> docs/eswa/grid_rivals.json.

dsupport   decayed support (LRFU-style), at the default lam = 0.995 and at lam = 0.999, the value selected on
           the development plants and by every leave-one-operator-out fold (eswa_round2 tune)
oracle_cpd headroom reference that knows which records were never correctly confirmed (CPD otherwise)
Also budgets (generated: B in 25..400, k = 3; SDR: B in 50, 200, 400) at p = 0 and 0.4, independent noise.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
import replay_engine as R  # noqa: E402
import eswa_replay_grid as G  # noqa: E402

POLS = [("dsupport_lam0.995", "dsupport", {"lam": 0.995}), ("dsupport_lam0.999", "dsupport", {"lam": 0.999}),
        ("oracle_cpd", "oracle_cpd", {"p_hat": 0.2, "tau": 1000.0})]


def job(name):
    a = G.load(name)
    sdr = name.startswith("sdr:")
    rows = []
    for lab, pol, kw in POLS:
        for model in G.MODELS:
            for p in G.PS:
                if p == 0.0 and model != "iid":
                    continue
                s = R.summarize(R.replay(*a, policy=pol, model=model, p=p, trace=False, **kw))
                rows.append({"plant": name, "policy": lab, "model": model, "p": p, "pi": s["pi"]})
        for B in ((50, 200, 400) if sdr else (25, 50, 100, 200, 400)):
            for p in (0.0, 0.4):
                s = R.summarize(R.replay(*a, policy=pol, p=p, budget=B, trace=False, **kw))
                rows.append({"plant": name, "policy": lab, "model": "iid", "p": p, "B": B, "k": 3, "pi": s["pi"]})
    return rows


if __name__ == "__main__":
    plants = G.MAIN + G.EXTRA + G.CALIB + ["sdr:" + s for s in G.SDR]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 10) as pool:
        rows = [r for part in pool.imap_unordered(job, plants) for r in part]
    (REPO / "docs" / "eswa" / "grid_rivals.json").write_text(json.dumps(rows), encoding="utf-8")
    print("rows", len(rows))
