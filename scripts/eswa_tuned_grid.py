"""Tuned recency rules over all 26 feedback conditions (parameters selected in eswa_round2 tune: on the
development plants for the generated plants, leave-one-operator-out for SDR, where every operator selected
the same value) -> docs/eswa/grid_tuned.json. Plant-level comparison with CPD at its tuned tau."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
import replay_engine as R  # noqa: E402
import eswa_replay_grid as G  # noqa: E402

GEN = [("genagents", {"ga_decay": 0.9}), ("memorybank", {"mb_gain": 100.0})]
SDRC = [("genagents", {"ga_decay": 0.8}), ("memorybank", {"mb_gain": 0.3})]


def job(name):
    a = G.load(name)
    rows = []
    for pol, kw in (SDRC if name.startswith("sdr:") else GEN):
        for model in G.MODELS:
            for p in G.PS:
                if p == 0.0 and model != "iid":
                    continue
                s = R.summarize(R.replay(*a, policy=pol, model=model, p=p, trace=False, **kw))
                rows.append({"plant": name, "policy": pol + "_tuned", "model": model, "p": p, "pi": s["pi"], **kw})
    return rows


if __name__ == "__main__":
    plants = G.MAIN + G.EXTRA + G.CALIB + ["sdr:" + s for s in G.SDR]
    with Pool(10) as pool:
        rows = [r for part in pool.imap_unordered(job, plants) for r in part]
    (REPO / "docs" / "eswa" / "grid_tuned.json").write_text(json.dumps(rows), encoding="utf-8")
    print("rows", len(rows))
