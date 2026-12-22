"""Agent campaign on the real aviation records (FAA SDRS plants).

Every arm of one operator runs on the same host in the same campaign, so the paired contrasts are
free of the host effect measured in the test-retest of the generated plants. Plants are built by
scripts/sdr_plants.py --out runs/sdr_agent_plants (2,005 reports per operator: 5 probe episodes,
probes every 100, 2,000 streamed). The agent observes the coded symptoms only: the free-text
Discrepancy field of a report states the corrective action taken, so it names that report's own
solution and cannot be shown to the agent.

Tiers are ordered so that a partial campaign still yields a complete comparison:
  1  the miscoded condition at three recalled records: frozen, compress, CPD, decayed support
  2  the same at one recalled record, the depth at which memory paid off on the generated plants
  3  clean feedback at three recalled records
  4  clean feedback and decayed support at one recalled record

Usage (inside the pod, llama-server already up):
  python3 scripts/sdr_campaign.py --jobs 24 --tiers 1,2,3,4 [--dry]
Resumable: an arm whose summary.json exists is skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PLANTS_DIR = REPO / "runs/sdr_agent_plants"
QWEN = "http://127.0.0.1:8080"
PROBE_SIZE, PROBE_EVERY, LIMIT = 5, 100, 2000

CPD = ["--policy", "rcpost_decay", "--p-hat", "0.2", "--tau", "1000"]
DSUP = ["--policy", "dsupport", "--lam", "0.999"]
COMPRESS = ["--policy", "compress"]
POLICIES = (("compress", COMPRESS), ("rcdecay", CPD), ("dsupport", DSUP))


def noisy(args, p):
    return [*args, *(["--feedback-noise", p] if p != "0" else [])]


# tier 1: 40% miscoding, three recalled records (the depth of the replay study on these records)
T1 = {"frozen": ["--operator", "frozen"],
      **{f"{t}-p0.4": ["--operator", "reflect", *noisy(a, "0.4")] for t, a in POLICIES}}
# tier 2: one recalled record under the same miscoding
T2 = {f"{t}-p0.4-k1": ["--operator", "reflect", *noisy(a, "0.4"), "--k", "1"]
      for t, a in POLICIES if t != "dsupport"}
# tier 3: clean feedback, three recalled records
T3 = {f"{t}-p0": ["--operator", "reflect", *a] for t, a in POLICIES}
# tier 4: one recalled record, clean feedback, and decayed support under miscoding
T4 = {**{f"{t}-p0-k1": ["--operator", "reflect", *a, "--k", "1"] for t, a in POLICIES if t != "dsupport"},
      "dsupport-p0.4-k1": ["--operator", "reflect", *noisy(DSUP, "0.4"), "--k", "1"]}


def operators() -> list:
    return sorted(p.name for p in PLANTS_DIR.iterdir() if p.is_dir() and (p / "world.json").exists())


def arms(tiers) -> list:
    out = []
    for tier, group in ((1, T1), (2, T2), (3, T3), (4, T4)):
        if tier in tiers:
            out += [(tier, f"runs/sdr_agent/{op}/{t}", op, a) for op in operators() for t, a in group.items()]
    return out


def run(arm):
    tier, out, op, a = arm
    od = REPO / out
    if (od / "summary.json").exists():
        return out, "skip"
    od.mkdir(parents=True, exist_ok=True)
    plant = PLANTS_DIR / op
    cmd = [sys.executable, str(REPO / "agents/longrun.py"),
           "--world", str(plant / "world.json"), "--episodes", str(plant / "episodes.jsonl"),
           *a, "--limit", str(LIMIT), "--probe-every", str(PROBE_EVERY), "--probe-size", str(PROBE_SIZE),
           "--seed", "7", "--endpoint", QWEN, "--traces", "--out", str(od)]
    t0 = time.time()
    with (od / "run.log").open("w") as log:
        rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
    return out, f"rc={rc} {time.time() - t0:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--tiers", default="1,2,3,4")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    order = [int(t) for t in a.tiers.split(",")]
    todo = sorted(arms(set(order)), key=lambda x: order.index(x[0]))
    print(len(todo), "arms", len(operators()), "operators", flush=True)
    if a.dry:
        for t in todo:
            print(t[0], t[1])
        return
    with ThreadPoolExecutor(a.jobs) as ex:
        for out, status in ex.map(run, todo):
            print(time.strftime("%H:%M:%S"), out, status, flush=True)


if __name__ == "__main__":
    main()
