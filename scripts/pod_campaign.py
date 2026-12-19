"""ESWA agent campaign: every compared arm on one GPU host, run in parallel against llama-server.

All arms use agents/longrun.py with feedback seed 7. Plants:
  w42-w46  the five released plants (stream and probe settings of scripts/chain_main5.py)
  s100-s104 five further generated plants (generator --seed s, 1000 episodes, standard tier;
            5 probe episodes, probes every 50, 995 streamed)
  g43, g44, g45, g46, g47  incomplete-manual plants (manual gap 0.3; 50 probes every 200, 945 streamed)
Arms are grouped in priority tiers so that a partial campaign still yields complete comparisons.

Usage (inside the pod, servers already up):
  python3 scripts/pod_campaign.py --jobs 24 --tiers 1,2,3,4,5 [--dry]
Resumable: an arm whose summary.json exists is skipped.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
QWEN, LLAMA = "http://127.0.0.1:8080", "http://127.0.0.1:8082"

MAIN = {"w42": ("data/longhaul-v0-standard", 5, 50, 995), "w43": ("runs/repl_worlds/w43", 5, 50, 995),
        "w44": ("runs/repl_worlds/w44", 5, 50, 995), "w45": ("runs/repl_worlds/w45", 50, 100, 945),
        "w46": ("runs/repl_worlds/w46", 50, 100, 945)}
NEW = {f"s{s}": (f"runs/replay_worlds/s{s}", 5, 50, 995) for s in range(100, 105)}
GAP = {"g47": ("runs/gap_world", 50, 200, 945), **{f"g{s}": (f"runs/gap_worlds/g{s}", 50, 200, 945) for s in range(43, 47)}}
PLANTS = {**MAIN, **NEW}

# tag -> longrun arguments
CORE = {
    "frozen": ["--operator", "frozen"],
    "compress-p0": ["--operator", "reflect", "--policy", "compress"],
    "compress-p0.4": ["--operator", "reflect", "--policy", "compress", "--feedback-noise", "0.4"],
    "compress-p0.4-safeguards": ["--operator", "reflect", "--policy", "compress", "--feedback-noise", "0.4", "--defense", "both"],
    "lfu-p0": ["--operator", "reflect", "--policy", "lfu"],
    "lfu-p0.4": ["--operator", "reflect", "--policy", "lfu", "--feedback-noise", "0.4"],
    "rc-p0": ["--operator", "reflect", "--policy", "rc"],
    "rc-p0.4": ["--operator", "reflect", "--policy", "rc", "--feedback-noise", "0.4"],
    "lru-p0": ["--operator", "reflect", "--policy", "lru"],
    "lru-p0.4": ["--operator", "reflect", "--policy", "lru", "--feedback-noise", "0.4"],
    "support-p0": ["--operator", "reflect", "--policy", "importance"],
    "support-p0.4": ["--operator", "reflect", "--policy", "importance", "--feedback-noise", "0.4"],
    "rcdecay-p0": ["--operator", "reflect", "--policy", "rcpost_decay", "--p-hat", "0.2", "--tau", "1000"],
    "rcdecay-p0.4": ["--operator", "reflect", "--policy", "rcpost_decay", "--p-hat", "0.2", "--tau", "1000", "--feedback-noise", "0.4"],
}
SYSTEMATIC = {
    "compress-sys0.4": ["--operator", "reflect", "--policy", "compress", "--feedback-noise", "0.4", "--noise-model", "systematic"],
    "support-sys0.4": ["--operator", "reflect", "--policy", "importance", "--feedback-noise", "0.4", "--noise-model", "systematic"],
    "rcdecay-sys0.4": ["--operator", "reflect", "--policy", "rcpost_decay", "--p-hat", "0.2", "--tau", "1000", "--feedback-noise", "0.4", "--noise-model", "systematic"],
}
GAPARMS = {
    "frozen": ["--operator", "frozen"],
    "reflect": ["--operator", "reflect", "--policy", "compress"],
    "safeguards": ["--operator", "reflect", "--policy", "compress", "--defense", "both"],
    "soft-flag": ["--operator", "reflect", "--policy", "compress", "--defense", "soft"],
    "quarantine2": ["--operator", "reflect", "--policy", "compress", "--defense", "quarantine", "--quarantine", "2"],
}
FAMILY = {
    "frozen": ["--operator", "frozen"],
    "compress-p0": ["--operator", "reflect", "--policy", "compress"],
    "compress-p0.4": ["--operator", "reflect", "--policy", "compress", "--feedback-noise", "0.4"],
    "rcdecay-p0.4": ["--operator", "reflect", "--policy", "rcpost_decay", "--p-hat", "0.2", "--tau", "1000", "--feedback-noise", "0.4"],
}
# tier 6: self-reinforcing errors with the agent in the loop (a miscoded confirmation repeats the agent's
# own wrong diagnosis) and a scarce budget, where replay margins are largest
ECHO_B50 = {
    **{f"{t}-echo0.4": ["--operator", "reflect", "--policy", pol, "--feedback-noise", "0.4", "--noise-model", "echo", *extra]
       for t, pol, extra in (("compress", "compress", []), ("lfu", "lfu", []), ("support", "importance", []),
                             ("rcdecay", "rcpost_decay", ["--p-hat", "0.2", "--tau", "1000"]))},
    **{f"{t}-p0.4-B50": ["--operator", "reflect", "--policy", pol, "--feedback-noise", "0.4", "--budget", "50", *extra]
       for t, pol, extra in (("lfu", "lfu", []), ("support", "importance", []),
                             ("rcdecay", "rcpost_decay", ["--p-hat", "0.2", "--tau", "1000"]))},
}
# tier 7: decayed support (added after the replay comparisons; lam = exp(-1/1000))
DSUP = {f"dsupport-p{p}": ["--operator", "reflect", "--policy", "dsupport", "--lam", "0.999", *(["--feedback-noise", p] if p != "0" else [])]
        for p in ("0", "0.4")}
# tier 8: two further feedback seeds for the CPD / decayed-support contrast at p = 0.4
SEEDS = {f"{t}-p0.4-s{sd}": [*base, "--seed", str(sd)] for sd in (8, 9)
         for t, base in (("rcdecay", ["--operator", "reflect", "--policy", "rcpost_decay", "--p-hat", "0.2", "--tau", "1000",
                                      "--feedback-noise", "0.4"]),
                         ("dsupport", ["--operator", "reflect", "--policy", "dsupport", "--lam", "0.999", "--feedback-noise", "0.4"]))}
# tier 9: incomplete manuals under 40% miscoding
GAPNOISY = {f"{t}-p0.4": [*a, "--feedback-noise", "0.4"] for t, a in GAPARMS.items() if t != "frozen"}
# tier 10: test-retest of CPD at p = 0.4 on the second GPU type (same seed as tier 1)
RETEST = {"rcdecay-p0.4-retest": ["--operator", "reflect", "--policy", "rcpost_decay", "--p-hat", "0.2", "--tau", "1000",
                                  "--feedback-noise", "0.4"]}
KDEPTH = {f"rcdecay-p0-k{k}": ["--operator", "reflect", "--policy", "rcpost_decay", "--p-hat", "0.2", "--tau", "1000", "--k", str(k)] for k in (1, 5)}
# tier 11: the policy comparison at retrieval depth k = 1, the best depth of tier 5, on all ten plants
K1 = {f"{t}-p{p}-k1": ["--operator", "reflect", "--policy", pol, *extra, *(["--feedback-noise", p] if p != "0" else []), "--k", "1"]
      for t, pol, extra in (("compress", "compress", []), ("rcdecay", "rcpost_decay", ["--p-hat", "0.2", "--tau", "1000"]))
      for p in ("0", "0.4")}

# tiers 12 and 13: matched replication on one GPU type. Every arm of a plant runs on the same host in the same
# campaign, so the paired contrasts (policies, decayed support vs CPD, k = 1 vs k = 3, against the frozen agent)
# are free of the host effect seen in the test-retest of tier 10. Tier 12: released plants, tier 13: seeds 100-104.
MATCHED = {"frozen": CORE["frozen"],
           **{t: CORE[t] for t in ("compress-p0", "compress-p0.4", "rcdecay-p0", "rcdecay-p0.4")},
           **DSUP, **K1}


def arms(tiers):
    out = []  # (tier, out_dir, plant settings, args, endpoint, strict)
    if 1 in tiers:
        out += [(1, f"runs/eswa/qwen/{p}/{t}", PLANTS[p], a, QWEN, False) for p in PLANTS for t, a in CORE.items()]
    if 2 in tiers:
        out += [(2, f"runs/eswa/qwen/{p}/{t}", PLANTS[p], a, QWEN, False) for p in PLANTS for t, a in SYSTEMATIC.items()]
    if 3 in tiers:
        out += [(3, f"runs/eswa/gap/{p}/{t}", GAP[p], a, QWEN, False) for p in GAP for t, a in GAPARMS.items()]
    if 4 in tiers:
        out += [(4, f"runs/eswa/{fam}-strict/{p}/{t}", PLANTS[p], a, ep, True)
                for fam, ep in (("qwen", QWEN), ("llama", LLAMA)) for p in PLANTS for t, a in FAMILY.items()]
    if 5 in tiers:
        out += [(5, f"runs/eswa/qwen/{p}/{t}", PLANTS[p], a, QWEN, False) for p in MAIN for t, a in KDEPTH.items()]
    if 6 in tiers:
        out += [(6, f"runs/eswa/qwen/{p}/{t}", PLANTS[p], a, QWEN, False) for p in PLANTS for t, a in ECHO_B50.items()]
    if 7 in tiers:
        out += [(7, f"runs/eswa/qwen/{p}/{t}", PLANTS[p], a, QWEN, False) for p in PLANTS for t, a in DSUP.items()]
    if 8 in tiers:
        out += [(8, f"runs/eswa/qwen/{p}/{t}", PLANTS[p], a, QWEN, False) for p in PLANTS for t, a in SEEDS.items()]
    if 9 in tiers:
        out += [(9, f"runs/eswa/gap/{p}/{t}", GAP[p], a, QWEN, False) for p in GAP for t, a in GAPNOISY.items()]
    if 10 in tiers:
        out += [(10, f"runs/eswa/qwen/{p}/{t}", PLANTS[p], a, QWEN, False) for p in PLANTS for t, a in RETEST.items()]
    if 11 in tiers:   # rcdecay-p0-k1 already exists on the five MAIN plants (tier 5)
        out += [(11, f"runs/eswa/qwen/{p}/{t}", PLANTS[p], a, QWEN, False) for p in PLANTS for t, a in K1.items()
                if not (t == "rcdecay-p0-k1" and p in MAIN)]
    if 12 in tiers:
        out += [(12, f"runs/eswa/qwen-matched/{p}/{t}", PLANTS[p], a, QWEN, False) for p in MAIN for t, a in MATCHED.items()]
    if 13 in tiers:
        out += [(13, f"runs/eswa/qwen-matched/{p}/{t}", PLANTS[p], a, QWEN, False) for p in NEW for t, a in MATCHED.items()]
    return out


def run(arm):
    tier, out, (wdir, psize, pevery, limit), a, endpoint, strict = arm
    od = REPO / out
    if (od / "summary.json").exists():
        return out, "skip"
    od.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("LONGHAUL_STRICT_VOCAB", None)
    if strict:
        env["LONGHAUL_STRICT_VOCAB"] = "1"
    cmd = [sys.executable, str(REPO / "agents/longrun.py"), "--world", str(REPO / wdir / "world.json"),
           "--episodes", str(REPO / wdir / "episodes.jsonl"), *a, "--limit", str(limit),
           "--probe-every", str(pevery), "--probe-size", str(psize), *([] if "--seed" in a else ["--seed", "7"]),
           "--endpoint", endpoint, "--traces", "--out", str(od)]
    t0 = time.time()
    with (od / "run.log").open("w") as log:
        rc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    return out, f"rc={rc} {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--tiers", default="1,2,3,4,5")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    order = [int(t) for t in a.tiers.split(",")]
    todo = sorted(arms(set(order)), key=lambda x: order.index(x[0]))  # stable: priority tiers first
    print(len(todo), "arms", flush=True)
    if a.dry:
        for t in todo:
            print(t[0], t[1])
        return
    with ThreadPoolExecutor(a.jobs) as ex:
        for out, status in ex.map(run, todo):
            print(time.strftime("%H:%M:%S"), out, status, flush=True)


if __name__ == "__main__":
    main()
