"""Real-record plants from the FAA Service Difficulty Reporting System (SDRS).

Source: FAA SDR yearly CSV exports (https://www.faa.gov/av-info/download_SDR), public U.S. government
records. Each operator (OperatorDesignator) is one plant; each aircraft model in its fleet is one
machine. An episode is one report:
  problem  (machine, symptoms): ATA chapter (first two JASC digits), nature-of-condition code(s),
           stage-of-operation code, how-discovered code, precautionary-procedure code
  solution (component, mode):   JASC code (component), PartCondition (failure mode)
Reports with no usable JASC code or with PartCondition UNKNOWN/NONE/blank are dropped.
The 'manual' of a machine is built from the operator's reports of the previous year (2023):
for every symptom, the (component, mode) pairs reported with it. Pairs that appear in the stream
but never in that year are real manual gaps. Plausible alternatives for synthetic miscoding are the
manual pairs of the same machine. The stream is the operator's 2024-2025 reports in difficulty-date
order (ties by control number), restricted to its most frequent aircraft models.

Usage: python -I scripts/sdr_plants.py <dir with SDR-2023.csv, SDR-2024.csv, SDR-2025.csv> \
           --out runs/sdr_plants --operators 10 --models 6 --limit 2000
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
from pathlib import Path

DROP = {"", "UNKNOWN", "NONE", "NO TEST", "UNK"}


def load(src: Path):
    csv.field_size_limit(10 ** 8)
    out = []
    for y in (2023, 2024, 2025):
        with (src / f"SDR-{y}.csv").open(encoding="utf-8", errors="replace", newline="") as f:
            for r in csv.DictReader(f):
                jasc, cond = r["JASCCode"].strip(), r["PartCondition"].strip().upper()
                op, model = r["OperatorDesignator"].strip(), r["AircraftModel"].strip().upper()
                if len(jasc) != 4 or not jasc.isdigit() or cond in DROP or not op or not model:
                    continue
                try:
                    date = dt.datetime.strptime(r["DifficultyDate"].strip(), "%m/%d/%Y").date()
                except ValueError:
                    continue
                sym = [f"ata{jasc[:2]}"]
                sym += [f"nature-{c}" for c in {r[f"NatureOfCondition{x}"].strip() for x in "ABC"} if c]
                for fld, tag in (("StageOfOperationCode", "stage"), ("HowDiscoveredCode", "found"),
                                 ("PrecautionaryProcedureA", "action")):
                    v = r[fld].strip()
                    if v:
                        sym.append(f"{tag}-{v}")
                out.append({"op": op, "model": model, "date": date, "ctl": r["OperatorControlNumber"],
                            "year": date.year, "symptoms": sorted(set(sym)), "component": jasc, "mode": cond})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--out", type=Path, default=Path("runs/sdr_plants"))
    ap.add_argument("--operators", type=int, default=10)
    ap.add_argument("--models", type=int, default=6)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--probes", type=int, default=5)
    a = ap.parse_args()
    recs = load(a.src)
    stream_all = [r for r in recs if r["year"] >= 2024]
    ops = [o for o, _ in collections.Counter(r["op"] for r in stream_all).most_common(a.operators)]
    meta = {}
    for op in ops:
        mine = [r for r in recs if r["op"] == op]
        models = [m for m, _ in collections.Counter(r["model"] for r in mine if r["year"] >= 2024).most_common(a.models)]
        mid = {m: f"{op}-{i + 1:02d}" for i, m in enumerate(models)}
        hist = [r for r in mine if r["year"] == 2023 and r["model"] in mid]
        stream = sorted((r for r in mine if r["year"] >= 2024 and r["model"] in mid), key=lambda r: (r["date"], r["ctl"]))
        stream = stream[: a.probes + a.limit]
        codes, alarm_table = {}, []
        def code(s):
            if s not in codes:
                codes[s] = f"C{len(codes) + 1:04d}"
                alarm_table.append({"code": codes[s], "symptom": s})
            return codes[s]
        manuals = []
        for m, machine in mid.items():
            by_sym = collections.defaultdict(set)
            for r in hist:
                if r["model"] == m:
                    for s in r["symptoms"]:
                        by_sym[s].add(f"{r['component']} ({r['mode']})")
            manuals.append({"machine_id": machine, "sections": [{"rows": [
                {"symptom": s, "possible_causes": sorted(c)} for s, c in sorted(by_sym.items())]}]})
        for r in stream:
            for s in r["symptoms"]:
                code(s)
        # Fields the agent reads in the generated plants. The reports carry a free-text Discrepancy
        # field, but it states the corrective action taken ("C/A: removed and replaced ..."), so it
        # names the solution of the very episode and cannot be shown to the agent; the coded
        # symptoms are therefore the agent's only observation, as in the replay study.
        eps = [{"episode_id": f"E{i + 1:05d}", "machine_id": mid[r["model"]],
                "alarms": [{"code": codes[s]} for s in r["symptoms"]],
                "log_excerpt": [f"[{mid[r['model']]}] no maintenance log text available for this report"],
                "operator_note": "No operator note recorded.",
                "ground_truth": {"component": r["component"], "failure_mode": r["mode"]}}
               for i, r in enumerate(stream)]
        # Real past repairs of the machine: the operator's own reports of the previous year, the
        # same records the manual is built from, in date order.
        history = [{"machine_id": mid[r["model"]], "date": str(r["date"]),
                    "component": r["component"], "failure_mode": r["mode"]}
                   for r in sorted(hist, key=lambda r: (r["date"], r["ctl"])) if r["model"] in mid]
        known = {(mm["machine_id"], c) for mm in manuals for row in mm["sections"][0]["rows"] for c in row["possible_causes"]}
        gap = sum((e["machine_id"], f"{e['ground_truth']['component']} ({e['ground_truth']['failure_mode']})") not in known
                  for e in eps) / len(eps)
        d = a.out / op
        d.mkdir(parents=True, exist_ok=True)
        (d / "world.json").write_text(json.dumps({"source": "FAA SDRS", "operator": op,
            "machines": [{"machine_id": v, "aircraft_model": k} for k, v in mid.items()],
            "alarm_table": alarm_table, "manuals": manuals,
            "maintenance_history": history}), encoding="utf-8")
        with (d / "episodes.jsonl").open("w", encoding="utf-8") as f:
            for e in eps:
                f.write(json.dumps(e) + "\n")
        sols = collections.Counter((e["machine_id"], e["ground_truth"]["component"], e["ground_truth"]["failure_mode"]) for e in eps)
        meta[op] = {"episodes": len(eps), "machines": len(mid), "first": str(stream[0]["date"]),
                    "last": str(stream[-1]["date"]), "manual_gap": round(gap, 3),
                    "distinct_solutions": len(sols), "top_solution_share": round(sols.most_common(1)[0][1] / len(eps), 3)}
        print(op, meta[op], flush=True)
    (a.out / "plants.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
