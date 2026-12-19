"""LaTeX rows of the agent contrasts (paper/eswa/tab_agent_rows.tex) from docs/eswa/agent_stats.json and of the
block-composition table (tab_multicopy_rows.tex) from docs/eswa/multicopy.json.

Usage: python scripts/eswa_agent_table.py [--stats docs/eswa/agent_stats.json]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
P = REPO / "paper" / "eswa"

NAMES = {"compress": "compress", "rcdecay": "CPD", "support": "support-weighted", "lfu": "LFU", "rc": "RC",
         "lru": "LRU", "dsupport": "decayed support"}
SECTIONS = [
    ("core", "Qwen2.5-3B, released plants and seeds 100--104 (10 plants)"),
    ("policy", None), ("systematic", None), ("echo_b50", None), ("vsfrozen", None),
    ("seeds", "Decayed support (exploratory), feedback seeds 8 and 9, both arms on one host (10 plants)"),
    ("gap", "Incomplete manuals (5 plants)"), ("gap_noisy", None),
    ("family", "Strict-vocabulary prompt (10 plants)"),
    ("matched", "Three recalled records ($k=3$)"), ("matched_k1", "One recalled record ($k=1$) against three, and against the frozen agent"),
]
MATCHED = ("matched", "matched_k1")   # written to tab_matched_rows.tex, the table of the matched replication
LABELS = {
    "learning": "Learning: compress vs frozen ($p=0$)",
    "miscoding": "Miscoding: compress, $p=0.4$ vs $p=0$",
    "safeguards": "Safeguards: compress, $p=0.4$",
    "learning (incomplete manuals)": "Learning: reflect vs frozen ($p=0$)",
    "safeguards (incomplete manuals)": "Both safeguards vs none ($p=0$)",
    "soft flag (incomplete manuals)": "Soft flag vs none ($p=0$)",
    "quarantine (incomplete manuals)": "Quarantine vs none ($p=0$)",
    "learning (incomplete manuals, p=0.4)": "Learning: reflect vs frozen ($p=0.4$)",
    "safeguards (incomplete manuals, p=0.4)": "Both safeguards vs none ($p=0.4$)",
    "soft flag (incomplete manuals, p=0.4)": "Soft flag vs none ($p=0.4$)",
    "quarantine (incomplete manuals, p=0.4)": "Quarantine vs none ($p=0.4$)",
    "CPD vs frozen (p=0.4)": "CPD vs frozen ($p=0.4$)",
    "decayed support vs frozen (p=0.4)": "Decayed support vs frozen ($p=0.4$)",
    "safeguards vs CPD (p=0.4)": "Compress with safeguards vs CPD ($p=0.4$)",
    "CPD vs compress (k=1, p=0)": "CPD vs compress, $k=1$ ($p=0$)",
    "CPD vs compress (k=1, p=0.4)": "CPD vs compress, $k=1$ ($p=0.4$)",
    "miscoding (compress, k=1)": "Miscoding: compress, $k=1$, $p=0.4$ vs $p=0$",
    "CPD k=1 vs k=3 (p=0.4)": "CPD, $k=1$ vs $k=3$ ($p=0.4$)",
    "CPD k=1 vs frozen (p=0.4)": "CPD, $k=1$, vs frozen ($p=0.4$)",
    "dsupport vs rcdecay (p=0.4, seed 8)": "Decayed support vs CPD ($p=0.4$, seed 8)",
    "dsupport vs rcdecay (p=0.4, seed 9)": "Decayed support vs CPD ($p=0.4$, seed 9)",
    "learning (matched)": "Learning: compress vs frozen ($p=0$)",
    "miscoding (matched)": "Miscoding: compress, $p=0.4$ vs $p=0$",
    "CPD vs compress (matched, p=0)": "CPD vs compress ($p=0$)",
    "CPD vs compress (matched, p=0.4)": "CPD vs compress ($p=0.4$)",
    "decayed support vs CPD (matched, p=0)": "Decayed support vs CPD ($p=0$)",
    "decayed support vs CPD (matched, p=0.4)": "Decayed support vs CPD ($p=0.4$)",
    "CPD vs frozen (matched, p=0.4)": "CPD vs frozen ($p=0.4$)",
    "decayed support vs frozen (matched, p=0.4)": "Decayed support vs frozen ($p=0.4$)",
    "k=1 vs k=3 (CPD, matched, p=0)": "CPD, $k=1$ vs $k=3$ ($p=0$)",
    "k=1 vs k=3 (CPD, matched, p=0.4)": "CPD, $k=1$ vs $k=3$ ($p=0.4$)",
    "k=1 vs k=3 (compress, matched, p=0)": "Compress, $k=1$ vs $k=3$ ($p=0$)",
    "k=1 vs k=3 (compress, matched, p=0.4)": "Compress, $k=1$ vs $k=3$ ($p=0.4$)",
    "CPD vs compress (matched, k=1, p=0)": "CPD vs compress, $k=1$ ($p=0$)",
    "CPD vs compress (matched, k=1, p=0.4)": "CPD vs compress, $k=1$ ($p=0.4$)",
    "compress k=1 vs frozen (matched, p=0.4)": "Compress, $k=1$, vs frozen ($p=0.4$)",
    "CPD k=1 vs frozen (matched, p=0.4)": "CPD, $k=1$, vs frozen ($p=0.4$)",
}


def label(c):
    n = c["contrast"]
    if n in LABELS:
        return LABELS[n]
    m = re.match(r"(learning|miscoding|rcdecay vs compress \(p=0.4\)) \((qwen|llama)\)", n)
    if m:
        what, fam = m.groups()
        fam = {"qwen": "Qwen2.5-3B", "llama": "Llama-3.2-3B"}[fam]
        what = {"learning": "learning", "miscoding": "miscoding ($p=0.4$)",
                "rcdecay vs compress (p=0.4)": "CPD vs compress ($p=0.4$)"}[what]
        return f"{fam}: {what}"
    m = re.match(r"(\w+) vs (\w+) \((.*)\)$", n)
    if m:
        a, b, cond = m.groups()
        cond = cond.replace("echo 0.4", "self-reinforcing, p=0.4").replace("systematic 0.4", "systematic, p=0.4") \
            .replace("B=50, ", "$B=50$, ")
        cond = re.sub(r"p=(0\.4|0)(?![.\d])", r"$p=\1$", cond)
        return f"{NAMES.get(a, a)} vs {NAMES.get(b, b)} ({cond})"
    m = re.match(r"k=(\d) vs k=3 \(rcdecay, p=0\)", n)
    if m:
        return f"CPD, $k={m.group(1)}$ vs $k=3$ ($p=0$)"
    return n


MC = [("fifo", "FIFO / compress"), ("lru", "LRU"), ("lfu", "LFU"), ("rc", "RC"), ("enn", "ENN"),
      ("support", "Support-weighted"), ("memorybank", "MemoryBank-style"), ("genagents", "GA-style"),
      ("rcpost_ph0.2", "RC-posterior"), ("dsupport_lam0.999", "Decayed support"), ("rcpost_decay_ph0.2_tau1000", "CPD")]


def multicopy_rows():
    """Rows of the block-composition table (tab_multicopy_rows.tex) from docs/eswa/multicopy.json."""
    src = REPO / "docs" / "eswa" / "multicopy.json"
    if not src.exists():
        return
    summ = json.loads(src.read_text(encoding="utf-8"))["summary"]
    best = {(data, p, k): max(summ[f"{data}/{pol}/p{p}"][k] for pol, _ in MC)
            for data in ("generated", "sdr") for p in ("0.0", "0.4") for k in ("pi", "multi")}
    lines = []
    for pol, name in MC:
        cells = []
        for data in ("generated", "sdr"):
            for p in ("0.0", "0.4"):
                for k in ("pi", "multi"):
                    v = summ[f"{data}/{pol}/p{p}"][k]
                    t = f"{v:.3f}"
                    cells.append(chr(92) + "textbf{" + t + "}" if abs(v - best[(data, p, k)]) < 5e-4 else t)
        lines.append(name + " & " + " & ".join(cells) + " " + chr(92) + chr(92))
    with open(P / "tab_multicopy_rows.tex", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", type=Path, default=REPO / "docs" / "eswa" / "agent_stats.json")
    a = ap.parse_args()
    d = json.loads(a.stats.read_text(encoding="utf-8"))
    out = {"tab_agent_rows.tex": [], "tab_matched_rows.tex": []}
    for fam, head in SECTIONS:
        rows = d["families"].get(fam, [])
        if not rows:
            continue
        lines = out["tab_matched_rows.tex" if fam in MATCHED else "tab_agent_rows.tex"]
        if head:
            lines.append(r"\multicolumn{6}{l}{\textit{%s}} \\" % head)
        for c in rows:
            g = c.get("gee") or {}
            p = c["holm_signflip_p"]
            ps = "$<$0.001" if p < 0.001 else f"{p:.3f}"
            orr = f"{g['odds_ratio']:.2f}" if g else "--"
            lab = label(c)
            lab = lab[0].upper() + lab[1:]
            lines.append(f"\\quad {lab} & {c['mean_diff']:+.1f} & [{c['ci95'][0]:+.1f}, {c['ci95'][1]:+.1f}] & "
                         f"{c['same_sign']}/{c['n_plants']} & {ps} & {orr} \\\\")
    for name, lines in out.items():
        lines = [re.sub(r"(?<![\w$-])-(?=\d)", "$-$", ln) for ln in lines]
        with open(P / name, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        print(name, len(lines))
    multicopy_rows()


if __name__ == "__main__":
    main()
