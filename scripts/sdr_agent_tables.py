"""Emit the LaTeX rows of the real-record agent tables from sdr_agent_stats.json.

No number in the manuscript is typed by hand: both row files are written here from
the statistics file that scripts/sdr_agent_stats.py produces.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
STATS = ROOT / "docs" / "neuro" / "sdr_agent_stats.json"
OUT = ROOT / "paper" / "neuro"


def signed(x, nd=2):
    s = f"{abs(x):.{nd}f}"
    return ("$-$" if x < 0 else "+") + s


def plain(x, nd=2):
    return f"{x:.{nd}f}"


def interval(ci, nd=2):
    return "[%s, %s]" % (signed(ci[0], nd), signed(ci[1], nd))


def pval(p):
    if p >= 0.999:
        return "1.000"
    return f"{p:.3f}"


def arm_rows(d):
    """Mean accuracy per arm, grouped by retrieval depth."""
    label = {"compress": "FIFO/compress", "CPD": "CPD",
             "decayed support": "Decayed support", "frozen": "No memory (frozen)"}
    out = []
    out.append(r"\multicolumn{4}{l}{\textit{Three recalled records ($k=3$)}} \\")
    out.append(r"\quad %s & %s & [%s, %s] & -- \\" % (
        label["frozen"], plain(d["arms"]["frozen"]["mean_accuracy"]),
        plain(d["arms"]["frozen"]["ci95"][0]), plain(d["arms"]["frozen"]["ci95"][1])))
    for key, rule in (("compress", "compress"), ("rcdecay", "CPD"), ("dsupport", "decayed support")):
        clean = d["arms"][f"{key}-p0"]
        noisy = d["arms"][f"{key}-p0.4"]
        out.append(r"\quad %s & %s & [%s, %s] & %s \\" % (
            label[rule], plain(clean["mean_accuracy"]),
            plain(clean["ci95"][0]), plain(clean["ci95"][1]), plain(noisy["mean_accuracy"])))
    out.append(r"\addlinespace")
    out.append(r"\multicolumn{4}{l}{\textit{One recalled record ($k=1$)}} \\")
    for key, rule in (("compress", "compress"), ("rcdecay", "CPD"), ("dsupport", "decayed support")):
        clean = d["arms"].get(f"{key}-p0-k1")
        noisy = d["arms"][f"{key}-p0.4-k1"]
        if clean is None:
            out.append(r"\quad %s & -- & -- & %s \\" % (label[rule], plain(noisy["mean_accuracy"])))
        else:
            out.append(r"\quad %s & %s & [%s, %s] & %s \\" % (
                label[rule], plain(clean["mean_accuracy"]),
                plain(clean["ci95"][0]), plain(clean["ci95"][1]), plain(noisy["mean_accuracy"])))
    return out


FAMILY_TITLE = {
    "core": "Core contrasts",
    "rules": "Retention rules against the FIFO/compress baseline",
    "depth": "Retrieval depth",
}


def contrast_rows(d):
    out = []
    for fam in ("core", "rules", "depth"):
        rows = d["contrasts"][fam]
        out.append(r"\multicolumn{6}{l}{\textit{%s}} \\" % FAMILY_TITLE[fam])
        for r in rows:
            name = r["contrast"].replace(" - ", " vs ")
            out.append(r"\quad %s & %s & %s & %d/%d & %s & %.2f \\" % (
                name, signed(r["mean_diff"]), interval(r["ci95"]),
                r["same_sign"], r["n_operators"], pval(r["holm_p"]),
                r["gee"]["odds_ratio"]))
        if fam != "depth":
            out.append(r"\addlinespace")
    out.append(r"\addlinespace")
    out.append(r"\multicolumn{6}{l}{\textit{Difference of losses: loss of FIFO/compress minus loss of the rule, $p=0.4$ against clean}} \\")
    for rule in ("CPD", "decayed support"):
        it = d["interaction"][rule]
        name = "CPD" if rule == "CPD" else "Decayed support"
        out.append(r"\quad %s & %s & %s & %d/%d & %s & -- \\" % (
            name, signed(it["mean_diff_of_losses"]), interval(it["ci95"]),
            it["same_sign"], it["n"], pval(it["signflip_p"])))
    return out


def main():
    d = json.loads(STATS.read_text(encoding="utf-8"))
    (OUT / "tab_sdr_agent_rows.tex").write_text(
        "\n".join(arm_rows(d)) + "\n", encoding="utf-8", newline="\n")
    (OUT / "tab_sdr_agentc_rows.tex").write_text(
        "\n".join(contrast_rows(d)) + "\n", encoding="utf-8", newline="\n")
    print("wrote tab_sdr_agent_rows.tex and tab_sdr_agentc_rows.tex")


if __name__ == "__main__":
    main()
