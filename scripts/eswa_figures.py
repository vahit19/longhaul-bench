"""Figures for the ESWA manuscript (vector PDF, 600 dpi PNG preview) from docs/eswa/*.json.

F1  recall precision vs miscoding rate by policy, five noise models (40 generated plants)
F2  sensitivity of CPD to tau (generated plants and SDR)
F3  recall precision vs budget B for retrieval depth k = 1, 3, 5 (p = 0 and 0.4)
F4  erosion-law prediction vs observed precision, FIFO and CPD
F5  F1 on the service difficulty reports (10 operators)
F6  recall precision along the stream
"""

from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
D, OUT = REPO / "docs" / "eswa", REPO / "paper" / "eswa"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# fixed categorical order of the reference palette; CPD always slot 1
SERIES = [("dsupport_lam0.999", "Decayed support", "#191919"),
          ("rcpost_decay_ph0.2_tau1000", "CPD", "#257de0"), ("lru", "LRU", "#f47230"),
          ("support", "Support-weighted", "#00b894"), ("rc", "RC", "#f2a600"),
          ("lfu", "LFU", "#ee7fac"), ("memorybank", "MemoryBank-style", "#008a17"),
          ("fifo", "FIFO / compress", "#6a4ce2"), ("genagents", "GA-style", "#ec4647")]
MARK = {"CPD": "o", "LRU": "s", "Support-weighted": "^", "RC": "D", "LFU": "v", "MemoryBank-style": "P",
        "FIFO / compress": "x", "GA-style": "*", "RC-posterior": "o", "Decayed support": "h"}
# the two rules derived from the drift-and-miscoding model are drawn thick; decayed support in ink, not a series hue
THICK = ("CPD", "Decayed support")
# RC-posterior is CPD with tau = infinity: same hue, dashed, open markers
RCPOST = ("rcpost_ph0.2", "RC-posterior", "#257de0")
MODELS = [("iid", "Independent"), ("fault", "Fault-dependent"), ("burst", "Bursty"), ("systematic", "Systematic"),
          ("echo", "Self-reinforcing")]


def draw(ax, x, y, pol, lab, col):
    dashed = pol == RCPOST[0]
    ax.plot(x, y, color=col, lw=2.2 if lab in THICK else 1.4, ls="--" if dashed else "-", marker=MARK[lab], ms=3.5,
            mfc="white" if dashed else col, label=lab, zorder=3 if lab in THICK else 2)

# canvases of 7.2 in (5.4 in at 0.75 width) are placed at 6.5 in, a scale of 0.9: 9 pt type prints at about 8 pt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def curves(rows, ps):
    agg = defaultdict(list)
    for r in rows:
        if r.get("delay") or "defense" in r or "B" in r:
            continue
        agg[(r["model"], r["p"], r["policy"])].append(r["pi"])
    clean = {pol: st.mean(agg[("iid", 0.0, pol)]) for pol, _, _ in SERIES + [RCPOST]}
    return lambda model, pol: [clean[pol]] + [st.mean(agg[(model, p, pol)]) for p in ps[1:]]


def fig_policies(src, name, ps, ylab):
    rows = json.load(open(D / src))
    get = curves(rows, ps)
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.2), sharey=True)
    axs = axs.ravel()
    for ax, (model, title) in zip(axs, MODELS):
        for pol, lab, col in reversed(SERIES + [RCPOST]):
            draw(ax, ps, get(model, pol), pol, lab, col)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("Miscoding rate $p$")
        ax.set_xticks(ps)
    axs[0].set_ylabel(ylab)
    axs[3].set_ylabel(ylab)
    h, l = axs[0].get_legend_handles_labels()
    axs[5].axis("off")
    axs[5].legend(h[::-1], l[::-1], loc="center", ncol=1, fontsize=9)
    fig.subplots_adjust(hspace=0.62)
    save(fig, name)


def fig_budget():
    rows = json.load(open(D / "grid_budget.json"))
    agg = defaultdict(list)
    for r in rows:
        agg[(r["policy"], r["B"], r["k"], r["p"])].append(r["pi"])
    Bs = [25, 50, 100, 200, 400]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.0), sharex=True)
    for i, p in enumerate((0.0, 0.4)):
        for j, k in enumerate((1, 3, 5)):
            ax = axs[i, j]
            for pol, lab, col in reversed(SERIES + [RCPOST]):
                if not agg.get((pol, 100, k, p)):
                    continue
                draw(ax, Bs, [st.mean(agg[(pol, B, k, p)]) for B in Bs], pol, lab, col)
            ax.set_xscale("log")
            ax.minorticks_off()
            ax.set_xticks(Bs)
            ax.set_xticklabels([str(b) for b in Bs])
            ax.set_title(f"$k={k}$, $p={p}$", fontsize=9, color=INK)
            if i == 1:
                ax.set_xlabel("Budget $B$ (records)")
            if j == 0:
                ax.set_ylabel("Recall precision $\\pi$")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.09))
    save(fig, "Figure_3")


def fig_law():
    rows = [r for r in json.load(open(D / "grid_policies.json"))
            if not r["delay"] and r["model"] == "iid" and r["p"] in (0.2, 0.4, 0.6)]
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.9), sharey=True)
    for ax, (pol, lab, col) in zip(axs, [("fifo", "FIFO / compress", "#6a4ce2"), SERIES[1][:3]]):
        v = [r for r in rows if r["policy"] == pol]
        ax.scatter([r["law"] for r in v], [r["pi"] for r in v], s=9, color=col, alpha=0.7, linewidths=0)
        lo, hi = 0.35, 0.95
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
        mae = st.mean(abs(r["law"] - r["pi"]) for r in v)
        ax.set_title(f"{lab}\nMAE {mae:.3f}, {len(v)} cells", fontsize=9, color=INK)
        ax.set_xlabel("Erosion-law prediction $\\pi_{\\mathrm{law}}$")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    axs[0].set_ylabel("Observed recall precision $\\pi$")
    save(fig, "Figure_4")


def fig_sensitivity():
    g = [r for r in json.load(open(D / "grid_policies.json")) if not r["delay"] and r["model"] == "iid"]
    s = [r for r in json.load(open(D / "grid_sdr.json")) if not r.get("delay") and "defense" not in r
         and "B" not in r and r["model"] == "iid"]
    taus = [250, 500, 1000, 2000, 4000]
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.3))
    for ax, rows, title in ((axs[0], g, "Generated plants"), (axs[1], s, "Service difficulty reports")):
        for p, col in ((0.0, "#257de0"), (0.4, "#f47230")):
            y = [st.mean(r["pi"] for r in rows if r["policy"] == f"rcpost_decay_ph0.2_tau{t}" and r["p"] == p) for t in taus]
            ax.plot(taus, y, color=col, marker="o", ms=3.5, lw=1.6, label=f"$p={p}$")
            yinf = st.mean(r["pi"] for r in rows if r["policy"] == "rcpost_ph0.2" and r["p"] == p)
            ax.axhline(yinf, color=col, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_xticks(taus)
        ax.set_xticklabels([str(t) for t in taus])
        ax.minorticks_off()
        ax.set_xlabel("Time constant $\\tau$ (episodes)")
        ax.set_title(title, fontsize=9, color=INK)
    axs[0].set_ylabel("Recall precision $\\pi$ (CPD)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.1))
    save(fig, "Figure_2")


# arm tag -> (policy label for colour, condition label for marker)
AGENT_COL = {"compress": "#6a4ce2", "lru": "#f47230", "lfu": "#ee7fac", "rc": "#f2a600", "support": "#00b894",
             "rcdecay": "#257de0", "dsupport": "#191919"}
AGENT_LAB = {"compress": "Compress", "lru": "LRU", "lfu": "LFU", "rc": "RC", "support": "Support-weighted",
             "rcdecay": "CPD", "dsupport": "Decayed support"}
AGENT_COND = [("-p0.4-safeguards", "Independent 0.4, safeguards", "P"), ("-p0.4-B50", "Independent 0.4, $B=50$", "D"),
              ("-sys0.4", "Systematic 0.4", "s"), ("-p0.4", "Independent 0.4", "^"), ("-p0", "Clean", "o")]


def fig_agent():
    """F7: accuracy gain over the frozen agent, predicted from replay and one calibration run per plant
    against observed, for the plain and the graded identity (arm means over ten plants)."""
    d = json.load(open(D / "agent_stats.json"))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.5), sharex=True, sharey=True)
    for ax, key, title in zip(axs, ("prediction", "prediction_graded"),
                              ("Identity with recall precision", "Graded identity (copies of the correct solution)")):
        pr = d[key]
        lim = (-12.5, 8.5)
        ax.plot(lim, lim, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.scatter([q["pred"] for q in pr["pairs"]], [q["obs"] for q in pr["pairs"]], s=5, color="#c4c4c4", lw=0, zorder=2)
        for arm, v in pr["by_arm"].items():
            pol = arm.split("-")[0]
            mk = next(m for suf, _, m in AGENT_COND if arm.endswith(suf))
            ax.scatter(v["pred"], v["obs"], s=34, marker=mk, color=AGENT_COL[pol], edgecolor="white", lw=0.7, zorder=3)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.text(0.97, 0.05, f"$r={pr['pearson_r']:.2f}$, MAE {pr['mae_points']:.1f} points\nSpearman of arm means {pr['spearman_arms']:.2f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=INK)
        ax.set_xlabel("Predicted accuracy gain over frozen agent (points)")
    axs[0].set_ylabel("Observed accuracy gain (points)")
    from matplotlib.lines import Line2D
    shown = {arm.split("-")[0] for arm in d["prediction"]["by_arm"]} | {"compress"}
    h1 = [Line2D([], [], marker="o", ls="", ms=5.5, color=AGENT_COL[k], label=AGENT_LAB[k]) for k in AGENT_COL if k in shown]
    h2 = [Line2D([], [], marker=m, ls="", ms=5.5, color=INK2, label=lab) for _, lab, m in reversed(AGENT_COND)]
    h3 = [Line2D([], [], marker="o", ls="", ms=2.5, color="#c4c4c4", label="One plant")]
    fig.legend(handles=h1, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.11), columnspacing=1.2, handletextpad=0.3)
    fig.legend(handles=h2 + h3, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.22), columnspacing=1.2, handletextpad=0.3)
    fig.tight_layout()
    save(fig, "Figure_7")


def fig_time():
    """F6 recall precision over the episode stream (10 bins), generated plants and SDR."""
    rows = [r for r in json.load(open(D / "time_curves.json")) if r["pi"] is not None]
    agg = defaultdict(list)
    for r in rows:
        agg[(r["plant"].startswith("sdr:"), r["policy"], r["p"], r["bin"])].append(r["pi"])
    ser = [("fifo", "FIFO / compress", "#6a4ce2", "-", "x"), ("lru", "LRU", "#f47230", "-", "s"),
           ("support", "Support-weighted", "#00b894", "-", "^"),
           ("rcpost_ph0.2", "RC-posterior ($\\tau=\\infty$)", "#257de0", "--", "o"),
           ("rcpost_decay_ph0.2_tau1000", "CPD", "#257de0", "-", "o"),
           ("dsupport_lam0.999", "Decayed support", "#191919", "-", "h")]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5))
    for ax, (sdr, p, title) in zip(axs, [(False, 0.0, "Generated, clean"), (False, 0.4, "Generated, $p=0.4$"),
                                         (True, 0.0, "Reports, clean"), (True, 0.4, "Reports, $p=0.4$")]):
        x = [10 * b + 5 for b in range(10)]
        for pol, lab, col, ls, mk in ser:
            ax.plot(x, [st.mean(agg[(sdr, pol, p, b)]) for b in range(10)], color=col, ls=ls, marker=mk, ms=3,
                    lw=2.2 if lab in THICK else 1.3, mfc=col if ls == "-" else "white", label=lab,
                    zorder=3 if lab in THICK else 2)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("Position in stream (%)")
        ax.set_xticks([0, 50, 100])
    axs[0].set_ylabel("Recall precision $\\pi$")
    fig.subplots_adjust(wspace=0.45)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 1.2))
    save(fig, "Figure_6")


if __name__ == "__main__":
    if (D / "agent_stats.json").exists() and "--no-agent" not in __import__("sys").argv:
        fig_agent()
    if "--only-agent" in __import__("sys").argv:
        raise SystemExit
    fig_policies("grid_policies.json", "Figure_1", [0.0, 0.2, 0.4, 0.6], "Recall precision $\pi$")
    fig_policies("grid_sdr.json", "Figure_5", [0.0, 0.2, 0.4, 0.6], "Recall precision $\pi$")
    fig_budget()
    fig_law()
    fig_sensitivity()
    fig_time()
    print("figures written to", OUT)
