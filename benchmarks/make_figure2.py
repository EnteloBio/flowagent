"""Figure 2 as one six-panel figure (A-F) from the December 2026 agent rerun.

  python make_figure2.py [--rubric revised|prespecified]
"""
from __future__ import annotations
import argparse, math, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from harness import plot as P
R = HERE / "results" / "rerun_2026-12"
AGENTS = [("flowagent", "FlowAgent", "#0f766e"), ("claude_code", "Claude Code", "#1e40af"), ("autoba", "AutoBA", "#f97316"),
          ("biomaster", "BioMaster", "#a855f7"), ("biomni", "Biomni", "#be123c")]
RAW = [("raw_claude-fable-5-2", "Bare Fable 5.2"), ("raw_gpt-5.4", "Bare gpt-5.4"), ("raw_gpt-5.4-mini", "Bare gpt-5.4-mini")]
BACKBONE = {"flowagent": "gpt-5.4", "autoba": "gpt-5.4", "biomaster": "gpt-5.4", "biomni": "gpt-5.4", "claude_code": "Fable 5.2"}
GREY = "#6b7280"

def wilson(k, n, z=1.96):
    if n == 0: return 0, 0, 0
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0, c - h), min(1, c + h)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rubric", default="revised"); a = ap.parse_args()
    df = pd.read_csv(R / f"fig2_input_{a.rubric}/competitors/2026-12-06T00-00-00/metrics.csv", low_memory=False)
    df["ok"] = df["overall_pass"].astype(str).str.lower().eq("true"); df["crash"] = df["error"].notna() & df["error"].astype(str).ne("")
    g = df.groupby("competitor"); n = g.size(); k = g["ok"].sum(); tools = g["tools_present_fraction"].mean(); crash = g["crash"].sum()
    cps = g["cost_usd"].sum() / k.clip(lower=1)
    P._set_publication_style(); fig, ax = plt.subplots(2, 3, figsize=(12.5, 7.6)); fig.subplots_adjust(hspace=0.62, wspace=0.42, left=0.07, right=0.98, top=0.93, bottom=0.09)
    ids = [x[0] for x in AGENTS]; names = [x[1] for x in AGENTS]; cols = [x[2] for x in AGENTS]; x = np.arange(len(ids))
    # A
    w = [wilson(int(k[i]), int(n[i])) for i in ids]; mu = np.array([v[0] for v in w]) * 100
    ax[0, 0].bar(x, mu, 0.68, color=cols, yerr=[mu - np.array([v[1] for v in w]) * 100, np.array([v[2] for v in w]) * 100 - mu], error_kw=dict(lw=0.9, capsize=2.5, ecolor="#111827"))
    for xi, i, m in zip(x, ids, mu): ax[0, 0].text(xi, 104, f"{m:.0f}%\n({int(k[i])}/{int(n[i])})", ha="center", va="bottom", fontsize=7.5)
    ax[0, 0].set_ylabel("Plans passing the rubric (%)"); ax[0, 0].set_title("A  Plan correctness", loc="left")
    # B
    tv = np.array([tools[i] for i in ids]) * 100; ax[0, 1].bar(x, tv, 0.68, color=cols)
    for xi, m in zip(x, tv): ax[0, 1].text(xi, m + 2, f"{m:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax[0, 1].set_ylabel("Required tools present (%)"); ax[0, 1].set_title("B  Tool-completeness", loc="left")
    # C
    p_ = np.array([k[i] for i in ids]); c_ = np.array([crash[i] for i in ids]); f_ = np.array([n[i] for i in ids]) - p_ - c_
    ax[0, 2].bar(x, p_, 0.68, color="#15803d", label="Pass"); ax[0, 2].bar(x, f_, 0.68, bottom=p_, color="#eab308", label="Plan failed rubric"); ax[0, 2].bar(x, c_, 0.68, bottom=p_ + f_, color="#b91c1c", label="Crash before plan")
    for xi, a_, b_ in zip(x, p_, f_):
        ax[0, 2].text(xi, a_ / 2, str(int(a_)), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        if b_: ax[0, 2].text(xi, a_ + b_ / 2, str(int(b_)), ha="center", va="center", fontsize=8, fontweight="bold")
    ax[0, 2].set_ylabel("Plans (of 30)"); ax[0, 2].set_ylim(0, 30); ax[0, 2].set_title("C  Outcome of each call", loc="left")
    ax[0, 2].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=7.5, handlelength=1.1, columnspacing=1.0)
    for j in range(3):
        ax[0, j].set_xticks(x); ax[0, j].set_xticklabels(names, rotation=25, ha="right")
        if j < 2: ax[0, j].set_ylim(0, 122); ax[0, j].set_yticks(range(0, 101, 25)); ax[0, j].yaxis.grid(True); ax[0, j].set_axisbelow(True)
    # D-F: agents + bare models, labelled with backbone
    rows = [(i, f"{nm} ({BACKBONE[i]})", c) for i, nm, c in AGENTS] + [(i, nm, GREY) for i, nm in RAW]
    rows = sorted(rows, key=lambda r: (k[r[0]] / n[r[0]], tools[r[0]])); y = np.arange(len(rows)); labs = [r[1] for r in rows]; rc = [r[2] for r in rows]
    w = [wilson(int(k[r[0]]), int(n[r[0]])) for r in rows]; mu = np.array([v[0] for v in w]) * 100
    ax[1, 0].barh(y, mu, 0.68, color=rc, xerr=[mu - np.array([v[1] for v in w]) * 100, np.array([v[2] for v in w]) * 100 - mu], error_kw=dict(lw=0.9, capsize=2.2, ecolor="#111827"))
    for yi, m in zip(y, mu): ax[1, 0].text(104, yi, f"{m:.0f}%", va="center", fontsize=7.5)
    ax[1, 0].set_xlim(0, 118); ax[1, 0].set_xlabel("Plans passing the rubric (%, 95% Wilson CI)"); ax[1, 0].set_title("D  Plan correctness, with bare models", loc="left")
    tv = np.array([tools[r[0]] for r in rows]) * 100; ax[1, 1].barh(y, tv, 0.68, color=rc)
    for yi, m in zip(y, tv): ax[1, 1].text(m + 1.5, yi, f"{m:.0f}%", va="center", fontsize=7.5)
    ax[1, 1].set_xlim(0, 118); ax[1, 1].set_xlabel("Expected tools present (%)"); ax[1, 1].set_title("E  Tool recovery", loc="left")
    rel = np.array([cps[r[0]] for r in rows]) / min(cps[r[0]] for r in rows); o = np.argsort(rel); yy = np.arange(len(rows))
    ax[1, 2].barh(yy, rel[o], 0.68, color=[rc[i] for i in o])
    for yi, m in zip(yy, rel[o]): ax[1, 2].text(m * 1.12, yi, f"{m:.1f}x" if m < 100 else f"{m:.0f}x", va="center", fontsize=7.5)
    ax[1, 2].set_xscale("log"); ax[1, 2].set_xlim(0.8, rel.max() * 3.2); ax[1, 2].set_yticks(yy); ax[1, 2].set_yticklabels([labs[i] for i in o])
    ax[1, 2].set_xlabel("Cost per passing plan (x cheapest, log scale)"); ax[1, 2].set_title("F  Relative cost", loc="left")
    for j in range(2): ax[1, j].set_yticks(y); ax[1, j].set_yticklabels(labs); ax[1, j].xaxis.grid(True); ax[1, j].set_axisbelow(True)
    ax[1, 2].xaxis.grid(True); ax[1, 2].set_axisbelow(True)
    out = R / "manuscript" / ("Figure_2" if a.rubric == "revised" else "Figure_2_prespecified_rubric")
    for ext in ("png", "pdf", "svg"): fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
    pd.DataFrame({"plans": n, "passed": k, "pass_pct": (100 * k / n).round(1), "tools_pct": (100 * tools).round(1), "crashes": crash, "cost_per_pass_usd": cps.round(4)}).to_csv(f"{out}__source.tsv", sep="\t")
    print("wrote", out)

if __name__ == "__main__":
    main()
