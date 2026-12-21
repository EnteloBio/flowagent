"""Figure 4 as one five-panel figure (A-E) from the corrected December 2026
planning data, scored with the revised rubric (pre-specified shown alongside).

  python make_figure4.py [--rescore]
"""
from __future__ import annotations
import argparse, collections, json, pickle, sys
from pathlib import Path
import numpy as np, yaml
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from harness.metrics import score_plan
from harness import plot as P
R = HERE / "results" / "rerun_2026-12"
PROV = {"openai": "#0072B2", "anthropic": "#E69F00", "google": "#009E73"}
TIERS = [("std", "Standard explicit-tool", "#111827"), ("hard", "Hard explicit-tool", "#b91c1c"), ("inf", "Tool inference", "#1d4ed8")]

def score_all():
    with open(HERE / "corpus/prompts.yaml", encoding="utf-8") as fh: base = {p["id"]: p for p in yaml.safe_load(fh)["prompts"]}
    with open(HERE / "corpus/prompts_revised.yaml", encoding="utf-8") as fh: rev = {p["id"]: p for p in yaml.safe_load(fh)["prompts"]}
    with open(R / "figures_input/planning/2026-12-06T00-00-00/results.json", encoding="utf-8") as fh: rows = json.load(fh)
    out = []
    for r in rows:
        plan = r.get("plan") if isinstance(r.get("plan"), dict) else {"workflow_type": "", "steps": []}
        p1 = (not r.get("error")) and bool(score_plan(plan, rev[r["input_id"]])["overall_pass"])
        out.append(dict(model=r["model"], prompt=r["input_id"], rep=r["replicate"], p0=bool(r["overall_pass"]), p1=p1, cost=r.get("cost_usd") or 0.0))
    tier = {k: ("inf" if v.get("tier") == "inference" else "hard" if k.startswith("hard_") else "std") for k, v in base.items()}
    return out, tier

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rescore", action="store_true"); ap.add_argument("--rubric", default="revised", choices=["revised", "prespecified"]); a = ap.parse_args(); K = 1 if a.rubric == "revised" else 0; RNAME = "revised rubric" if K else "pre-specified rubric"
    cache = R / "figures_input" / "figure4_cache.pkl"
    if cache.exists() and not a.rescore:
        with open(cache, "rb") as fh: rows, tier = pickle.load(fh)
    else:
        rows, tier = score_all()
        with open(cache, "wb") as fh: pickle.dump((rows, tier), fh)
    rng = np.random.default_rng(4); P._set_publication_style()
    models = sorted({r["model"] for r in rows}); prompts = sorted({r["prompt"] for r in rows})
    cell = collections.defaultdict(list)
    for r in rows: cell[(r["model"], r["prompt"])].append((r["p0"], r["p1"]))
    def rate(m, t, k):
        v = np.array([np.mean([x[k] for x in cell[(m, p)]]) for p in prompts if tier[p] == t])
        b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
        return 100 * v.mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)
    S = {(m, t, k): rate(m, t, k) for m in models for t, _, _ in TIERS for k in (0, 1)}
    prov = {m: P._provider_from_model(m) for m in models}
    order = sorted(models, key=lambda m: (["openai", "anthropic", "google"].index(prov[m]), -S[(m, "inf", K)][0], -S[(m, "hard", K)][0]))
    cost = {m: np.mean([r["cost"] for r in rows if r["model"] == m]) for m in models}; cmin = min(cost.values())
    fig = plt.figure(figsize=(15.5, 17.0))
    # ---- A heatmap (revised rubric)
    axA = fig.add_axes([0.175, 0.395, 0.50, 0.575]); rows_p = []
    for t, _, _ in [TIERS[0], TIERS[2], TIERS[1]]:
        ps = [p for p in prompts if tier[p] == t]; ps.sort(key=lambda p: -np.mean([np.mean([x[K] for x in cell[(m, p)]]) for m in models])); rows_p += ps
    M = np.array([[np.mean([x[K] for x in cell[(m, p)]]) for m in order] for p in rows_p])
    cmap = LinearSegmentedColormap.from_list("rg", ["#b91c1c", "#f59e0b", "#fde047", "#65a30d", "#15803d"])
    im = axA.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    axA.set_xticks(np.arange(-.5, len(order), 1), minor=True); axA.set_yticks(np.arange(-.5, len(rows_p), 1), minor=True)
    axA.grid(which="minor", color="white", lw=0.6); axA.tick_params(which="minor", length=0)
    axA.set_xticks(range(len(order))); axA.set_xticklabels([P._short_name(m) for m in order], rotation=40, ha="right")
    for tl, m in zip(axA.get_xticklabels(), order): tl.set_color(PROV[prov[m]])
    axA.set_yticks(range(len(rows_p))); axA.set_yticklabels([P._prompt_display_name(p) for p in rows_p], fontsize=6.6)
    tcol = {t: c for t, _, c in TIERS}
    for tl, p in zip(axA.get_yticklabels(), rows_p): tl.set_color(tcol[tier[p]])
    b = 0
    for t in ("std", "inf"):
        b += sum(tier[p] == t for p in rows_p); axA.axhline(b - .5, color="#111827", lw=1.2)
    for i in range(1, len(order)):
        if prov[order[i]] != prov[order[i - 1]]: axA.axvline(i - .5, color="#111827", lw=1.2)
    for s_ in axA.spines.values(): s_.set_visible(False)
    axA.set_title(f"A  Pass rate per prompt and model ({RNAME})", loc="left", pad=8)
    cax = fig.add_axes([0.685, 0.395, 0.010, 0.20]); cb = fig.colorbar(im, cax=cax); cb.set_ticks([0, .5, 1]); cb.set_ticklabels(["0%", "50%", "100%"]); cb.set_label("Pass rate", fontsize=8)
    fig.legend(handles=[Patch(color=c, label=n) for _, n, c in TIERS] + [Patch(color=PROV[k], label=n) for k, n in (("openai", "OpenAI"), ("anthropic", "Anthropic"), ("google", "Google"))],
               frameon=False, ncol=6, loc="lower left", bbox_to_anchor=(0.175, 0.335), fontsize=7.5, handlelength=1.0, columnspacing=1.2, title="Row label colour: tier.  Column label colour: provider.", title_fontsize=7.5, alignment="left")
    # ---- B cost
    axB = fig.add_axes([0.835, 0.395, 0.150, 0.575]); oc = sorted(models, key=lambda m: cost[m]); y = np.arange(len(oc)); rel = np.array([cost[m] / cmin for m in oc])
    axB.barh(y, rel, 0.7, color=[PROV[prov[m]] for m in oc])
    for yi, v in zip(y, rel): axB.text(v * 1.15, yi, f"{v:.0f}x" if v >= 10 else f"{v:.1f}x", va="center", fontsize=7)
    axB.set_xscale("log"); axB.set_xlim(0.8, rel.max() * 4); axB.set_yticks(y); axB.set_yticklabels([P._short_name(m) for m in oc], fontsize=7.5)
    for tl, m in zip(axB.get_yticklabels(), oc): tl.set_color(PROV[prov[m]])
    axB.set_xlabel("Mean cost per plan\n(x cheapest, log scale)"); axB.xaxis.grid(True); axB.set_axisbelow(True); axB.set_title("B  Relative cost", loc="left", pad=8)
    # ---- C-E pass rate by tier: revised (filled, with CI) and pre-specified (open)
    for j, (t, name, _) in enumerate(TIERS):
        ax = fig.add_axes([0.105 + j * 0.315, 0.035, 0.215, 0.265]); o = sorted(models, key=lambda m: (S[(m, t, K)][0], cost[m])); y = np.arange(len(o))
        for yi, m in zip(y, o):
            c = PROV[prov[m]]; a1 = S[(m, t, K)]
            ax.plot([a1[1], a1[2]], [yi, yi], color=c, lw=1.2, alpha=0.6, zorder=1); ax.scatter([a1[0]], [yi], s=24, color=c, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels([P._short_name(m) for m in o], fontsize=7.5)
        for tl, m in zip(ax.get_yticklabels(), o): tl.set_color(PROV[prov[m]])
        ax.set_xlim(35, 102); ax.set_ylim(-0.7, len(o) - 0.3); ax.xaxis.grid(True); ax.set_axisbelow(True); ax.set_xlabel("Pass rate (%), 95% interval (prompts resampled)")
        n = sum(tier[p] == t for p in prompts); ax.set_title(f"{'CDE'[j]}  {name} (n = {n} prompts)", loc="left", pad=8)
    out = R / "manuscript" / ("Figure_4" if K else "Supplementary_Figure_4_prespecified_rubric")
    for ext in ("png", "pdf", "svg"): fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
    with open(f"{out}__source.tsv", "w") as f:
        f.write("model\tprovider\tcost_rel\t" + "\t".join(f"{t}_{r}_{q}" for t, _, _ in TIERS for r in ("prespecified", "revised") for q in ("pct", "lo", "hi")) + "\n")
        for m in order: f.write(f"{m}\t{prov[m]}\t{cost[m]/cmin:.1f}\t" + "\t".join(f"{v:.1f}" for t, _, _ in TIERS for k in (0, 1) for v in S[(m, t, k)]) + "\n")
    for t, _, _ in TIERS: print(t, "revised range %.0f-%.0f | pre-specified %.0f-%.0f" % (min(S[(m, t, 1)][0] for m in models), max(S[(m, t, 1)][0] for m in models), min(S[(m, t, 0)][0] for m in models), max(S[(m, t, 0)][0] for m in models)))
    print("plans changed by revised rubric:", sum(r["p1"] and not r["p0"] for r in rows), "lost:", sum(r["p0"] and not r["p1"] for r in rows), "| cost max x%.0f" % (max(cost.values()) / cmin))

if __name__ == "__main__":
    main()
