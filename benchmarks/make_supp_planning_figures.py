"""Supplementary Figures 2-6: latency, consistency, round-trips and cost of planning.

All five are drawn from the corrected 23-model planning run (4,554 plans),
with pass/fail taken from the revised rubric.

  python make_supp_planning_figures.py
"""
from __future__ import annotations
import collections, csv, json, pickle, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from harness import plot as P
R = HERE / "results" / "rerun_2026-12"; OUT = R / "manuscript"
PROV = {"openai": "#0072B2", "anthropic": "#E69F00", "google": "#009E73"}
PNAME = {"openai": "OpenAI", "anthropic": "Anthropic", "google": "Google"}


def save(fig, name):
    for ext in ("png", "pdf", "svg"): fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def legend(fig_or_ax, **kw):
    h = [plt.Line2D([], [], marker="o", ls="", color=c, label=PNAME[p]) for p, c in PROV.items()]
    fig_or_ax.legend(handles=h, frameon=False, **kw)


def main():
    with open(R / "figures_input/planning/2026-12-06T00-00-00/results.json", encoding="utf-8") as fh: raw = json.load(fh)
    with open(R / "figures_input/figure4_cache.pkl", "rb") as fh: cache = pickle.load(fh)
    scored = next(x for x in cache if isinstance(x, list))
    p1 = {(r["model"], r["prompt"], r["rep"]): bool(r["p1"]) for r in scored}
    by = collections.defaultdict(list)
    for r in raw:
        r["pass"] = p1[(r["model"], r["input_id"], r["replicate"])]; by[r["model"]].append(r)
    models = sorted(by); prov = {m: P._provider_from_model(m) for m in models}; name = {m: P._short_name(m) for m in models}
    S = {}
    for m in models:
        rs = by[m]; called = [r for r in rs if r["llm_calls"]]     # GEO-template plans make no LLM call
        wall = np.array([r["wall_seconds"] for r in called]); calls = np.array([r["llm_calls"] for r in called]); cost = sum(r["cost_usd"] or 0 for r in rs)
        per = collections.defaultdict(list)
        for r in rs: per[r["input_id"]].append(r["pass"])
        S[m] = dict(n=len(rs), passed=sum(r["pass"] for r in rs), pass_pct=100 * np.mean([r["pass"] for r in rs]),
                    wall_med=np.median(wall), wall_q1=np.percentile(wall, 25), wall_q3=np.percentile(wall, 75),
                    calls_mean=calls.mean(), calls_sd=calls.std(ddof=1), cost=cost,
                    consistent=100 * np.mean([len(set(v)) == 1 for v in per.values()]),
                    cost100=100 * cost / len(rs), cost_success=cost / max(sum(r["pass"] for r in rs), 1))
    cheapest = min(models, key=lambda m: S[m]["cost100"])
    for m in models:
        S[m]["rel100"] = S[m]["cost100"] / S[cheapest]["cost100"]; S[m]["rel_success"] = S[m]["cost_success"] / S[cheapest]["cost_success"]
    P._set_publication_style(); OUT.mkdir(exist_ok=True)

    def scatter(ax, ring=False):
        for m in models:
            ax.scatter(S[m]["wall_med"], S[m]["pass_pct"], s=46, color=PROV[prov[m]], zorder=3, edgecolors="white", linewidths=0.6)
        ax.set_xscale("log"); ax.set_ylim(min(S[m]["pass_pct"] for m in models) - 1.5, 101.8); ax.figure.canvas.draw()
        placed = []; rend = ax.figure.canvas.get_renderer()
        # label positions tried in turn: close to the point first, then further out on a leader line
        cands = []
        for r in (6, 11, 18, 27, 38, 52, 68):
            for deg in (20, -20, 160, 200, 90, 270, 55, -55, 125, 235, 0, 180):
                dx, dy = r * np.cos(np.radians(deg)), r * np.sin(np.radians(deg))
                cands.append((round(dx, 1), round(dy, 1), "left" if dx > 1 else "right" if dx < -1 else "center", "bottom" if dy > 1 else "top" if dy < -1 else "center"))
        pts = [ax.transData.transform((S[m]["wall_med"], S[m]["pass_pct"])) for m in models]
        for m in sorted(models, key=lambda m: (-S[m]["pass_pct"], S[m]["wall_med"])):
            for dx, dy, ha, va in cands:
                t = ax.annotate(name[m], (S[m]["wall_med"], S[m]["pass_pct"]), xytext=(dx, dy), textcoords="offset points", fontsize=6.6, color="#374151", ha=ha, va=va,
                                arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.5, shrinkA=0, shrinkB=3) if abs(dx) + abs(dy) > 12 else None)
                bb = t.get_window_extent(rend).expanded(1.03, 1.15)
                if not any(bb.overlaps(o) for o in placed) and not any(bb.contains(*q) for q in pts) and ax.bbox.contains(bb.x0, bb.y0) and ax.bbox.contains(bb.x1, bb.y1):
                    placed.append(bb); break
                t.remove()
            else:
                ax.annotate(name[m], (S[m]["wall_med"], S[m]["pass_pct"]), xytext=(5, 3), textcoords="offset points", fontsize=6.6, color="#374151")
        if ring:
            for p in PROV:
                f = min((m for m in models if prov[m] == p), key=lambda m: S[m]["wall_med"])
                ax.scatter(S[f]["wall_med"], S[f]["pass_pct"], s=170, facecolors="none", edgecolors=PROV[p], linewidths=1.4, zorder=2)
        ax.set_xscale("log"); ax.set_xlabel("Median wall-clock time per plan (s, log scale)"); ax.set_ylabel("Plans passing, revised rubric (%)")
        ax.grid(True, which="major"); ax.set_axisbelow(True)

    def hbar(ax, key, order, xlabel, err=None, fmt="{:.0f}", log=False):
        y = np.arange(len(order))
        ax.barh(y, [S[m][key] for m in order], color=[PROV[prov[m]] for m in order], height=0.72, zorder=2)
        if err: ax.errorbar([S[m][key] for m in order], y, xerr=err(order), fmt="none", ecolor="#111827", elinewidth=0.9, capsize=2, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels([name[m] for m in order], fontsize=8); ax.invert_yaxis()
        for tl, m in zip(ax.get_yticklabels(), order): tl.set_color(PROV[prov[m]])
        if log: ax.set_xscale("log")
        ax.set_xlabel(xlabel); ax.xaxis.grid(True); ax.set_axisbelow(True)
        if fmt:
            hi = (lambda m: S[m][key]) if not err else (lambda m: S[m].get("wall_q3", 0) if key == "wall_med" else S[m][key] + S[m].get("calls_sd", 0))
            for yi, m in zip(y, order): ax.annotate(fmt.format(S[m][key]), (hi(m), yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7, color="#374151")

    # S2 pass vs latency
    fig, ax = plt.subplots(figsize=(7.6, 5.2), layout="constrained"); scatter(ax); legend(ax, loc="lower right", fontsize=8.5); save(fig, "Supplementary_Figure_2_accuracy_vs_latency")
    # S3 replicate consistency
    order = sorted(models, key=lambda m: -S[m]["consistent"])
    fig, ax = plt.subplots(figsize=(7.2, 6.6), layout="constrained"); hbar(ax, "consistent", order, "Prompts with identical outcome in all three replicates (%)", fmt="{:.0f}")
    ax.set_xlim(0, 108); legend(fig, loc="outside lower center", ncol=3, fontsize=8.5); save(fig, "Supplementary_Figure_3_replicate_consistency")
    # S4 latency
    order = sorted(models, key=lambda m: -S[m]["wall_med"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 6.4), layout="constrained")
    hbar(a, "wall_med", order, "Median wall-clock time per plan (s); bars, interquartile range", fmt="{:.0f}",
         err=lambda o: np.array([[S[m]["wall_med"] - S[m]["wall_q1"] for m in o], [S[m]["wall_q3"] - S[m]["wall_med"] for m in o]]))
    a.set_title("a", loc="left", fontweight="bold"); scatter(b, ring=True); b.set_title("b", loc="left", fontweight="bold"); legend(b, loc="lower right", fontsize=8.5)
    save(fig, "Supplementary_Figure_4_latency")
    # S5 round-trips
    order = sorted(models, key=lambda m: -S[m]["calls_mean"])
    fig, ax = plt.subplots(figsize=(7.2, 6.6), layout="constrained")
    hbar(ax, "calls_mean", order, "LLM calls per plan (mean ± 1 s.d.)", fmt="{:.1f}", err=lambda o: np.array([S[m]["calls_sd"] for m in o]))
    legend(ax, loc="lower right", fontsize=8.5); save(fig, "Supplementary_Figure_5_llm_calls")
    # S6 cost
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 6.4), layout="constrained")
    hbar(a, "rel100", sorted(models, key=lambda m: -S[m]["rel100"]), f"Cost per 100 plans relative to {name[cheapest]} (log scale)", fmt="{:.0f}×", log=True)
    hbar(b, "rel_success", sorted(models, key=lambda m: -S[m]["rel_success"]), f"Cost per passing plan relative to {name[cheapest]} (log scale)", fmt="{:.0f}×", log=True)
    a.set_title("a", loc="left", fontweight="bold"); b.set_title("b", loc="left", fontweight="bold"); legend(b, loc="lower right", fontsize=8.5)
    save(fig, "Supplementary_Figure_6_relative_cost")

    cols = ["n", "passed", "pass_pct", "consistent", "wall_med", "wall_q1", "wall_q3", "calls_mean", "calls_sd", "cost", "cost100", "cost_success", "rel100", "rel_success"]
    with open(OUT / "Supplementary_Figures_2-6__source.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t"); w.writerow(["model", "provider"] + cols)
        for m in models: w.writerow([m, prov[m]] + [f"{S[m][c]:.4g}" if isinstance(S[m][c], float) else S[m][c] for c in cols])
    rng = lambda k: (min(models, key=lambda m: S[m][k]), max(models, key=lambda m: S[m][k]))
    for k in ("pass_pct", "consistent", "wall_med", "calls_mean", "rel100", "rel_success"):
        lo, hi = rng(k); print(f"{k:12} min {S[lo][k]:.4g} ({name[lo]})  max {S[hi][k]:.4g} ({name[hi]})  median {np.median([S[m][k] for m in models]):.4g}")
    for p in PROV:
        ms = [m for m in models if prov[m] == p]; print(f"{p:10} calls {np.mean([S[m]['calls_mean'] for m in ms]):.2f}  wall median {np.median([S[m]['wall_med'] for m in ms]):.0f}s  consistency {np.mean([S[m]['consistent'] for m in ms]):.1f}")
    from scipy.stats import spearmanr
    print("rho pass vs wall", spearmanr([S[m]["pass_pct"] for m in models], [S[m]["wall_med"] for m in models]))
    print("top cost", [(name[m], round(S[m]["rel100"])) for m in sorted(models, key=lambda m: -S[m]["rel100"])[:3]], "cheapest", name[cheapest], "total $", round(sum(S[m]["cost"] for m in models), 2))


if __name__ == "__main__":
    main()
