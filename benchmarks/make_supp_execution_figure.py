"""Supplementary figure: do plans made with and without the dependency schema run?

Ten executable workflows on tiny generated data, three replicates, three models
(bench_execution.py). Bars give the percentage of plans that (A) ran every step
to completion and (B) also produced outputs that pass the content checks.

  python make_supp_execution_figure.py
"""
from __future__ import annotations
import collections, csv, glob, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from harness import plot as P
from make_figure6 import effect
R = HERE / "results" / "rerun_2026-12"; OUT = R / "manuscript"; NAME = "Supplementary_Figure_11_execution"
PROV = {"openai": "#0072B2", "anthropic": "#E69F00", "google": "#009E73"}
ON, OFF = "#2563eb", "#dc2626"
METRICS = [("exec_success", "Every step ran to completion"), ("valid", "Ran to completion with valid outputs")]


def load(d: Path, arm: str) -> dict:
    fs = sorted(f for f in glob.glob(str(d / "execution" / "*" / arm / "results.jsonl")) if "backup" not in f)
    if not fs: return {}
    with open(fs[-1], encoding="utf-8") as fh: return {(r["input_id"], r["replicate"]): r for r in map(json.loads, fh)}


def main():
    dirs = sorted(Path(p) for p in glob.glob(str(R / "execution_full_*")) if Path(p).is_dir())
    models = [d.name[len("execution_full_"):] for d in dirs]; prov = {m: P._provider_from_model(m) for m in models}
    rng = np.random.default_rng(11); rows = []; A = {}
    for d, m in zip(dirs, models):
        A[m] = {arm: load(d, arm) for arm in ("dag_on", "dag_off")}
        for metric, _ in METRICS:
            e = effect(A[m]["dag_on"], A[m]["dag_off"], lambda r, k=metric: bool(r.get(k)), rng); rows.append(dict(model=m, metric=metric, **e))
    pooled_on = {(m, *k): v for m in models for k, v in A[m]["dag_on"].items()}; pooled_off = {(m, *k): v for m in models for k, v in A[m]["dag_off"].items()}
    # pool over models, clustering by prompt
    po = {(k[1], (k[0], k[2])): v for k, v in pooled_on.items()}; pf = {(k[1], (k[0], k[2])): v for k, v in pooled_off.items()}
    for metric, _ in METRICS:
        rows.append(dict(model="all models", metric=metric, **effect(po, pf, lambda r, k=metric: bool(r.get(k)), rng)))
    P._set_publication_style()
    labels = models + ["all models"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True, layout="constrained"); x = np.arange(len(labels)); w = 0.38
    for ax, (metric, title), tag in zip(axes, METRICS, "AB"):
        for xi, m in zip(x, labels):
            e = next(r for r in rows if r["model"] == m and r["metric"] == metric)
            for dx, k, c in ((-w / 2, "on", ON), (w / 2, "off", OFF)):
                ax.bar(xi + dx, e[k], w * 0.94, color=c, zorder=2); ax.plot([xi + dx] * 2, [e[k + "_lo"], e[k + "_hi"]], color="#111827", lw=1.0, zorder=3)
            top = max(e["on_hi"], e["off_hi"]) + 3; star = "***" if e["p"] < 0.001 else "**" if e["p"] < 0.01 else "*" if e["p"] < 0.05 else "n.s."
            ax.plot([xi - w / 2, xi - w / 2, xi + w / 2, xi + w / 2], [top, top + 1.5, top + 1.5, top], color="#374151", lw=0.8)
            ax.text(xi, top + 2.2, f"{e['delta']:+.1f}\n{star}", ha="center", va="bottom", fontsize=8, color="#6b7280" if e["p"] >= 0.05 else "#111827", linespacing=0.95)
        ax.set_ylim(0, 124); ax.set_yticks(range(0, 101, 20)); ax.yaxis.grid(True); ax.set_axisbelow(True)
        ax.set_xticks(x); ax.set_xticklabels([P._short_name(m) if m in prov else "All models" for m in labels], fontsize=9)
        for tl, m in zip(ax.get_xticklabels(), labels): tl.set_color(PROV[prov[m]] if m in prov else "#111827")
        ax.set_title(f"{tag}  {title}", loc="left", fontsize=10.5, pad=6)
        if ax is axes[0]: ax.set_ylabel("Plans (%)")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ON, label="Dependency schema on"), plt.Rectangle((0, 0), 1, 1, color=OFF, label="Dependency schema off"),
                        plt.Line2D([], [], ls="", label="Above each pair: change with the schema on (percentage points); n.s., not significant")],
               frameon=False, ncol=3, loc="outside lower center", fontsize=8.5)
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf", "svg"): fig.savefig(OUT / f"{NAME}.{ext}", dpi=300)
    with open(OUT / f"{NAME}__source.tsv", "w", newline="") as fh:
        wr = csv.writer(fh, delimiter="\t"); wr.writerow(["model", "metric", "n_pairs", "n_prompts", "on_pct", "off_pct", "delta_pp", "ci_low", "ci_high", "p_signflip"])
        for r in rows: wr.writerow([r["model"], r["metric"], r["n_pairs"], r["n_prompts"]] + [f"{r[k]:.1f}" for k in ("on", "off", "delta", "lo", "hi")] + [f"{r['p']:.4f}"])
    for r in rows: print(f"{r['model']:18} {r['metric']:14} pairs {r['n_pairs']:3d} on {r['on']:5.1f} off {r['off']:5.1f} delta {r['delta']:+5.1f} [{r['lo']:+5.1f},{r['hi']:+5.1f}] p={r['p']:.3f}")
    allr = {arm: [r for m in models for r in A[m][arm].values()] for arm in ("dag_on", "dag_off")}
    for arm, rs in allr.items():
        ok = [r for r in rs if r.get("exec_success")]
        print(arm, "n", len(rs), "ran", len(ok), "valid", sum(bool(r.get("valid")) for r in rs), "| median exec s (completed)", np.median([r["exec_seconds"] for r in ok]).round(2),
              "| median steps", np.median([r["n_steps"] for r in rs]), "| median parallel width", np.median([r["max_width"] for r in rs]), "| summed step s median", np.median([r["step_seconds_total"] for r in ok]).round(2),
              "| ran but invalid", sum(bool(r.get("exec_success")) and not r.get("valid") for r in rs), "| blocked cmds", sum(len(r.get("blocked") or []) for r in rs),
              "| served", collections.Counter(r.get("models_served") for r in rs).most_common(3), "| cost", round(sum(r.get("cost_usd") or 0 for r in rs), 2))
        print("   failures by prompt:", dict(collections.Counter(r["input_id"][5:] for r in rs if not r.get("valid"))))
        for r in [r for r in rs if not r.get("exec_success")][:6]: print("     ", r["model"], r["input_id"], "step", r.get("failed_step"), "::", (r.get("failed_stderr") or "").strip().splitlines()[-1][:150] if (r.get("failed_stderr") or "").strip() else "")
    # paired runtime on prompts where both arms completed
    d = [A[m]["dag_on"][k]["exec_seconds"] - A[m]["dag_off"][k]["exec_seconds"] for m in models for k in A[m]["dag_on"] if k in A[m]["dag_off"] and A[m]["dag_on"][k].get("exec_success") and A[m]["dag_off"][k].get("exec_success")]
    print("paired runtime difference on - off (s): median", round(float(np.median(d)), 2), "n", len(d))


if __name__ == "__main__":
    main()
