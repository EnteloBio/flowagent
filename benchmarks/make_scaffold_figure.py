"""Figure: scaffold routing and benchmark design set measured tool-inference
performance. Reads the December 2026 corrected planning data and the routing
comparison; writes figure + source tables. No API calls.

  python make_scaffold_figure.py [--out results/rerun_2026-12/figures_input/figures]
"""
from __future__ import annotations
import argparse, collections, glob, json, sys
from pathlib import Path
import numpy as np, yaml
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from harness.metrics import score_plan
from harness import plot as P

R = HERE / "results" / "rerun_2026-12"
EXCLUDE = {"inf_rnaseq_geo_full"}          # planned by fixed code; no model involved
MODELS = ["gpt-6.1-terra", "gpt-6-luna", "claude-sonnet-5-5", "claude-haiku-5-5", "gemini-4-hydrogen", "gemini-3.8-flash"]
ARMS = [("strict", "Mandatory recipe", "#b91c1c"), ("advisory", "Advisory recipe", "#f59e0b"),
        ("open", "No recipe", "#15803d"), ("raw", "Bare model", "#9ca3af")]
PROV = {"openai": "#0072B2", "anthropic": "#E69F00", "google": "#009E73"}

def load():
    with open(HERE / "corpus/prompts.yaml", encoding="utf-8") as fh: base = {p["id"]: p for p in yaml.safe_load(fh)["prompts"]}
    with open(HERE / "corpus/prompts_revised.yaml", encoding="utf-8") as fh: rev = {p["id"]: p for p in yaml.safe_load(fh)["prompts"]}
    inf = [k for k, v in base.items() if v.get("tier") == "inference"]
    cells = collections.defaultdict(list)       # (arm, model, prompt) -> [(pass_orig, pass_rev)]
    def add(arm, model, r):
        pid = r["input_id"]
        if pid not in inf or r.get("error") and arm != "raw" and pid in EXCLUDE: return
        if pid in EXCLUDE: return
        plan = r.get("plan") if isinstance(r.get("plan"), dict) else {"workflow_type": "", "steps": []}
        ok = lambda rub: (not r.get("error")) and bool(score_plan(plan, rub[pid])["overall_pass"])
        cells[(arm, model, pid)].append((ok(base), ok(rev)))
    for f in glob.glob(str(R / "routing_*/tool_hint_ablation/*/*/results.jsonl")):
        arm = {"hint_strict": "strict", "template_advisory": "advisory"}.get(f.split("/")[-2])
        if arm:
            with open(f, encoding="utf-8") as fh:
                for l in fh:
                    r = json.loads(l); add(arm, r["model"], r)
    with open(R / "figures_input/planning/2026-12-06T00-00-00/results.json", encoding="utf-8") as fh: allrows = json.load(fh)
    for r in allrows:
        if r["model"] in MODELS: add("open", r["model"], r)
    for f in glob.glob(str(R / "routing_raw_*/competitors/*/results.json")):
        with open(f, encoding="utf-8") as fh: raw_rows = json.load(fh)
        for r in raw_rows: add("raw", r["competitor"].replace("raw_", ""), r)
    return base, rev, inf, cells, allrows

def per_prompt(cells, arm, model, k):
    return {pid: float(np.mean([x[k] for x in v])) for (a, m, pid), v in cells.items() if a == arm and m == model}

def boot(v, rng, n=10000):
    v = np.asarray(v); b = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

def paired(a, b, rng, n=20000):
    ps = sorted(set(a) & set(b)); d = np.array([a[p] - b[p] for p in ps])
    m, lo, hi = boot(d, rng, n)
    perm = (d * rng.choice([-1, 1], (n, len(d)))).mean(1)
    return m, lo, hi, float((np.sum(np.abs(perm) >= abs(d.mean()) - 1e-12) + 1) / (n + 1)), len(ps)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(R / "figures_input/figures")); ap.add_argument("--rescore", action="store_true"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import pickle
    cache = R / "figures_input" / "scaffold_figure_cache.pkl"
    if cache.exists() and not a.rescore:
        with open(cache, "rb") as fh: base, rev, inf, cells, allrows, both_cached = pickle.load(fh)
    else:
        base, rev, inf, cells, allrows = load(); both_cached = None
    rng = np.random.default_rng(2026)
    P._set_publication_style()
    lines = []; stats = {}
    for k, lab in ((0, "pre-specified rubric"), (1, "revised rubric")):
        lines.append(f"== {lab} (24 prompts; GEO-accession prompt excluded)")
        lines.append(f"{'model':20}" + "".join(f"{n:>26}" for _, n, _ in ARMS) + f"{'no recipe - mandatory':>34}{'mandatory - bare':>30}")
        for m in MODELS:
            row = f"{m:20}"; pp = {arm: per_prompt(cells, arm, m, k) for arm, _, _ in ARMS}
            for arm, _, _ in ARMS:
                mu, lo, hi = boot(list(pp[arm].values()), rng); stats[(k, m, arm)] = (mu, lo, hi)
                nplans = sum(len(v) for (a_, m_, _), v in cells.items() if a_ == arm and m_ == m)
                row += f"{100*mu:>10.1f} [{100*lo:.0f}-{100*hi:.0f}] n={nplans:<3}"
            d1 = paired(pp["open"], pp["strict"], rng); d2 = paired(pp["strict"], pp["raw"], rng)
            stats[(k, m, "d_open_strict")] = d1; stats[(k, m, "d_strict_raw")] = d2
            row += f"{100*d1[0]:>+9.1f} [{100*d1[1]:+.0f},{100*d1[2]:+.0f}] p={d1[3]:.3f}{100*d2[0]:>+9.1f} [{100*d2[1]:+.0f},{100*d2[2]:+.0f}] p={d2[3]:.3f}"
            lines.append(row)
        # pooled: average the six models within each prompt, then cluster on prompts
        pooled = {arm: {} for arm, _, _ in ARMS}
        for arm, _, _ in ARMS:
            for pid in inf:
                vals = [per_prompt(cells, arm, m, k).get(pid) for m in MODELS]; vals = [v for v in vals if v is not None]
                if vals: pooled[arm][pid] = float(np.mean(vals))
            stats[(k, "ALL", arm)] = boot(list(pooled[arm].values()), rng)
        row = f"{'ALL SIX':20}" + "".join(f"{100*stats[(k,'ALL',arm)][0]:>10.1f} [{100*stats[(k,'ALL',arm)][1]:.0f}-{100*stats[(k,'ALL',arm)][2]:.0f}]      " for arm, _, _ in ARMS)
        for x, y, key in (("open", "strict", "d_open_strict"), ("strict", "raw", "d_strict_raw"), ("open", "raw", "d_open_raw"), ("open", "advisory", "d_open_adv")):
            d = paired(pooled[x], pooled[y], rng); stats[(k, "ALL", key)] = d
            row += f"\n    {x} - {y}: {100*d[0]:+.1f} pts, 95% CI [{100*d[1]:+.1f}, {100*d[2]:+.1f}], p={d[3]:.4f}, prompts={d[4]}"
        lines.append(row)
        npos = sum(stats[(k, m, "d_open_strict")][0] > 0 for m in MODELS)
        lines.append(f"    models where no recipe > mandatory: {npos}/6")
    # ---- panel C data: every model, pre-specified vs revised (all 25 inference prompts)
    changed = {k_ for k_ in base if base[k_] != rev[k_]}; pm = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in (allrows if both_cached is None else []):
        if r["input_id"] not in inf: continue
        o = bool(r["overall_pass"]); plan = r.get("plan") if isinstance(r.get("plan"), dict) else {"steps": []}
        n_ = o if r["input_id"] not in changed else ((not r.get("error")) and bool(score_plan(plan, rev[r["input_id"]])["overall_pass"]))
        pm[r["model"]][r["input_id"]].append((o, n_))
    both = both_cached or {m: (100*np.mean([np.mean([x[0] for x in v]) for v in d.values()]), 100*np.mean([np.mean([x[1] for x in v]) for v in d.values()])) for m, d in pm.items()}
    if both_cached is None:
        with open(cache, "wb") as fh: pickle.dump((base, rev, inf, dict(cells), [], both), fh)
    # ---- figure
    fig = plt.figure(figsize=(12.0, 7.6))
    left = [fig.add_axes([0.065, 0.585, 0.50, 0.30]), fig.add_axes([0.065, 0.135, 0.50, 0.30])]
    for row_i, (k, lab) in enumerate(((1, "revised rubric"), (0, "pre-specified rubric"))):
        ax = left[row_i]; w = 0.19
        for j, (arm, name, col) in enumerate(ARMS):
            xs = np.arange(len(MODELS)) + (j - 1.5) * w
            mu = np.array([stats[(k, m, arm)][0] for m in MODELS]) * 100
            lo = np.array([stats[(k, m, arm)][1] for m in MODELS]) * 100; hi = np.array([stats[(k, m, arm)][2] for m in MODELS]) * 100
            ax.bar(xs, mu, w * 0.92, color=col, label=name, yerr=[mu - lo, hi - mu], error_kw=dict(lw=0.8, capsize=1.8, ecolor="#111827"))
        ax.set_xticks(np.arange(len(MODELS))); ax.set_xticklabels([P._short_name(m) for m in MODELS])
        for t, m in zip(ax.get_xticklabels(), MODELS): t.set_color(PROV[P._provider_from_model(m)])
        ax.set_ylim(0, 105); ax.set_yticks(range(0, 101, 25)); ax.set_ylabel("Tool-inference pass rate (%)"); ax.yaxis.grid(True); ax.set_axisbelow(True)
        ax.set_title(f"{'ab'[row_i]}  Routing mode, {lab}", loc="left", pad=8)
    left[0].legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.13), handlelength=1.2, columnspacing=1.4, borderaxespad=0)
    ax = fig.add_axes([0.715, 0.135, 0.265, 0.75]); order = sorted(both, key=lambda m: (both[m][1], both[m][0]))
    for i, m in enumerate(order):
        o, n_ = both[m]; c = PROV[P._provider_from_model(m)]
        ax.plot([o, n_], [i, i], color=c, lw=1.6, alpha=0.55, zorder=1)
        ax.scatter([o], [i], s=24, facecolor="white", edgecolor=c, lw=1.3, zorder=2); ax.scatter([n_], [i], s=28, color=c, zorder=3)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([P._short_name(m) for m in order]); ax.set_ylim(-0.7, len(order) - 0.3)
    for t, m in zip(ax.get_yticklabels(), order): t.set_color(PROV[P._provider_from_model(m)])
    ax.set_xlim(50, 102); ax.set_xlabel("Tool-inference pass rate (%)"); ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.set_title("c  Effect of the rubric, 23 models", loc="left", pad=8)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec="#374151", label="Pre-specified rubric"), Line2D([], [], marker="o", ls="", color="#374151", label="Revised rubric")]
    h += [Line2D([], [], color=c, lw=3, label=n) for n, c in (("OpenAI", PROV["openai"]), ("Anthropic", PROV["anthropic"]), ("Google", PROV["google"]))]
    fig.legend(handles=h, frameon=False, loc="lower left", bbox_to_anchor=(0.60, 0.005), ncol=5, fontsize=7.5, handlelength=1.4, columnspacing=1.2)
    for ext in ("png", "pdf", "svg"): fig.savefig(out / f"scaffold_benchmark_effects.{ext}", dpi=300, bbox_inches="tight")
    (out / "scaffold_benchmark_effects__stats.txt").write_text("\n".join(lines) + "\n")
    with open(out / "scaffold_benchmark_effects__rubric_by_model.tsv", "w") as f:
        f.write("model\tprespecified_pct\trevised_pct\n"); [f.write(f"{m}\t{both[m][0]:.1f}\t{both[m][1]:.1f}\n") for m in reversed(order)]
    print("\n".join(lines))

if __name__ == "__main__":
    main()
