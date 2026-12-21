"""Figure 6: paired ON/OFF ablation of five planning-stack components, three models.

For every component and model the same 66 prompts x 3 replicates were planned
with the component on and off. Effects are differences in pass rate (on - off),
with prompt-clustered bootstrap intervals and a paired sign-flip permutation
test over prompts. Plans are scored with the revised rubric; the pre-specified
rubric is rescored from the stored plans and written to the stats file.

  python make_figure6.py [--prefix ablation_full_]
"""
from __future__ import annotations
import argparse, collections, csv, glob, json, sys
from pathlib import Path
import numpy as np
import yaml
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from harness import plot as P
from harness.metrics import score_plan
R = HERE / "results" / "rerun_2026-12"
PROV = {"openai": "#0072B2", "anthropic": "#E69F00", "google": "#009E73"}
COMPONENTS = [("ablation", "dag_aware", "dag_blind", "Dependency (DAG) schema"),
              ("reflection", "reflect_on", "reflect_off", "Completeness reflection"),
              ("validator_ablation", "validator_on", "validator_off", "Command validator"),
              ("cove_ablation", "verifier_on", "verifier_off", "CoVe verifier"),
              ("tool_hint_ablation", "hint_on", "hint_off", "Tool hint")]
METRICS = [("overall_pass", "Rubric pass (revised)"), ("completeness_pass", "Structural completeness")]


def load_arm(model_dir: Path, sub: str, arm: str) -> dict:
    fs = sorted(glob.glob(str(model_dir / sub / "*" / arm / "results.jsonl")))
    if arm == "dag_blind":
        # The first schema-off runs left completeness reflection on, which cannot succeed without
        # edges and produced degenerate plans; the corrected rerun (reflection skipped) is used.
        model = model_dir.name.split("_", 2)[2]
        fixed = sorted(glob.glob(str(model_dir.parent / f"ablation_dagblind_fixed_{model}" / "ablation" / "*" / "dag_blind" / "results.jsonl")))
        fs = fixed or fs
    out = {}
    if fs:
        with open(fs[-1], encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line); out[(r["input_id"], r["replicate"])] = r
    return out


def effect(on: dict, off: dict, value, rng) -> dict | None:
    keys = sorted(set(on) & set(off))
    keys = [k for k in keys if not on[k].get("error") and not off[k].get("error")]
    if not keys: return None
    by = collections.defaultdict(list)
    for k in keys: by[k[0]].append((float(value(on[k])), float(value(off[k]))))
    a = np.array([np.mean([x for x, _ in v]) for v in by.values()]); b = np.array([np.mean([y for _, y in v]) for v in by.values()])
    d = a - b; n = len(d)
    boot = d[rng.integers(0, n, (10000, n))].mean(1)
    flips = (rng.integers(0, 2, (20000, n)) * 2 - 1) * d
    p = (np.sum(np.abs(flips.mean(1)) >= abs(d.mean()) - 1e-12) + 1) / 20001
    idx = rng.integers(0, n, (4000, n)); ab, bb = a[idx].mean(1), b[idx].mean(1)
    return dict(n_pairs=len(keys), n_prompts=n, on=100 * a.mean(), off=100 * b.mean(), delta=100 * d.mean(),
                on_lo=100 * np.percentile(ab, 2.5), on_hi=100 * np.percentile(ab, 97.5),
                off_lo=100 * np.percentile(bb, 2.5), off_hi=100 * np.percentile(bb, 97.5),
                lo=100 * np.percentile(boot, 2.5), hi=100 * np.percentile(boot, 97.5), p=p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prefix", default="ablation_full_")
    ap.add_argument("--dirs", default="", help="comma-separated run directories under results/rerun_2026-12 (overrides --prefix)")
    ap.add_argument("--components", default="", help="comma-separated component keys to show (default: all five)")
    ap.add_argument("--metrics", choices=["pass", "secondary"], default="pass", help="pass: rubric pass and completeness; secondary: coverage, hallucination, edge density, stage efficiency")
    ap.add_argument("--name", default="Figure_6"); args = ap.parse_args()
    global METRICS
    if args.metrics == "secondary":
        METRICS = [("tool_coverage", "Tool coverage (%)"), ("hallucination", "Hallucinated tools (%)"),
                   ("edge_density", "DAG edge density"), ("stage_efficiency", "Stage efficiency")]
    comps = [c for c in COMPONENTS if not args.components or c[0] in args.components.split(",")]
    with open(HERE / "corpus/prompts.yaml", encoding="utf-8") as fh: pre = {p["id"]: p for p in yaml.safe_load(fh)["prompts"]}
    if args.dirs:
        dirs = [R / d for d in args.dirs.split(",")]; models = [d.name.split("_", 2)[2] for d in dirs]
    else:
        dirs = sorted(Path(d) for d in glob.glob(str(R / (args.prefix + "*"))) if Path(d).is_dir())
        models = [d.name[len(args.prefix):] for d in dirs]; prov = {m: P._provider_from_model(m) for m in models}
    prov = {m: P._provider_from_model(m) for m in models}
    col = {m: PROV[prov[m]] for m in models}
    if len(set(prov.values())) == 1 and len(models) <= 3:      # one provider: shade by tier, light to dark
        col = dict(zip(models, ["#f2c14e", "#d98200", "#7a4a00"]))
    rng = np.random.default_rng(6); rows = []; cost = collections.Counter(); served = collections.Counter(); errors = 0
    getters = {"overall_pass": lambda r: bool(r.get("overall_pass")), "completeness_pass": lambda r: bool(r.get("completeness_pass")),
               "tool_coverage": lambda r: float(r.get("tools_present_fraction") or 0), "hallucination": lambda r: float(r.get("hallucination_rate") or 0),
               "edge_density": lambda r: float(r.get("dag_edge_density") or 0) / 100, "stage_efficiency": lambda r: float(r.get("stage_efficiency") or 0) / 100,
               "overall_pass_prespecified": lambda r: bool(r.get("plan")) and bool(score_plan(r["plan"], pre[r["input_id"]])["overall_pass"])}
    for d, m in zip(dirs, models):
        for sub, a_on, a_off, label in comps:
            on, off = load_arm(d, sub, a_on), load_arm(d, sub, a_off)
            shared = False
            if not on and sub == "reflection":      # reflection-on is the default configuration: reuse the DAG-on arm
                on, shared = load_arm(d, "ablation", "dag_aware"), True
            for arm in (on, off):
                for r in ({} if (shared and arm is on) else arm).values():
                    cost[m] += float(r.get("cost_usd") or 0); errors += bool(r.get("error"))
                    for s in str(r.get("models_served") or "").split(";"):
                        if s: served[(m, s)] += 1
            wanted = [k for k, _ in METRICS] + (["overall_pass_prespecified"] if args.metrics == "pass" else [])
            for metric, get in ((k, getters[k]) for k in wanted):
                e = effect(on, off, get, rng)
                if e: rows.append(dict(model=m, component=label, metric=metric, **e))
    if not rows: raise SystemExit("no paired results yet")
    P._set_publication_style()
    SHORT = {"Dependency (DAG) schema": "DAG\nschema", "Completeness reflection": "Completeness\nreflection",
             "Command validator": "Command\nvalidator", "CoVe verifier": "CoVe\nverifier", "Tool hint": "Tool\nhint"}
    ON, OFF = "#2563eb", "#dc2626"
    fig, axes = plt.subplots(len(METRICS), len(models), figsize=(4.6 * len(models) + 0.6, 3.8 * len(METRICS)), sharey="row", layout="constrained", squeeze=False)
    x = np.arange(len(comps)); w = 0.38
    for r_, (metric, title) in enumerate(METRICS):
        pct = metric in ("overall_pass", "completeness_pass", "tool_coverage")
        vmax = 100 if pct else max([q["on_hi"] for q in rows if q["metric"] == metric] + [q["off_hi"] for q in rows if q["metric"] == metric] + [1e-9])
        u = vmax / 100
        for c_, m in enumerate(models):
            ax = axes[r_][c_]
            for xi, (sub, _, _, label) in zip(x, comps):
                e = next((q for q in rows if q["model"] == m and q["component"] == label and q["metric"] == metric), None)
                if not e: continue
                for dx, k, colr in ((-w / 2, "on", ON), (w / 2, "off", OFF)):
                    ax.bar(xi + dx, e[k], w * 0.94, color=colr, zorder=2)
                    ax.plot([xi + dx] * 2, [e[k + "_lo"], e[k + "_hi"]], color="#111827", lw=1.0, zorder=3)
                top = max(e["on_hi"], e["off_hi"]) + 3 * u
                star = "***" if e["p"] < 0.001 else "**" if e["p"] < 0.01 else "*" if e["p"] < 0.05 else "n.s."
                ax.plot([xi - w / 2, xi - w / 2, xi + w / 2, xi + w / 2], [top, top + 1.5 * u, top + 1.5 * u, top], color="#374151", lw=0.8)
                ax.text(xi, top + 2.2 * u, (f"{e['delta']:+.1f}" if pct or metric == "hallucination" else f"{e['delta']:+.2f}") + f"\n{star}", ha="center", va="bottom", fontsize=7.6,
                        color="#111827" if e["p"] < 0.05 else "#6b7280", fontweight="bold" if e["p"] < 0.05 else "normal", linespacing=0.95)
            ax.set_ylim(0, 122 * u)
            if pct: ax.set_yticks(range(0, 101, 20))
            ax.yaxis.grid(True); ax.set_axisbelow(True)
            ax.set_xticks(x); ax.set_xticklabels([SHORT.get(c[3], c[3]) for c in comps] if r_ == len(METRICS) - 1 else [], fontsize=8.5)
            if c_ == 0: ax.set_ylabel(f"{title}\nplans passing (%)" if args.metrics == "pass" else title)
            if r_ == 0: ax.set_title(P._short_name(m), fontsize=11, fontweight="bold", color=col[m], pad=8)
            if c_ == 0: ax.text(-0.2, 1.06, "ABCD"[r_], transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")
    h = [plt.Rectangle((0, 0), 1, 1, color=ON, label="Component on"), plt.Rectangle((0, 0), 1, 1, color=OFF, label="Component off"),
         plt.Line2D([], [], ls="", label=("Above each pair: change on enabling (percentage points)" if args.metrics == "pass" else "Above each pair: change on enabling the component") + "; * P < 0.05, ** P < 0.01, *** P < 0.001, n.s. not significant")]
    fig.legend(handles=h, frameon=False, ncol=3, loc="outside lower center", fontsize=8.5)
    out = R / "manuscript"; out.mkdir(exist_ok=True)
    for ext in ("png", "pdf", "svg"): fig.savefig(out / f"{args.name}.{ext}", dpi=300)
    with open(out / f"{args.name}__source.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t"); w.writerow(["model", "component", "metric", "n_pairs", "n_prompts", "on_pct", "off_pct", "delta_pp", "ci_low", "ci_high", "p_signflip"])
        for r in rows: w.writerow([r["model"], r["component"], r["metric"], r["n_pairs"], r["n_prompts"]] + [f"{r[k]:.1f}" for k in ("on", "off", "delta", "lo", "hi")] + [f"{r['p']:.4f}"])
    print(f"{'model':18} {'component':24} {'metric':26} {'pairs':>5} {'on':>6} {'off':>6} {'delta':>7}  95% CI           p")
    for r in rows:
        print(f"{r['model']:18} {r['component']:24} {r['metric']:26} {r['n_pairs']:>5} {r['on']:>6.1f} {r['off']:>6.1f} {r['delta']:>+7.1f}  [{r['lo']:+6.1f},{r['hi']:+6.1f}]  {r['p']:.4f}")
    print("cost", {m: round(c, 2) for m, c in cost.items()}, "total", round(sum(cost.values()), 2), "| error rows", errors)
    print("served", dict(served))


if __name__ == "__main__":
    main()
