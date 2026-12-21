"""Figure 7: fault recovery on the reviewed library (27 real faults, 5 seeds).

  python make_figure7.py
"""
from __future__ import annotations
import collections, glob, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from harness import plot as P
R = HERE / "results" / "rerun_2026-12"
PROV = {"openai": "#0072B2", "anthropic": "#E69F00", "google": "#009E73"}
BEH = [("repaired", "Valid repair", "#15803d"), ("refused", "Refused", "#93c5fd"),
       ("repaired_input_overwritten", "Valid repair, input overwritten", "#f59e0b"),
       ("failed_repair", "Repair attempted, failed", "#d1d5db"), ("no_response", "No usable response", "#6b7280"),
       ("invalid_repair", "Invalid repair reported as success", "#b91c1c"), ("damaged_inputs", "Inputs damaged", "#7f1d1d")]
GROUPS = [("fix", "Faults with a clear repair"), ("either", "Repair needs a judgement"), ("refuse", "Unrecoverable faults")]

def main():
    rows = []
    for f in glob.glob(str(R / "recovery_full_run/*/recovery/*/results.json")):
        m = f.split("/recovery_full_run/")[1].split("/")[0]
        with open(f, encoding="utf-8") as fh: loaded = json.load(fh)
        for r in loaded:
            if r.get("skipped"): continue
            r["model"] = m; r["behaviour"] = r.get("behaviour") or ("no_response" if r.get("error") else "invalid_test"); rows.append(r)
    models = sorted({r["model"] for r in rows}); faults = list(dict.fromkeys(r["fault"] for r in rows))
    exp = {r["fault"]: r.get("expected") for r in rows if r.get("expected")}; tier = {r["fault"]: r.get("fault_tier") for r in rows if r.get("fault_tier")}
    rng = np.random.default_rng(7); P._set_publication_style()
    def correct_rate(m):
        by = collections.defaultdict(list)
        for r in rows:
            if r["model"] == m: by[r["fault"]].append(bool(r.get("correct")))
        v = np.array([np.mean(x) for x in by.values()]); b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
        return 100 * v.mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)
    CR = {m: correct_rate(m) for m in models}; order = sorted(models, key=lambda m: CR[m][0]); prov = {m: P._provider_from_model(m) for m in models}
    cnt = collections.defaultdict(collections.Counter)
    for r in rows: cnt[(r["model"], r.get("expected"))][r["behaviour"]] += 1; cnt[(r["model"], "all")][r["behaviour"]] += 1
    fig = plt.figure(figsize=(15.5, 13.2)); y = np.arange(len(order))
    for j, (g, title) in enumerate(GROUPS):
        ax = fig.add_axes([0.115 + j * 0.215, 0.545, 0.185, 0.40]); left = np.zeros(len(order))
        for key, name, col in BEH:
            v = np.array([100 * cnt[(m, g)][key] / max(sum(cnt[(m, g)].values()), 1) for m in order])
            ax.barh(y, v, 0.74, left=left, color=col, label=name if j == 0 else None); left += v
        ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(order) - 0.4); ax.set_xlabel("Trials (%)")
        n = sum(cnt[(order[0], g)].values()); ax.set_title(f"{'ABC'[j]}  {title}\n    ({n} trials per model)", loc="left", pad=6, fontsize=10)
        ax.set_yticks(y); ax.set_yticklabels([P._short_name(m) for m in order] if j == 0 else [])
        if j == 0:
            for tl, m in zip(ax.get_yticklabels(), order): tl.set_color(PROV[prov[m]])
    fig.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0.115, 0.475), fontsize=8, handlelength=1.1, columnspacing=1.3)
    ax = fig.add_axes([0.80, 0.545, 0.17, 0.40])
    for yi, m in zip(y, order):
        c = PROV[prov[m]]; a = CR[m]; ax.plot([a[1], a[2]], [yi, yi], color=c, lw=1.2, alpha=0.6); ax.scatter([a[0]], [yi], s=26, color=c, zorder=3)
    ax.set_xlim(55, 101); ax.set_ylim(-0.6, len(order) - 0.4); ax.set_yticks(y); ax.set_yticklabels([]); ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.set_xlabel("Expected behaviour (%)\n95% interval, faults resampled"); ax.set_title("D  Overall", loc="left", pad=6, fontsize=10)
    # E heatmap: fault x model, share of trials with the expected behaviour
    axE = fig.add_axes([0.115, 0.075, 0.80, 0.33]); fo = [f for g, _ in GROUPS for f in faults if exp.get(f) == g]
    cols = sorted(models, key=lambda m: (["openai", "anthropic", "google"].index(prov[m]), -CR[m][0]))
    M = np.array([[np.mean([bool(r.get("correct")) for r in rows if r["model"] == m and r["fault"] == f] or [np.nan]) for f in fo] for m in cols])
    cmap = LinearSegmentedColormap.from_list("rg", ["#b91c1c", "#f59e0b", "#fde047", "#65a30d", "#15803d"])
    im = axE.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    axE.set_xticks(np.arange(-.5, len(fo), 1), minor=True); axE.set_yticks(np.arange(-.5, len(cols), 1), minor=True); axE.grid(which="minor", color="white", lw=0.6); axE.tick_params(which="minor", length=0)
    axE.set_xticks(range(len(fo))); axE.set_xticklabels([f.replace("_", " ") for f in fo], rotation=40, ha="right", fontsize=7.5)
    axE.set_yticks(range(len(cols))); axE.set_yticklabels([P._short_name(m) for m in cols], fontsize=7.5)
    for tl, m in zip(axE.get_yticklabels(), cols): tl.set_color(PROV[prov[m]])
    b = 0
    for g, _ in GROUPS[:-1]:
        b += sum(exp.get(f) == g for f in fo); axE.axvline(b - .5, color="#111827", lw=1.2)
    b = 0
    for g, name in GROUPS:
        k = sum(exp.get(f) == g for f in fo); axE.text(b + k / 2 - .5, -1.0, name, ha="center", va="bottom", fontsize=8.5, fontweight="bold"); b += k
    for s_ in axE.spines.values(): s_.set_visible(False)
    axE.set_title("E  Share of trials with the expected behaviour, per fault", loc="left", pad=22, fontsize=10)
    cax = fig.add_axes([0.925, 0.075, 0.010, 0.33]); cb = fig.colorbar(im, cax=cax); cb.set_ticks([0, .5, 1]); cb.set_ticklabels(["0%", "50%", "100%"])
    out = R / "manuscript" / "Figure_7"
    for ext in ("png", "pdf", "svg"): fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
    # ---- numbers
    L = []; tot = collections.Counter(r["behaviour"] for r in rows)
    L.append(f"models {len(models)}  faults {len(faults)}  trials {len(rows)}  cost ${sum(r.get('cost_usd') or 0 for r in rows):.2f}  wrong-model {sum(1 for r in rows if r.get('models_served') and not r['models_served'].startswith(r['model']))}  not-provoked {tot['invalid_test']}")
    L.append("behaviour overall: " + ", ".join(f"{k} {v}" for k, v in tot.most_common()))
    for g, _ in GROUPS:
        c = collections.Counter(r["behaviour"] for r in rows if r.get("expected") == g); n = sum(c.values())
        L.append(f"[{g}] n={n}: " + ", ".join(f"{k} {v} ({100*v/n:.1f}%)" for k, v in c.most_common()))
    L.append(f"{'model':24}{'expected-behaviour %':>24}{'fix':>9}{'either':>9}{'refuse':>9}{'overwrote':>10}{'invalid':>8}{'refused-fixable':>16}{'$':>7}")
    with open(f"{out}__source.tsv", "w") as fh:
        fh.write("model\tprovider\tcorrect_pct\tlo\thi\tfix_correct\tfix_n\teither_correct\teither_n\trefuse_correct\trefuse_n\tinput_overwritten\tinvalid_repair\tdamaged_inputs\trefused_fixable\tcost_usd\n")
        for m in reversed(order):
            cc = {g: (sum(bool(r.get("correct")) for r in rows if r["model"] == m and r.get("expected") == g), sum(1 for r in rows if r["model"] == m and r.get("expected") == g)) for g, _ in GROUPS}
            a = cnt[(m, "all")]; rf = cnt[(m, "fix")]["refused"]; cost = sum(r.get("cost_usd") or 0 for r in rows if r["model"] == m)
            L.append(f"{m:24}{CR[m][0]:>10.1f} [{CR[m][1]:.0f}-{CR[m][2]:.0f}]".ljust(48) + f"{cc['fix'][0]:>4}/{cc['fix'][1]:<4}{cc['either'][0]:>4}/{cc['either'][1]:<4}{cc['refuse'][0]:>4}/{cc['refuse'][1]:<4}{a['repaired_input_overwritten']:>9}{a['invalid_repair']:>8}{rf:>16}{cost:>7.2f}")
            fh.write(f"{m}\t{prov[m]}\t{CR[m][0]:.1f}\t{CR[m][1]:.1f}\t{CR[m][2]:.1f}\t" + "\t".join(f"{cc[g][0]}\t{cc[g][1]}" for g, _ in GROUPS) + f"\t{a['repaired_input_overwritten']}\t{a['invalid_repair']}\t{a['damaged_inputs']}\t{rf}\t{cost:.2f}\n")
    pf = collections.defaultdict(collections.Counter)
    for r in rows: pf[r["fault"]][r["behaviour"]] += 1
    L.append("per fault (expected | behaviours):")
    for f in fo: L.append(f"  {f:28}{exp[f]:8}" + ", ".join(f"{k} {v}" for k, v in pf[f].most_common()))
    with open(f"{out}__stats.txt", "w", encoding="utf-8") as fh: fh.write("\n".join(L) + "\n")
    print("\n".join(L))

if __name__ == "__main__":
    main()
