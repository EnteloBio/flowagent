"""Agreement between independent judges on the open-ended interpretation answers.

Every answer was graded by four judges, two from each provider other than the
answering model's (rejudge_interpretation.py). This script measures how far the
scores depend on the judge.

  A  score from the judges of one provider against the other, per answer
  B  correlation between every pair of judges, on the answers both graded
  C  each model's mean score, with the range across its four judges
  D  spread between the four judges on each answer

  python make_supp_judge_agreement_figure.py
"""
from __future__ import annotations
import collections, csv, itertools, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from harness import plot as P
R = HERE / "results" / "rerun_2026-12"; OUT = R / "manuscript"; NAME = "Supplementary_Figure_12_judge_agreement"
PROV = {"openai": "#0072B2", "anthropic": "#E69F00", "google": "#009E73"}
PASS = 60.0


def krippendorff_interval(units: list) -> float:
    """Krippendorff's alpha for interval data; ``units`` is a list of score lists (>= 2 scores each)."""
    units = [np.asarray(u, float) for u in units if len(u) >= 2]
    n = sum(len(u) for u in units)
    d_o = sum(((u[:, None] - u[None, :]) ** 2).sum() / (len(u) - 1) for u in units) / n
    allv = np.concatenate(units)
    d_e = ((allv[:, None] - allv[None, :]) ** 2).sum() / (n * (n - 1))
    return 1.0 - d_o / d_e


def icc_a(matrix: np.ndarray) -> tuple:
    """Two-way random-effects, absolute-agreement ICC for one judge, ICC(A,1), and for the mean of k, ICC(A,k)."""
    x = np.asarray(matrix, float); n, k = x.shape; g = x.mean()
    msr = k * ((x.mean(1) - g) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(0) - g) ** 2).sum() / (k - 1)
    mse = ((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + g) ** 2).sum() / ((n - 1) * (k - 1))
    single = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    average = (msr - mse) / (msr + (msc - mse) / n)
    return single, average


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = np.mean(a == b); pe = np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b))
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def main():
    with open(R / "judge_agreement" / "judgements.jsonl", encoding="utf-8") as fh:
        J = [json.loads(l) for l in fh if l.strip()]
    judges = sorted({j["judge"] for j in J}, key=lambda j: (["openai", "anthropic", "google"].index(P._provider_from_model(j)), j))
    jprov = {j: P._provider_from_model(j) for j in judges}
    A = collections.defaultdict(dict)                      # (model, question) -> {judge: score}
    meta = {}
    for j in J: A[(j["model"], j["question_id"])][j["judge"]] = j["score"]; meta[(j["model"], j["question_id"])] = j["provider"]
    units = [list(v.values()) for v in A.values()]
    assert all(len(u) == 4 for u in units), collections.Counter(len(u) for u in units)
    L = []
    alpha = krippendorff_interval(units); L.append(f"answers {len(units)}; judgements {len(J)}; judges {len(judges)} (four per answer, none from the answering model's provider)")
    L.append(f"Krippendorff's alpha (interval), all answers: {alpha:.3f}")
    # complete four-judge blocks: one per provider of the answering model
    for p in PROV:
        keys = [k for k in A if meta[k] == p]; js = sorted(A[keys[0]])
        s, a = icc_a(np.array([[A[k][j] for j in js] for k in keys]))
        L.append(f"answers by {p} models (n={len(keys)}; judges {', '.join(js)}): ICC(A,1) {s:.3f}, ICC(A,4) {a:.3f}")
    # pairs
    pair = {}
    for a, b in itertools.combinations(judges, 2):
        ks = [k for k in A if a in A[k] and b in A[k]]
        x = np.array([A[k][a] for k in ks]); y = np.array([A[k][b] for k in ks])
        pair[(a, b)] = dict(n=len(ks), r=pearsonr(x, y)[0], mad=np.abs(x - y).mean(), bias=(x - y).mean(), pass_agree=np.mean((x >= PASS) == (y >= PASS)), kappa=cohen_kappa(x >= PASS, y >= PASS))
    same = [v for (a, b), v in pair.items() if jprov[a] == jprov[b]]; cross = [v for (a, b), v in pair.items() if jprov[a] != jprov[b]]
    wm = lambda vs, k: sum(v[k] * v["n"] for v in vs) / sum(v["n"] for v in vs)
    for nm, vs in (("same-provider judge pairs", same), ("different-provider judge pairs", cross), ("all judge pairs", list(pair.values()))):
        L.append(f"{nm} ({len(vs)} pairs): Pearson r {wm(vs, 'r'):.2f} (range {min(v['r'] for v in vs):.2f}-{max(v['r'] for v in vs):.2f}); mean absolute difference {wm(vs, 'mad'):.1f}; "
                 f"pass/fail agreement {100 * wm(vs, 'pass_agree'):.1f}%; Cohen's kappa {np.nanmean([v['kappa'] for v in vs]):.2f}")
    spread = np.array([max(u) - min(u) for u in units]); passes = np.array([[s >= PASS for s in u] for u in units])
    L.append(f"spread between the four judges per answer: median {np.median(spread):.0f}, 90th percentile {np.percentile(spread, 90):.0f}, max {spread.max():.0f}")
    L.append(f"all four judges agree on pass/fail: {int((passes.all(1) | (~passes).all(1)).sum())} of {len(units)} answers ({100 * np.mean(passes.all(1) | (~passes).all(1)):.1f}%); at least three agree: {int((np.abs(passes.sum(1) - 2) >= 1).sum())}")
    # leniency: each judge against the mean of the other three on the same answers
    for j in judges:
        d = [A[k][j] - np.mean([v for jj, v in A[k].items() if jj != j]) for k in A if j in A[k]]
        L.append(f"judge {j}: {len(d)} answers, mean score {np.mean([A[k][j] for k in A if j in A[k]]):.1f}, mean difference from the other three judges {np.mean(d):+.1f}")
    # model means and the two provider halves
    models = sorted({k[0] for k in A}); M = {}
    for m in models:
        ks = [k for k in A if k[0] == m]; js = sorted(A[ks[0]]); provs = sorted({jprov[j] for j in js})
        per_j = {j: np.mean([A[k][j] for k in ks]) for j in js}
        half = [np.mean([A[k][j] for k in ks for j in js if jprov[j] == p]) for p in provs]
        M[m] = dict(mean=np.mean(list(per_j.values())), lo=min(per_j.values()), hi=max(per_j.values()), half=half, per_j=per_j, n=len(ks),
                    passed=sum(np.mean(list(A[k].values())) >= PASS for k in ks), two=np.mean([json_two(k, A, m) for k in ks]))
    mm = np.array([M[m]["mean"] for m in models])
    L.append(f"model mean score, four judges: range {mm.min():.1f}-{mm.max():.1f}, median {np.median(mm):.1f}; models with mean >= 60: {int((mm >= PASS).sum())} of {len(models)}; "
             f"answers passing on the four-judge mean: {sum(M[m]['passed'] for m in models)} of {len(units)}")
    # Models from different providers are graded by different judges, and judges differ in leniency.
    # Fit score = answer + judge (least squares; judge effects sum to zero) to put all answers on the
    # scale of the average judge. Judges overlap across the three groups, so the effects are identified.
    keys = sorted(A); ki = {k: i for i, k in enumerate(keys)}; ji = {j: i for i, j in enumerate(judges)}
    rows_ = [(ki[k], ji[j], s) for k in keys for j, s in A[k].items()]
    X = np.zeros((len(rows_) + 1, len(keys) + len(judges))); yv = np.zeros(len(rows_) + 1)
    for r_, (a_, j_, s_) in enumerate(rows_): X[r_, a_] = 1; X[r_, len(keys) + j_] = 1; yv[r_] = s_
    X[-1, len(keys):] = 1                                    # constraint: judge effects sum to zero
    beta = np.linalg.lstsq(X, yv, rcond=None)[0]; jeff = dict(zip(judges, beta[len(keys):])); adj_answer = dict(zip(keys, beta[:len(keys)]))
    L.append("judge leniency (additive model, relative to the average judge): " + ", ".join(f"{j} {jeff[j]:+.1f}" for j in judges))
    for m in models: M[m]["adj"] = float(np.mean([adj_answer[k] for k in keys if k[0] == m])); M[m]["adj_passed"] = sum(adj_answer[k] >= PASS for k in keys if k[0] == m)
    am = np.array([M[m]["adj"] for m in models])
    L.append(f"model mean score adjusted for judge leniency: range {am.min():.1f}-{am.max():.1f}, median {np.median(am):.1f}; models with mean >= 60: {int((am >= PASS).sum())} of {len(models)}; "
             f"answers passing: {sum(M[m]['adj_passed'] for m in models)} of {len(units)}")
    for p in PROV:
        ms = [m for m in models if P._provider_from_model(m) == p]
        L.append(f"  {p} models: raw mean {np.mean([M[m]['mean'] for m in ms]):.1f}, adjusted {np.mean([M[m]['adj'] for m in ms]):.1f} (judged by {', '.join(sorted({jprov[j] for j in M[ms[0]]['per_j']}))} judges)")
    L.append(f"raw against adjusted model means: Spearman rho {spearmanr(mm, am)[0]:.2f}; largest change {np.abs(mm - am).max():.1f}")
    for p in PROV:                                           # within a provider every model has the same four judges
        ms = [m for m in models if P._provider_from_model(m) == p]; h = np.array([M[m]["half"] for m in ms]); rho = spearmanr(h[:, 0], h[:, 1])
        L.append(f"  ranking of the {len(ms)} {p} models by the judges of one provider against the other: Spearman rho {rho[0]:.2f} (P = {rho[1]:.2g})")
    two = np.array([M[m]["two"] for m in models]); rr = spearmanr(two, mm)
    L.append(f"model means from the original two judges against all four: Spearman rho {rr[0]:.2f}; largest change in a model mean {np.abs(two - mm).max():.1f}")
    loo = []
    for j in judges:
        v = [np.mean([np.mean([s for jj, s in A[k].items() if jj != j]) for k in A if k[0] == m]) for m in models]; loo.append(spearmanr(v, mm)[0])
    L.append(f"model ranking with any one judge left out against all judges: Spearman rho {min(loo):.2f}-{max(loo):.2f}")

    # ---- figure
    P._set_publication_style(); fig = plt.figure(figsize=(14.5, 11.0), layout="constrained"); gs = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(gs[0, 0])
    for k in A:
        provs = sorted({jprov[j] for j in A[k]}); x = np.mean([s for j, s in A[k].items() if jprov[j] == provs[0]]); y = np.mean([s for j, s in A[k].items() if jprov[j] == provs[1]])
        ax.scatter(x, y, s=16, color=PROV[meta[k]], alpha=0.55, linewidths=0)
    ax.plot([0, 100], [0, 100], color="#374151", lw=0.9, ls="--"); ax.axhline(PASS, color="#9ca3af", lw=0.7, ls=":"); ax.axvline(PASS, color="#9ca3af", lw=0.7, ls=":")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal"); ax.set_xlabel("Mean score from the two judges of one provider"); ax.set_ylabel("Mean score from the two judges of the other provider")
    ax.set_title("A  Each answer, scored by judges from two providers", loc="left", fontsize=10.5)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=f"answer by a model from {n}") for n, c in (("OpenAI", PROV["openai"]), ("Anthropic", PROV["anthropic"]), ("Google", PROV["google"]))], frameon=False, fontsize=8, loc="lower right")
    ax = fig.add_subplot(gs[0, 1]); C = np.full((len(judges), len(judges)), np.nan)
    for (a, b), v in pair.items(): C[judges.index(a), judges.index(b)] = C[judges.index(b), judges.index(a)] = v["r"]
    im = ax.imshow(C, vmin=0.4, vmax=1.0, cmap="viridis")
    for i in range(len(judges)):
        for jx in range(len(judges)):
            if i != jx: ax.text(jx, i, f"{C[i, jx]:.2f}", ha="center", va="center", fontsize=8.5, color="white" if C[i, jx] < 0.8 else "black")
    names = [P._short_name(j) for j in judges]; ax.set_xticks(range(len(judges))); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8.5); ax.set_yticks(range(len(judges))); ax.set_yticklabels(names, fontsize=8.5)
    for tl, j in list(zip(ax.get_xticklabels(), judges)) + list(zip(ax.get_yticklabels(), judges)): tl.set_color(PROV[jprov[j]])
    for s_ in ax.spines.values(): s_.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, label="Pearson r"); ax.set_title("B  Correlation between pairs of judges", loc="left", fontsize=10.5)
    ax = fig.add_subplot(gs[1, 0]); order = sorted(models, key=lambda m: M[m]["adj"]); y = np.arange(len(order))
    for yi, m in zip(y, order):
        c = PROV[P._provider_from_model(m)]; ax.plot([M[m]["lo"], M[m]["hi"]], [yi, yi], color=c, lw=1.3, alpha=0.6)
        ax.scatter(list(M[m]["per_j"].values()), [yi] * 4, s=10, color=c, alpha=0.6, zorder=2); ax.scatter([M[m]["mean"]], [yi], s=34, color=c, zorder=3, edgecolors="white", linewidths=0.6)
        ax.scatter([M[m]["adj"]], [yi], s=30, marker="D", facecolors="none", edgecolors="#111827", linewidths=0.9, zorder=4)
    ax.axvline(PASS, color="#6b7280", lw=0.8, ls="--"); ax.set_yticks(y); ax.set_yticklabels([P._short_name(m) for m in order], fontsize=8)
    for tl, m in zip(ax.get_yticklabels(), order): tl.set_color(PROV[P._provider_from_model(m)])
    ax.set_xlim(40, 100); ax.xaxis.grid(True); ax.set_axisbelow(True); ax.set_xlabel("Mean score over nine answers (0-100); small points, each of four judges;\ndiamonds, adjusted for judge leniency"); ax.set_title("C  Model scores and their range across judges", loc="left", fontsize=10.5)
    ax = fig.add_subplot(gs[1, 1]); ax.hist(spread, bins=np.arange(0, spread.max() + 5, 4), color="#6b7280", edgecolor="white")
    ax.axvline(np.median(spread), color="#111827", lw=1, ls="--"); ax.text(np.median(spread) + 1, ax.get_ylim()[1] * 0.92, f"median {np.median(spread):.0f}", fontsize=8.5)
    ax.set_xlabel("Highest minus lowest of the four judges' scores"); ax.set_ylabel("Answers"); ax.yaxis.grid(True); ax.set_axisbelow(True); ax.set_title("D  Disagreement between judges on each answer", loc="left", fontsize=10.5)
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf", "svg"): fig.savefig(OUT / f"{NAME}.{ext}", dpi=300)
    with open(OUT / f"{NAME}__stats.txt", "w", encoding="utf-8") as fh: fh.write("\n".join(L) + "\n")
    with open(OUT / f"{NAME}__pairs.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t"); w.writerow(["judge_a", "judge_b", "same_provider", "answers", "pearson_r", "mean_abs_difference", "mean_difference_a_minus_b", "pass_fail_agreement", "cohen_kappa"])
        for (a, b), v in pair.items(): w.writerow([a, b, jprov[a] == jprov[b], v["n"], f"{v['r']:.3f}", f"{v['mad']:.2f}", f"{v['bias']:+.2f}", f"{v['pass_agree']:.3f}", f"{v['kappa']:.3f}"])
    with open(OUT / f"{NAME}__models.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t"); w.writerow(["model", "mean_four_judges", "mean_adjusted_for_judge_leniency", "lowest_judge", "highest_judge", "mean_original_two_judges", "answers_passing_of_9", "answers_passing_adjusted_of_9"])
        for m in order[::-1]: w.writerow([m, f"{M[m]['mean']:.1f}", f"{M[m]['adj']:.1f}", f"{M[m]['lo']:.1f}", f"{M[m]['hi']:.1f}", f"{M[m]['two']:.1f}", M[m]["passed"], M[m]["adj_passed"]])
    with open(OUT / f"{NAME}__adjusted_answers.json", "w", encoding="utf-8") as fh:
        json.dump({"judge_effects": jeff, "answers": [{"model": k[0], "question_id": k[1], "raw_mean": float(np.mean(list(A[k].values()))), "adjusted": float(adj_answer[k])} for k in keys]}, fh, indent=1)
    print("\n".join(L))


_ORIG = {}


def json_two(k, A, m):
    """Mean of the two judgements made during the original run (one judge per provider: Sol, Opus 5.5, Carbon)."""
    return float(np.mean([s for j, s in A[k].items() if j in ("gpt-6.2-sol", "claude-opus-5-5", "gemini-4-carbon")]))


if __name__ == "__main__":
    main()
