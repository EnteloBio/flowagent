"""Supplementary figure: interpretation of finished analyses (23 models).

  A  standard multiple-choice tier (40 look-up questions)
  B  hard multiple-choice tier (43 reasoning questions)
  C  open-ended answers, mean score from four independent judges (9 questions)
  D  accuracy by the kind of evidence a question needs
  E  hard tier, question by model

  python make_supp_interpretation_figure.py
"""
from __future__ import annotations
import collections, csv, glob, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from harness import plot as P
R = HERE / "results" / "rerun_2026-12"
OUT = R / "manuscript"
NAME = "Supplementary_Figure_7_interpretation"
PROV = {"openai": "#0072B2", "anthropic": "#E69F00", "google": "#009E73"}
SKILL_ORDER = ["unsupported-conclusion", "statistics", "inference", "quantitative",
               "file-artefact", "file-format", "cross-output", "qc-reasoning", "design", "next-analysis"]


def load(pattern: str) -> dict:
    out = {}
    for f in sorted(glob.glob(str(R / pattern))):
        m = Path(f).parts[len(R.parts)].split("_", 2)[2]
        with open(f, encoding="utf-8") as fh: out[m] = json.load(fh)
    return out


def wilson(k: int, n: int) -> tuple:
    if n == 0: return (np.nan, np.nan)
    z = 1.96; p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def main():
    std = load("interp_*_*/interpretation/*/results.json")
    hard = load("hard_*_*/interpretation/*/results.json")
    models = sorted(std); prov = {m: P._provider_from_model(m) for m in models}
    # Open-ended scores: four judges per answer, adjusted for judge leniency (make_supp_judge_agreement_figure.py).
    adj = {}
    adj_path = OUT / "Supplementary_Figure_12_judge_agreement__adjusted_answers.json"
    if adj_path.exists():
        with open(adj_path, encoding="utf-8") as fh: adj = {(a["model"], a["question_id"]): a["adjusted"] for a in json.load(fh)["answers"]}
    rng = np.random.default_rng(11); P._set_publication_style()
    S = {}
    for m in models:
        mcq = [r for r in std[m] if r["question_type"] != "open_ended"]
        op = np.array([adj.get((m, r["question_id"]), r["judge_score"]) for r in std[m] if r["question_type"] == "open_ended" and r.get("judge_score") is not None], float)
        boot = op[rng.integers(0, len(op), (10000, len(op)))].mean(1)
        h = hard.get(m, [])
        S[m] = dict(std_k=sum(bool(r["correct"]) for r in mcq), std_n=len(mcq),
                    hard_k=sum(bool(r["correct"]) for r in h), hard_n=len(h),
                    open=op.mean(), open_lo=np.percentile(boot, 2.5), open_hi=np.percentile(boot, 97.5))
    order = sorted(models, key=lambda m: ((S[m]["hard_k"] / S[m]["hard_n"]) if S[m]["hard_n"] else -1,
                                          S[m]["std_k"], S[m]["open"]))
    y = np.arange(len(order))
    fig = plt.figure(figsize=(15.5, 13.6))

    def dots(ax, key_k, key_n, title, xlim, labels):
        for yi, m in zip(y, order):
            k, n = S[m][key_k], S[m][key_n]
            if not n: continue
            lo, hi = wilson(k, n); c = PROV[prov[m]]
            ax.plot([lo, hi], [yi, yi], color=c, lw=1.2, alpha=0.6); ax.scatter([100 * k / n], [yi], s=28, color=c, zorder=3)
            ax.text(xlim[1] + 0.6, yi, f"{k}/{n}", va="center", fontsize=7.5, color="#374151")
        ax.set_xlim(*xlim); ax.set_ylim(-0.6, len(order) - 0.4); ax.xaxis.grid(True); ax.set_axisbelow(True)
        ax.set_yticks(y); ax.set_yticklabels([P._short_name(m) for m in order] if labels else [])
        if labels:
            for tl, m in zip(ax.get_yticklabels(), order): tl.set_color(PROV[prov[m]])
        ax.set_xlabel("Correct (%), 95% Wilson interval"); ax.set_title(title, loc="left", pad=6, fontsize=10)

    dots(fig.add_axes([0.125, 0.56, 0.215, 0.385]), "std_k", "std_n", "A  Look-up questions (40)", (60, 100.8), True)
    dots(fig.add_axes([0.415, 0.56, 0.215, 0.385]), "hard_k", "hard_n", "B  Reasoning questions (43)", (60, 100.8), False)
    ax = fig.add_axes([0.705, 0.56, 0.235, 0.385])
    for yi, m in zip(y, order):
        c = PROV[prov[m]]
        ax.plot([S[m]["open_lo"], S[m]["open_hi"]], [yi, yi], color=c, lw=1.2, alpha=0.6); ax.scatter([S[m]["open"]], [yi], s=28, color=c, zorder=3)
    ax.axvline(60, color="#6b7280", lw=0.8, ls="--"); ax.text(59.4, -0.45, "pass mark", fontsize=7.5, color="#6b7280", va="bottom", ha="right")
    ax.set_xlim(40, 100); ax.set_ylim(-0.6, len(order) - 0.4); ax.set_yticks(y); ax.set_yticklabels([]); ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.set_xlabel("Mean score from four judges (0-100), adjusted for\njudge leniency; 95% interval, questions resampled"); ax.set_title("C  Open-ended answers (9)", loc="left", pad=6, fontsize=10)
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=n) for n, c in
                        (("OpenAI", PROV["openai"]), ("Anthropic", PROV["anthropic"]), ("Google", PROV["google"]))],
               frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0.125, 0.487), fontsize=8.5)

    # D: accuracy by evidence class, pooled over models (points: individual models)
    CLASSES = [("std", "data_required", "Look-up: needs the\nsupplied outputs"), ("std", "internal_knowledge", "Look-up: established\nknowledge"),
               ("std", "calibrated_refusal", "Look-up: outputs\ncannot settle it"), ("hard", "data_required", "Reasoning: needs the\nsupplied outputs"),
               ("hard", "calibrated_refusal", "Reasoning: outputs\ncannot settle it")]
    axC = fig.add_axes([0.125, 0.105, 0.225, 0.30]); by_class = []
    for i, (tier, cls, label) in enumerate(CLASSES):
        src = std if tier == "std" else hard
        per = [np.mean([bool(r["correct"]) for r in src[m] if r["question_type"] != "open_ended" and r["evidence_class"] == cls]) for m in models if m in src]
        k = sum(bool(r["correct"]) for m in src for r in src[m] if r["question_type"] != "open_ended" and r["evidence_class"] == cls)
        n = sum(1 for m in src for r in src[m] if r["question_type"] != "open_ended" and r["evidence_class"] == cls)
        by_class.append((tier, cls, k, n, min(per), max(per)))
        yy = len(CLASSES) - 1 - i; colr = "#4b5563" if tier == "std" else "#9333ea"
        axC.barh(yy, 100 * k / n, 0.62, color=colr, alpha=0.85, zorder=2)
        axC.scatter(100 * np.array(per), yy + rng.uniform(-0.22, 0.22, len(per)), s=9, color="white", edgecolors="#111827", linewidths=0.5, zorder=3)
        axC.text(101.5, yy, f"{k}/{n}", va="center", fontsize=7.5, color="#374151")
    axC.set_yticks(range(len(CLASSES))); axC.set_yticklabels([c[2] for c in CLASSES][::-1], fontsize=7.6); axC.set_xlim(60, 100.8); axC.xaxis.grid(True); axC.set_axisbelow(True)
    axC.set_xlabel("Correct (%), all models pooled;\npoints, individual models"); axC.set_title("D  By the evidence a question needs", loc="left", pad=20, fontsize=10)

    # E: hard question x model
    hm = [m for m in models if m in hard]
    if hm:
        import yaml
        qfile = yaml.safe_load((HERE / "config/interpretation_questions.yaml").read_text())
        meta = {q["id"]: q.get("skill", "") for d in qfile["datasets"] for q in d["questions"]
                if q.get("difficulty") == "hard"}
        qs = sorted(meta, key=lambda q: (SKILL_ORDER.index(meta[q]) if meta[q] in SKILL_ORDER else 99, q))
        cols = sorted(hm, key=lambda m: (["openai", "anthropic", "google"].index(prov[m]), -S[m]["hard_k"]))
        ok = {m: {r["question_id"]: (2 if r["correct"] else (1 if r.get("is_refusal") else 0)) for r in hard[m]} for m in cols}
        M = np.array([[ok[m].get(q, np.nan) for q in qs] for m in cols], float)
        axD = fig.add_axes([0.455, 0.105, 0.485, 0.30])
        axD.imshow(M, aspect="auto", cmap=ListedColormap(["#b91c1c", "#f59e0b", "#e5efe8"]), vmin=0, vmax=2, interpolation="nearest")
        axD.set_xticks(np.arange(-.5, len(qs), 1), minor=True); axD.set_yticks(np.arange(-.5, len(cols), 1), minor=True)
        axD.grid(which="minor", color="white", lw=0.6); axD.tick_params(which="minor", length=0)
        axD.set_xticks(range(len(qs))); axD.set_xticklabels([q.split("_", 2)[2].replace("_", " ") + f" ({q.split('_')[0]})" for q in qs], rotation=45, ha="right", fontsize=6.8)
        axD.set_yticks(range(len(cols))); axD.set_yticklabels([P._short_name(m) for m in cols], fontsize=7.5)
        for tl, m in zip(axD.get_yticklabels(), cols): tl.set_color(PROV[prov[m]])
        b = 0
        for sk in SKILL_ORDER:
            k = sum(meta[q] == sk for q in qs)
            if not k: continue
            if b: axD.axvline(b - .5, color="#111827", lw=1.0)
            axD.text(b + k / 2 - .5, -1.75 if sk == "next-analysis" else -0.9, ({"file-artefact": "artefact", "file-format": "format", "cross-output": "cross-file", "qc-reasoning": "QC", "design": "design", "next-analysis": "next"}.get(sk, sk.replace("-", " "))), ha="center", va="bottom", fontsize=7.2, fontweight="bold"); b += k
        for s_ in axD.spines.values(): s_.set_visible(False)
        axD.set_title("E  Reasoning questions, by question and model", loc="left", pad=20, fontsize=10)
        fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=n) for n, c in
                            (("Correct", "#e5efe8"), ("Wrong: chose 'cannot determine'", "#f59e0b"), ("Wrong: other option", "#b91c1c"))],
                   frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(0.94, 0.44), fontsize=8)
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf", "svg"): fig.savefig(OUT / f"{NAME}.{ext}", dpi=300)
    with open(OUT / f"{NAME}__source.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["model", "provider", "lookup_correct", "lookup_n", "reasoning_correct", "reasoning_n", "open_mean", "open_ci_low", "open_ci_high"])
        for m in order[::-1]:
            s = S[m]; w.writerow([m, prov[m], s["std_k"], s["std_n"], s["hard_k"], s["hard_n"], f"{s['open']:.1f}", f"{s['open_lo']:.1f}", f"{s['open_hi']:.1f}"])
    with open(OUT / f"{NAME}__evidence_class.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t"); w.writerow(["tier", "evidence_class", "correct", "questions_x_models", "percent", "lowest_model_percent", "highest_model_percent"])
        for tier, cls, k, n, lo, hi in by_class:
            w.writerow(["look-up" if tier == "std" else "reasoning", cls, k, n, f"{100 * k / n:.1f}", f"{100 * lo:.1f}", f"{100 * hi:.1f}"])
            print(f"evidence class {tier:5} {cls:20} {k}/{n} = {100 * k / n:.1f}%  (models {100 * lo:.0f}-{100 * hi:.0f}%)")
    if hm:
        miss = collections.Counter(q for m in hm for q, v in ok[m].items() if v != 2)
        with open(OUT / f"{NAME}__hard_questions.tsv", "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t"); w.writerow(["question_id", "skill", "models_wrong", "models_run", "which"])
            for q in qs: w.writerow([q, meta[q], miss[q], len(hm), ",".join(m for m in cols if ok[m].get(q) != 2)])
    print(f"wrote {OUT / NAME}.png; standard {len(std)} models, hard {len(hard)} models")


if __name__ == "__main__":
    main()
