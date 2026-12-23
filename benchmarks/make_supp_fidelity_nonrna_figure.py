"""Supplementary figure: output fidelity of the four non-RNA-seq cases.

Each case was run several times with claude-opus-5-5, each run planned from
scratch from the same prompt. (A) Agreement of each completed run with its
published reference: precision, recall and, for peak cases, the
reciprocal-overlap Jaccard index, one marker per run, with the value or the
range across runs above each cluster. (B) How each run ended.

Reads the outcome.json and metrics.json written beside each archived run
(results/fidelity_nonrna_<commit>_claude-opus-5-5/<case>/[rep*/]); these are
the files the shared results table was written from.

  python make_supp_fidelity_nonrna_figure.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from harness import plot as P

R = HERE / "results"; OUT = R / "manuscript"; NAME = "Supplementary_Figure_fidelity_nonrna"
MODEL = "claude-opus-5-5"
# (label, commit, case directory, published reference)
GROUPS = [
    ("SUZ12\nChIP-seq", "c3f0584", "encsr000euq_suz12_h1", "ENCODE IDR peaks"),
    ("ER-alpha\nChIP-seq", "c3f0584", "er_chip_gsm798425_runs", "deposited peaks"),
    ("ATAC-seq\nmonocytes", "c3f0584", "atac_monocyte_runs", "13-cell-type consensus"),
    ("ATAC-seq\nmonocytes,\nlater code", "a640fd6", "atac_monocyte_runs", "13-cell-type consensus"),
    ("HG002\nvariants", "c3f0584", "giab_hg002_chr20_10_15mb", "NIST v4.2.1"),
]
METRICS = [("precision", "Precision", "#0072B2", "o"), ("recall", "Recall", "#E69F00", "s"),
           ("jaccard", "Jaccard index, 50% reciprocal overlap (peaks only)", "#555555", "^")]
OUTCOMES = [("unaided", "Completed, no operator action", "#009E73"),
            ("aided", "Completed after one operator change", "#CC79A7"),
            ("failed", "Reported failed", "#D55E00")]


def outcome_of(o: dict) -> str:
    if o["run_status"] == "failed": return "failed"
    return "aided" if o.get("n_manual_interventions") else "unaided"


def load(commit: str, case: str) -> list[dict]:
    """One record per archived run of a case, in directory order."""
    base = R / f"fidelity_nonrna_{commit}_{MODEL}" / case
    # Runs on the main test machine first (case root, rep1, rep2), then any on a second machine.
    dirs = [d for d in [base, *sorted(base.glob("rep[0-9]*")), *sorted(base.glob("cpunode_rep[0-9]*"))]
            if (d / "outcome.json").exists()]
    runs = []
    for d in dirs:
        o = json.loads((d / "outcome.json").read_text())
        m = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").exists() else {}
        runs.append({"outcome": outcome_of(o), **{k: m.get(k) for k, *_ in METRICS}})
    return runs


def main() -> None:
    P._set_publication_style()
    data = [(lab, load(c, case)) for lab, c, case, _ in GROUPS]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [2.3, 1]}, constrained_layout=True)

    # A. One cluster per case and metric, one marker per run, the value or range above the cluster.
    for gi, (_, runs) in enumerate(data):
        scored = [r for r in runs if r["precision"] is not None]
        for k, (key, _, col, mk) in enumerate(METRICS):
            ys = [r[key] for r in scored if r[key] is not None]
            if not ys: continue
            x0 = gi + (k - 1) * 0.25
            a.scatter([x0 + (j - (len(ys) - 1) / 2) * 0.05 for j in range(len(ys))], ys, s=46, marker=mk, color=col,
                      edgecolor="white", linewidth=0.7, zorder=3, clip_on=False)
            lo, hi = min(ys), max(ys)
            txt = f"{lo:.2f}–{hi:.2f}" if f"{lo:.2f}" != f"{hi:.2f}" else f"{lo:.3f}" if lo > 0.99 else f"{lo:.2f}"
            a.text(x0, hi + 0.04, txt, ha="center", va="bottom", fontsize=7.5, color=col)
    a.set_xticks(range(len(data)))
    a.set_xticklabels([f"{lab}\n({ref})\nn = {sum(r['precision'] is not None for r in runs)}"
                       for (lab, runs), (*_, ref) in zip(data, GROUPS)], fontsize=8.5)
    a.set_xlim(-0.55, len(data) - 0.45); a.set_ylim(0, 1.12); a.set_yticks(np.arange(0, 1.01, 0.2)); a.set_ylabel("Agreement with published reference")
    a.set_title("A  Agreement of each scored run"); a.grid(axis="y", alpha=0.25, linewidth=0.6)
    a.legend(handles=[Line2D([], [], marker=mk, color="none", markerfacecolor=col, markeredgecolor="white", markersize=7.5, label=lab)
                      for _, lab, col, mk in METRICS], frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=3,
             handletextpad=0.2, columnspacing=1.4)

    # B. One tile per run, coloured by how it ended.
    colour = {k: c for k, _, c in OUTCOMES}
    for gi, (_, runs) in enumerate(data):
        y = len(data) - 1 - gi
        b.scatter(range(1, len(runs) + 1), [y] * len(runs), s=330, marker="s", color=[colour[r["outcome"]] for r in runs],
                  edgecolor="white", linewidth=1.0, zorder=3)
        n_ok = sum(r["outcome"] == "unaided" for r in runs)
        b.text(4.75, y, f"{n_ok} of {len(runs)}", va="center", ha="left", fontsize=8.5)
    b.text(4.75, len(data) - 0.42, "no operator\naction", va="bottom", ha="left", fontsize=7.5, color="#555555")
    b.set_yticks(range(len(data))); b.set_yticklabels([lab.replace("\n", " ") for lab, _ in data][::-1])
    b.set_xticks([1, 2, 3, 4]); b.set_xlim(0.4, 6.1); b.set_ylim(-0.6, len(data) - 0.4 + 0.45); b.set_xlabel("Run")
    b.set_title("B  How each run ended"); b.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"): b.spines[s].set_visible(False)
    b.legend(handles=[Line2D([], [], marker="s", color="none", markerfacecolor=c, markeredgecolor="white", markersize=10, label=lab)
                      for _, lab, c in OUTCOMES], frameon=False, loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=1, handletextpad=0.3)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"): fig.savefig(OUT / f"{NAME}.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / NAME)
    for lab, runs in data: print(lab.replace("\n", " "), [(r["outcome"], r["precision"] and round(r["precision"], 3)) for r in runs])


if __name__ == "__main__":
    main()
