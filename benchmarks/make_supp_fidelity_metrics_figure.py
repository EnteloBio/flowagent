"""Supplementary figure: agreement of the four non-RNA-seq fidelity cases with their references.

Each case was run three times with claude-opus-5-5 on main e56d07e, each run
planned from scratch from the same prompt, with no operator action. For every
completed repeat the figure shows precision, recall and, for peak cases, the
Jaccard index at 50% reciprocal overlap, one marker per repeat, with the value
or the range across repeats above each cluster.
make_supp_fidelity_precision_figure.py draws precision alone from the same files.

Reads the outcome.json and metrics.json archived beside each repeat
(results/fidelity_nonrna_e56d07e_claude-opus-5-5/<case>/rep<N>/).

  python make_supp_fidelity_metrics_figure.py
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from harness import plot as P

RUNS = HERE / "results" / "fidelity_nonrna_e56d07e_claude-opus-5-5"
OUT = HERE / "results" / "manuscript"; NAME = "Supplementary_Figure_fidelity_metrics"
# (case directory, label, published reference, peak case)
CASES = [("encsr000euq_suz12_h1", "SUZ12\nChIP-seq", "ENCODE IDR peaks", True),
         ("er_chip_gsm798425_runs", "ER-alpha\nChIP-seq", "deposited peaks", True),
         ("atac_monocyte_runs", "ATAC-seq\nmonocytes", "13-cell-type consensus", True),
         ("giab_hg002_chr20_10_15mb", "HG002\nvariants", "NIST v4.2.1", False)]
METRICS = [("precision", "Precision", "#0072B2", "o"), ("recall", "Recall", "#E69F00", "s"),
           ("jaccard", "Jaccard index, 50% reciprocal overlap (peaks only)", "#555555", "^")]


def repeats(case: str) -> tuple[list[tuple[str, dict]], int]:
    """Metrics of every completed repeat of a case, and the number of repeats counted."""
    done, n = [], 0
    for d in sorted(RUNS.glob(f"{case}/rep[0-9]*")):
        n += 1
        if json.loads((d / "outcome.json").read_text())["run_status"] == "completed":
            done.append((d.name, json.loads((d / "metrics.json").read_text())))
    return done, n


def label(lo: float, hi: float) -> str:
    """The value, or the range when repeats differ at the precision shown."""
    for nd in (2, 3):
        a, b = f"{lo:.{nd}f}", f"{hi:.{nd}f}"
        if a != b: return f"{a}–{b}"
        if nd == 2 and not (lo > 0.99 or lo < 0.1): return a
    return f"{lo:.3f}"


def main() -> None:
    P._set_publication_style()
    data = [(lab, ref, peaks, *repeats(case)) for case, lab, ref, peaks in CASES]
    fig, a = plt.subplots(figsize=(8.6, 4.7), constrained_layout=True)
    rows = []
    for gi, (lab, _, peaks, done, _) in enumerate(data):
        for k, (key, _, col, mk) in enumerate(METRICS):
            if key == "jaccard" and not peaks: continue
            ys = [float(m[key]) for _, m in done]
            if not ys: continue
            x0 = gi + (k - 1) * 0.25
            a.scatter([x0 + (j - (len(ys) - 1) / 2) * 0.05 for j in range(len(ys))], ys, s=46, marker=mk, color=col,
                      edgecolor="white", linewidth=0.7, zorder=3, clip_on=False)
            a.text(x0, max(ys) + 0.04, label(min(ys), max(ys)), ha="center", va="bottom", fontsize=7.5, color=col)
        for rep, m in done:
            rows.append([lab.replace("\n", " "), rep, m.get("n_candidate"), m.get("n_reference"), m["precision"], m["recall"],
                         m["jaccard"] if peaks else "", m.get("f1", "")])
    a.set_xticks(range(len(data)))
    a.set_xticklabels([f"{lab}\n({ref})\n{len(done)} of {n} runs completed" for lab, ref, _, done, n in data], fontsize=8.5)
    a.set_xlim(-0.55, len(data) - 0.45); a.set_ylim(0, 1.12); a.set_yticks(np.arange(0, 1.01, 0.2))
    a.set_ylabel("Agreement with published reference"); a.grid(axis="y", alpha=0.25, linewidth=0.6)
    a.legend(handles=[Line2D([], [], marker=mk, color="none", markerfacecolor=col, markeredgecolor="white", markersize=7.5, label=lab)
                      for _, lab, col, mk in METRICS], frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3,
             handletextpad=0.2, columnspacing=1.4)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"): fig.savefig(OUT / f"{NAME}.{ext}", dpi=300, bbox_inches="tight")
    with open(OUT / f"{NAME}__source.tsv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, delimiter="\t")
        wr.writerow(["case", "repeat", "n_called", "n_reference", "precision", "recall", "jaccard_reciprocal_50pct", "f1"]); wr.writerows(rows)
    print("wrote", OUT / NAME)
    for r in rows: print(r)


if __name__ == "__main__":
    main()
