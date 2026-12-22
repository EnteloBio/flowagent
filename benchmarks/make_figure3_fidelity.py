"""Figure 3: output fidelity for all seven cases.

Panel A reuses the RNA-seq concordance plots (make_fidelity_figure.py), whose
candidate tables are not kept in the repository, so the rendered image is
passed in. Panel B is drawn from the per-replicate metrics of the four other
cases (results/fidelity_nonrna_<commit>_<model>/<case>/[repN/]metrics.json):
precision, recall and, for peak sets, the reciprocal-overlap Jaccard index,
one point per replicate.

  python make_figure3_fidelity.py --rnaseq-image path/to/figure_fidelity_concordance.png
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from harness import plot as P  # noqa: E402

OUT = HERE / "results" / "rerun_2026-12" / "manuscript"
RUNS = HERE / "results" / "fidelity_nonrna_c3f0584_claude-opus-5-5"
CASES = [("encsr000euq_suz12_h1", "SUZ12 ChIP-seq\n(ENCODE IDR peaks)", True),
         ("er_chip_gsm798425_runs", "ER-α ChIP-seq\n(deposited peaks)", True),
         ("atac_monocyte_runs", "ATAC-seq, monocytes\n(13-cell-type consensus)", True),
         ("giab_hg002_chr20_10_15mb", "HG002 variants\n(NIST v4.2.1)", False)]
METRICS = [("precision", "Precision", "#2563eb", "o"), ("recall", "Recall", "#dc2626", "s"), ("jaccard", "Jaccard (50% reciprocal overlap)", "#6b7280", "D")]


def replicates(case: str):
    """Scored replicates of a case: (label, metrics)."""
    d = RUNS / case
    out = []
    for label, sub in (("0", d), ("1", d / "rep1"), ("2", d / "rep2"), ("second machine", d / "cpunode_rep1")):
        f = sub / "metrics.json"
        if f.exists():
            with open(f, encoding="utf-8") as fh:
                out.append((label, json.load(fh)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rnaseq-image", required=True, help="rendered RNA-seq concordance figure (panel A)")
    ap.add_argument("--crop-top", type=float, default=0.075, help="fraction of the image height to crop from the top (its title)")
    args = ap.parse_args()
    P._set_publication_style()
    img = mpimg.imread(args.rnaseq_image)
    img = img[int(img.shape[0] * args.crop_top):]
    w = 11.0; ha = w * img.shape[0] / img.shape[1]
    fig = plt.figure(figsize=(w, ha + 4.3), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[ha, 4.0])
    axA = fig.add_subplot(gs[0]); axA.imshow(img, interpolation="lanczos"); axA.axis("off")
    axA.set_title("A  RNA-seq differential expression (GPT-4.1; workflow steps from fixed code, DESeq2 script written by the model)", loc="left", fontsize=10.5)
    axB = fig.add_subplot(gs[1]); rows = []
    for i, (case, label, peaks) in enumerate(CASES):
        reps = replicates(case)
        for j, (rep, m) in enumerate(reps):
            for k, (key, _, colour, marker) in enumerate(METRICS):
                if key == "jaccard" and not peaks: continue
                v = m.get(key)
                if v is None: continue
                x = i + (k - 1) * 0.22 + (j - (len(reps) - 1) / 2) * 0.045
                axB.scatter(x, v, s=46, color=colour, marker=marker, zorder=3, edgecolors="white", linewidths=0.6)
            rows.append([case, rep, m.get("n_candidate"), m.get("n_reference"), m.get("precision"), m.get("recall"), m.get("jaccard") if peaks else "", m.get("f1") if not peaks else ""])
        for k, (key, _, colour, _) in enumerate(METRICS):
            vals = [m[key] for _, m in reps if m.get(key) is not None and (peaks or key != "jaccard")]
            if vals:
                txt = f"{min(vals):.2f}–{max(vals):.2f}" if max(vals) - min(vals) >= 0.005 else f"{vals[0]:.3f}" if vals[0] > 0.99 else f"{vals[0]:.2f}"
                axB.text(i + (k - 1) * 0.22, max(vals) + 0.045, txt, ha="center", va="bottom", fontsize=7.5, color=colour)
        n = len(reps); note = {"atac_monocyte_runs": "2 of 3 runs scored\n(1 failed: damaged download)"}.get(case, f"{n} runs")
        axB.text(i, -0.2, note, ha="center", va="top", fontsize=7.5, color="#374151", transform=axB.get_xaxis_transform())
    axB.set_xticks(range(len(CASES))); axB.set_xticklabels([c[1] for c in CASES], fontsize=9)
    axB.set_ylim(0, 1.12); axB.set_xlim(-0.55, len(CASES) - 0.45); axB.yaxis.grid(True); axB.set_axisbelow(True)
    axB.set_ylabel("Agreement with the published reference")
    axB.set_title("B  ChIP-seq, ATAC-seq and variant calling (Claude Opus 5.5; every workflow step written by the model)", loc="left", fontsize=10.5)
    axB.legend(handles=[plt.Line2D([], [], marker=mk, ls="", color=c, label=lab) for _, lab, c, mk in METRICS] +
               [plt.Line2D([], [], ls="", label="one point per replicate; values, range across replicates")],
               frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=8.5)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"Figure_3.{ext}", dpi=300)
    with open(OUT / "Figure_3__source.tsv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, delimiter="\t"); wr.writerow(["case", "replicate", "n_called", "n_reference", "precision", "recall", "jaccard_reciprocal_50pct", "f1"]); wr.writerows(rows)
    for r in rows: print(r)
    print("wrote", OUT / "Figure_3.png")


if __name__ == "__main__":
    main()
