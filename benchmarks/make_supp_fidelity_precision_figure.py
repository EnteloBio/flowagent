"""Supplementary figure: precision of the four non-RNA-seq fidelity cases.

Each case was run three times with claude-opus-5-5 on main e56d07e, each run
planned from scratch from the same prompt, with no operator action. The figure
shows, for every repeat, the fraction of called peaks (ChIP-seq, ATAC-seq) or
variant alleles (HG002) that are found in the published reference.

Reads the outcome.json and metrics.json archived beside each repeat
(results/fidelity_nonrna_e56d07e_claude-opus-5-5/<case>/rep<N>/).

  python make_supp_fidelity_precision_figure.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from harness import plot as P

RUNS = HERE / "results" / "fidelity_nonrna_e56d07e_claude-opus-5-5"
OUT = HERE / "results" / "manuscript"; NAME = "Supplementary_Figure_fidelity_precision"
CASES = [("encsr000euq_suz12_h1", "SUZ12\nChIP-seq"), ("er_chip_gsm798425_runs", "ER-alpha\nChIP-seq"),
         ("atac_monocyte_runs", "ATAC-seq\nmonocytes"), ("giab_hg002_chr20_10_15mb", "HG002\nvariants")]
BLUE = "#0072B2"


def precisions(case: str) -> list[float]:
    """Precision of every completed repeat of a case, in repeat order."""
    vals = []
    for d in sorted(RUNS.glob(f"{case}/rep[0-9]*")):
        if json.loads((d / "outcome.json").read_text())["run_status"] == "completed":
            vals.append(float(json.loads((d / "metrics.json").read_text())["precision"]))
    return vals


def main() -> None:
    P._set_publication_style()
    fig, a = plt.subplots(figsize=(5.6, 4.2), constrained_layout=True)
    data = [(lab, precisions(case)) for case, lab in CASES]
    for gi, (_, vals) in enumerate(data):
        a.scatter(gi + np.linspace(-0.2, 0.2, len(vals)), vals, s=52, color=BLUE, edgecolor="white", linewidth=0.7, zorder=3, clip_on=False)
        lo, hi = min(vals), max(vals)
        txt = f"{lo:.3f}" if round(lo, 3) == round(hi, 3) else f"{lo:.3f}–{hi:.3f}"
        a.text(gi, hi + 0.035, txt, ha="center", va="bottom", fontsize=8.5, color=BLUE)
    a.set_xticks(range(len(data))); a.set_xticklabels([f"{lab}\n(n = {len(vals)})" for lab, vals in data])
    a.set_xlim(-0.5, len(data) - 0.5); a.set_ylim(0, 1.12); a.set_yticks(np.arange(0, 1.01, 0.2))
    a.set_ylabel("Precision\n(fraction of calls found in the published reference)")
    a.grid(axis="y", alpha=0.25, linewidth=0.6)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"): fig.savefig(OUT / f"{NAME}.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", OUT / NAME)
    for lab, vals in data: print(lab.replace("\n", " "), [round(v, 4) for v in vals])


if __name__ == "__main__":
    main()
