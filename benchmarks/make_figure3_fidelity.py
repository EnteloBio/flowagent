"""Figure 3: RNA-seq output fidelity.

The RNA-seq concordance plots are drawn by make_fidelity_figure.py from
candidate tables that are not kept in the repository, so the rendered image is
passed in. This script removes that image's title, which the legend replaces,
and writes the figure in the manuscript's formats. The four other cases are
shown in a supplementary figure (make_supp_fidelity_precision_figure.py).

  python make_figure3_fidelity.py --rnaseq-image path/to/figure_fidelity_concordance.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "rerun_2026-12" / "manuscript"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rnaseq-image", required=True, help="rendered RNA-seq concordance figure")
    ap.add_argument("--crop-top", type=float, default=0.075, help="fraction of the image height to crop from the top (its title)")
    args = ap.parse_args()
    img = mpimg.imread(args.rnaseq_image)
    img = img[int(img.shape[0] * args.crop_top):]
    w = 11.0
    fig = plt.figure(figsize=(w, w * img.shape[0] / img.shape[1]))
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img, interpolation="lanczos"); ax.axis("off")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"Figure_3.{ext}", dpi=300)
    print("wrote", OUT / "Figure_3.png")


if __name__ == "__main__":
    main()
