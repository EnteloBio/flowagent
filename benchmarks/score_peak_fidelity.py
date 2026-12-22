"""Score a candidate peak set against a reference peak set.

Reports three peak-level measures:
  jaccard   - repo scorer (harness.fidelity_metrics.compare_peak_bed):
              pairs with >= 50% reciprocal overlap / union of peak counts.
  precision - fraction of candidate peaks overlapping any reference peak
              (>= 1 bp).
  recall    - fraction of reference peaks overlapped by any candidate peak.

Usage:
    python score_peak_fidelity.py CANDIDATE.bed REFERENCE.bed [--out metrics.json]

Requires bedtools on PATH. Both files must be on the same genome build
with the same chromosome naming; the script aborts if they share no
chromosome names.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from harness.fidelity_metrics import _read_bed, compare_peak_bed  # noqa: E402


def _count_overlapping(a: Path, b: Path) -> int:
    """Number of intervals in ``a`` overlapping at least one in ``b``."""
    out = subprocess.run(
        f"cut -f1-3 {a} | grep -v '^#' | bedtools intersect -u -a - -b {b} | wc -l",
        shell=True, check=True, capture_output=True, text=True)
    return int(out.stdout.strip())


def score(candidate: Path, reference: Path, min_overlap: float = 0.5) -> dict:
    cand, ref = _read_bed(candidate), _read_bed(reference)
    shared = set(cand.chrom) & set(ref.chrom)
    if not shared:
        sys.exit(f"no shared chromosome names: candidate {sorted(set(cand.chrom))[:3]} "
                 f"vs reference {sorted(set(ref.chrom))[:3]}")
    res = compare_peak_bed(candidate, reference, {"min_overlap": min_overlap})
    cand_hit = _count_overlapping(candidate, reference)
    ref_hit = _count_overlapping(reference, candidate)
    precision = cand_hit / len(cand) if len(cand) else float("nan")
    recall = ref_hit / len(ref) if len(ref) else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall > 0 else float("nan"))
    return {
        "n_candidate": int(res["n_candidate"]),
        "n_reference": int(res["n_reference"]),
        "n_matched_reciprocal": int(res["n_matched"]),
        "jaccard": float(res["jaccard_peak"]),
        "n_candidate_overlapping_reference": cand_hit,
        "n_reference_overlapped": ref_hit,
        "precision": precision, "recall": recall, "f1": f1,
        "median_width_candidate": float((cand.end - cand.start).median()),
        "median_width_reference": float((ref.end - ref.start).median()),
        "n_shared_chromosomes": len(shared),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("reference", type=Path)
    ap.add_argument("--min-overlap", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    metrics = score(args.candidate, args.reference, args.min_overlap)
    print(json.dumps(metrics, indent=2))
    if args.out:
        args.out.write_text(json.dumps(metrics, indent=2))
