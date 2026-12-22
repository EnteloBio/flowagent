"""Score a candidate small-variant call set against a GIAB truth set.

Both call sets are restricted to the GIAB high-confidence regions, split
into biallelic records and left-normalised (``bcftools norm -m -any -f``),
then compared as (chrom, pos, ref, alt) alleles. Genotype (het/hom) is not
compared. Precision, recall and F1 are reported for all variants and for
SNPs and indels separately, plus the candidate's SNP Ti/Tv as a sanity
check (about 2.0-2.1 is expected for whole-genome germline calls).

    python score_vcf_fidelity.py CANDIDATE.vcf.gz --truth TRUTH.vcf.gz \
        --regions HIGHCONF.bed --fasta REF.fa [--chrom chr20] [--out metrics.json]

Requires bcftools on PATH. The FASTA must use the same contig names as
both VCFs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

TRANSITIONS = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}


def _alleles(vcf: Path, regions: Path, fasta: Path, chrom: str) -> set[tuple]:
    """Normalised non-reference alleles of ``vcf`` inside ``regions``."""
    cmd = (f"set -o pipefail; bcftools view -T {regions} {vcf} "
           f"| bcftools norm -m -any -f {fasta} "
           f"| bcftools query -f '%CHROM\\t%POS\\t%REF\\t%ALT\\n'")
    out = subprocess.run(["bash", "-c", cmd], check=True, capture_output=True, text=True).stdout
    keys = set()
    for line in out.splitlines():
        c, p, r, a = line.split("\t")
        if c != chrom or a in {"*", ".", "<NON_REF>"}:
            continue
        keys.add((c, int(p), r.upper(), a.upper()))
    return keys


def _is_snp(k: tuple) -> bool:
    return len(k[2]) == 1 and len(k[3]) == 1


def _prf(cand: set, truth: set) -> dict:
    tp = len(cand & truth)
    prec = tp / len(cand) if cand else float("nan")
    rec = tp / len(truth) if truth else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else (0.0 if truth else float("nan"))
    return {"n_candidate": len(cand), "n_reference": len(truth), "tp": tp,
            "precision": prec, "recall": rec, "f1": f1}


def score(candidate: Path, truth: Path, regions: Path, fasta: Path, chrom: str) -> dict:
    cand = _alleles(candidate, regions, fasta, chrom)
    ref = _alleles(truth, regions, fasta, chrom)
    all_ = _prf(cand, ref)
    snp = _prf({k for k in cand if _is_snp(k)}, {k for k in ref if _is_snp(k)})
    indel = _prf({k for k in cand if not _is_snp(k)}, {k for k in ref if not _is_snp(k)})
    cand_snps = [k for k in cand if _is_snp(k)]
    ti = sum((k[2], k[3]) in TRANSITIONS for k in cand_snps)
    tv = len(cand_snps) - ti
    return {**all_,
            "snp_precision": snp["precision"], "snp_recall": snp["recall"], "snp_f1": snp["f1"],
            "n_candidate_snp": snp["n_candidate"], "n_reference_snp": snp["n_reference"],
            "indel_precision": indel["precision"], "indel_recall": indel["recall"],
            "indel_f1": indel["f1"],
            "n_candidate_indel": indel["n_candidate"], "n_reference_indel": indel["n_reference"],
            "candidate_titv": ti / tv if tv else float("nan")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--regions", type=Path, required=True)
    ap.add_argument("--fasta", type=Path, required=True)
    ap.add_argument("--chrom", default="chr20")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    metrics = score(args.candidate, args.truth, args.regions, args.fasta, args.chrom)
    print(json.dumps(metrics, indent=2))
    if args.out:
        args.out.write_text(json.dumps(metrics, indent=2))
