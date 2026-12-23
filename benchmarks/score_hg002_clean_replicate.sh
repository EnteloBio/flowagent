#!/usr/bin/env bash
# Score one archived HG002 clean-rerun repeat and write metrics.json and
# outcome.json. Same scorer and inputs as the earlier runs: GIAB v4.2.1 truth,
# high-confidence regions inside chr20:10-15 Mb, the run's own chr20 FASTA.
# Usage (inside the fidelity env): score_hg002_clean_replicate.sh <N> <vcf path relative to rep dir> <fasta>
set -euo pipefail
cd "$(dirname "$0")"
N="$1"; VCF="$2"; FASTA="$3"
CASE=giab_hg002_chr20_10_15mb
rep="results/fidelity_nonrna_e56d07e_claude-opus-5-5/$CASE/rep$N"
cand="$rep/$VCF"
echo "sample: $(bcftools query -l "$cand")  contigs: $(bcftools query -f '%CHROM\n' "$cand" | sort -u | tr '\n' ' ')"
echo "records: $(bcftools view -H "$cand" | wc -l)  first/last pos: $(bcftools query -f '%POS\n' "$cand" | sed -n '1p;$p' | tr '\n' ' ')"
echo "site md5: $(bcftools query -f '%CHROM\t%POS\t%REF\t%ALT\n' "$cand" | md5sum | cut -d' ' -f1)"
python score_vcf_fidelity.py "$cand" --truth references/giab_na12878_chr20_truth.vcf.gz \
  --regions references/giab_hg002_chr20_10-15Mb_highconf.bed --fasta "$FASTA" \
  --chrom chr20 --out "$rep/metrics.json"
python write_clean_outcome.py "$rep" --case-id "$CASE" --assay "Germline variant calling" \
  --replicate "$N" --candidate-path "$VCF"
