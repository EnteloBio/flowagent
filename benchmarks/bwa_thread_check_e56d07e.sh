#!/usr/bin/env bash
# bwa mem thread-count check outside FlowAgent, on real HG002 paired reads
# against GRCh38 chr20. Writes stderr per try and a summary TSV.
# Usage: bwa_thread_check_e56d07e.sh   (run inside the fidelity env)
set -uo pipefail
cd "$(dirname "$0")"
out="$PWD/results/fidelity_nonrna_e56d07e_claude-opus-5-5/giab_hg002_chr20_10_15mb/bwa_thread_check"
w="$HOME/bwa_check"
mkdir -p "$out" "$w"; cd "$w"
BAM=https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/data/AshkenazimTrio/HG002_NA24385_son/NIST_HiSeq_HG002_Homogeneity-10953946/NHGRI_Illumina300X_AJtrio_novoalign_bams/HG002.GRCh38.60x.1.bam

if [ ! -s chr20.fa.bwt ]; then
  curl -sSL https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr20.fa.gz | gunzip > chr20.fa
  bwa index chr20.fa 2> index.err
fi
if [ ! -s r1.fq.gz ]; then
  samtools view -b "$BAM" chr20:10000000-12000000 > region.bam
  samtools collate -u -O region.bam | samtools fastq -n -1 r1.fq.gz -2 r2.fq.gz -0 /dev/null -s /dev/null -
fi
pairs=$(( $(zcat r1.fq.gz | wc -l) / 4 ))
{
  echo "# nproc=$(nproc) uname_r=$(uname -r) bwa=$(bwa 2>&1 | grep -i version) read_pairs=$pairs date=$(date -u +%FT%TZ)"
  printf "threads\ttry\texit_code\talignment_records\tseconds\n"
} > "$out/summary.tsv"
for spec in 8:1 8:2 8:3 16:1 4:1; do
  t=${spec%:*}; k=${spec#*:}
  s=$(date +%s)
  bwa mem -t "$t" chr20.fa r1.fq.gz r2.fq.gz > "aln_t${t}_${k}.sam" 2> "$out/t${t}_try${k}.err"
  rc=$?
  n=$(grep -vc '^@' "aln_t${t}_${k}.sam")
  printf "%s\t%s\t%s\t%s\t%s\n" "$t" "$k" "$rc" "$n" "$(( $(date +%s) - s ))" | tee -a "$out/summary.tsv"
  rm -f "aln_t${t}_${k}.sam"
done
cat "$out/summary.tsv"
