#!/usr/bin/env bash
# Extra bwa mem tries per thread count on the files prepared by
# bwa_thread_check_e56d07e.sh, to size the crash rate. Appends nothing to the
# first summary; writes summary_extra.tsv.
set -uo pipefail
cd "$(dirname "$0")"
out="$PWD/results/fidelity_nonrna_e56d07e_claude-opus-5-5/giab_hg002_chr20_10_15mb/bwa_thread_check"
cd "$HOME/bwa_check"
printf "threads\ttry\texit_code\talignment_records\tseconds\n" > "$out/summary_extra.tsv"
for t in 8 16 12 7 6 4; do
  for k in 1 2 3 4 5; do
    s=$(date +%s)
    bwa mem -t "$t" chr20.fa r1.fq.gz r2.fq.gz > x.sam 2> "$out/extra_t${t}_try${k}.err"
    rc=$?
    printf "%s\t%s\t%s\t%s\t%s\n" "$t" "$k" "$rc" "$(grep -vc '^@' x.sam)" "$(( $(date +%s) - s ))" >> "$out/summary_extra.tsv"
  done
done
rm -f x.sam
cat "$out/summary_extra.tsv"
