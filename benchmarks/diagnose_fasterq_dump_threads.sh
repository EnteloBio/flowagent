#!/usr/bin/env bash
# Diagnosis outside FlowAgent: run fasterq-dump --split-files on one prefetched
# run with different thread counts and record exit code, time, output files and
# stderr size. Uses the `diag` env and the files left by
# diagnose_gse152418_reset.sh.
# Usage: diagnose_fasterq_dump_threads.sh <out dir on shared disk> <SRR> [tries per setting=1]
set -u
D="$1"; SRR="$2"; TRIES="${3:-1}"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
MM="$HOME/bin/micromamba"
cd "$HOME/diag_gse152418/raw_data" || exit 1
rm -rf fasterq.tmp.*
for opt in "" "--threads 1" "--threads 2" "--threads 4" "--threads 6" "--threads 8" "--threads 16"; do
  for k in $(seq 1 "$TRIES"); do
    tag="$(echo "default${opt}" | tr -d ' -')_try${k}"
    s=$(date +%s)
    "$MM" run -n diag fasterq-dump "$SRR" --split-files $opt -O "out_$tag" > "$D/fqd_${SRR}_$tag.out" 2> "$D/fqd_${SRR}_$tag.err"
    rc=$?
    e=$(date +%s)
    printf "%s\t%s\topt=[%s]\ttry=%s\trc=%s\tsec=%s\tfiles=%s\tbytes=%s\terr_bytes=%s\n" "$(date -u +%FT%TZ)" "$SRR" "$opt" "$k" "$rc" \
      "$(expr "$e" - "$s")" "$(ls "out_$tag" 2>/dev/null | tr '\n' ' ')" "$(du -sb "out_$tag" 2>/dev/null | cut -f1)" \
      "$(wc -c < "$D/fqd_${SRR}_$tag.err")" | tee -a "$D/fasterq_dump_probe.tsv"
    rm -rf "out_$tag" fasterq.tmp.*
  done
done
