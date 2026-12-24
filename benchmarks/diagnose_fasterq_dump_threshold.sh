#!/usr/bin/env bash
# Diagnosis outside FlowAgent, third pass: at which --threads value does
# fasterq-dump stop working on this node? Lowest first, logging to the shared
# disk before each command. Usage:
#   diagnose_fasterq_dump_threshold.sh <log on shared disk> <SRR> "<thread counts>" [tries=3]
set -u
LOG="$1"; SRR="$2"; THREADS="$3"; TRIES="${4:-3}"
if [ "$(free -g | awk '/^Mem:/{print $2}')" -lt 50 ]; then echo "[refuse] not a 64 GB CPU node"; exit 3; fi
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
MM="$HOME/bin/micromamba"
D="$(dirname "$LOG")"
say() { printf '%s\tuptime=%s\tmem_used_mb=%s\t%s\n' "$(date -u +%FT%TZ)" \
  "$(cut -d' ' -f1 /proc/uptime)" "$(free -m | awk '/^Mem:/{print $3}')" "$*" >> "$LOG"; sync; }
if [ ! -x "$MM" ]; then
  mkdir -p "$HOME/bin"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$HOME" bin/micromamba
fi
if [ ! -d "$MAMBA_ROOT_PREFIX/envs/diag" ]; then
  say "BEGIN create env diag"
  "$MM" create -y -n diag -c conda-forge -c bioconda sra-tools entrez-direct > /dev/null 2>&1
  say "END create env rc=$?"
fi
mkdir -p "$HOME/diag_fqd" && cd "$HOME/diag_fqd"
if [ ! -d "$SRR" ]; then
  say "BEGIN prefetch $SRR"
  "$MM" run -n diag prefetch "$SRR" > /dev/null 2>&1
  say "END prefetch $SRR rc=$?"
fi
for t in $THREADS; do
  for k in $(seq 1 "$TRIES"); do
    rm -rf out fasterq.tmp.*; mkdir -p out
    say "BEGIN fasterq-dump $SRR --split-files --threads $t try $k"
    "$MM" run -n diag fasterq-dump "$SRR" --split-files --threads "$t" -O out > /dev/null 2> "$D/fqd_t${t}_try${k}.err"
    rc=$?
    say "END threads=$t try=$k rc=$rc files=$(ls out | tr '\n' ' ') bytes=$(du -sb out | cut -f1) err_bytes=$(wc -c < "$D/fqd_t${t}_try${k}.err")"
  done
done
say "DONE threads: $THREADS"
