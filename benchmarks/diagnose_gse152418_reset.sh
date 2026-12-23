#!/usr/bin/env bash
# Diagnosis outside FlowAgent: run the first commands of the GSE152418 plan by
# hand, one at a time, writing a line to the shared disk before and after each,
# so that if the node's sandbox restarts the last line names the command.
#
# Usage: diagnose_gse152418_reset.sh <log on shared disk> [n_runs]
set -u
LOG="$1"; NRUNS="${2:-2}"
# Only on a dedicated CPU node (64 GB). The shared workspace machine has 16 GB
# and other agents' runs; commands fall back to it when a node disappears.
if [ "$(free -g | awk '/^Mem:/{print $2}')" -lt 50 ]; then
  echo "[refuse] this is not a 64 GB CPU node (hostname $(hostname), $(free -g | awk '/^Mem:/{print $2}') GB RAM)"; exit 3
fi
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
MM="$HOME/bin/micromamba"
say() { printf '%s\tuptime=%s\tmem_used_mb=%s\thome_used=%s\t%s\n' "$(date -u +%FT%TZ)" \
  "$(cut -d' ' -f1 /proc/uptime)" "$(free -m | awk '/^Mem:/{print $3}')" \
  "$(df -h --output=used "$HOME" | tail -1 | tr -d ' ')" "$*" >> "$LOG"; sync; }

if [ ! -x "$MM" ]; then
  mkdir -p "$HOME/bin"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$HOME" bin/micromamba
fi
say "BEGIN create env diag (sra-tools, entrez-direct)"
"$MM" create -y -n diag -c conda-forge -c bioconda sra-tools entrez-direct > /dev/null 2>&1
say "END create env rc=$?"

mkdir -p "$HOME/diag_gse152418/raw_data" && cd "$HOME/diag_gse152418/raw_data"
say "BEGIN esearch|elink|efetch runinfo"
"$MM" run -n diag bash -c "esearch -db gds -query 'GSE152418[Accession]' | elink -target sra | efetch -format runinfo > GSE152418_runinfo.csv"
say "END runinfo rc=$? rows=$(wc -l < GSE152418_runinfo.csv)"
tail -n +2 GSE152418_runinfo.csv | cut -d',' -f1 | grep -E '^(SRR|ERR|DRR)[0-9]+$' | sort -u > GSE152418_srr_ids.txt
say "ids=$(wc -l < GSE152418_srr_ids.txt) first=$(head -1 GSE152418_srr_ids.txt)"
cp GSE152418_runinfo.csv "$(dirname "$LOG")/GSE152418_runinfo.csv" 2>/dev/null

for srr in $(head -n "$NRUNS" GSE152418_srr_ids.txt); do
  say "BEGIN prefetch $srr"
  "$MM" run -n diag prefetch "$srr" > /dev/null 2>&1
  say "END prefetch $srr rc=$? size=$(du -sh "$srr" 2>/dev/null | cut -f1)"
  say "BEGIN fasterq-dump $srr --split-files"
  "$MM" run -n diag fasterq-dump "$srr" --split-files > /dev/null 2>&1
  say "END fasterq-dump $srr rc=$? files=$(ls ${srr}*.fastq 2>/dev/null | tr '\n' ' ')"
  say "BEGIN gzip $srr"
  gzip ${srr}*.fastq
  say "END gzip $srr rc=$?"
done
say "DONE"
