#!/usr/bin/env bash
# Diagnosis outside FlowAgent, follow-up to diagnose_gse152418_reset.sh: find
# which form of the FASTQ conversion precedes a sandbox reset. Every command is
# announced on the shared disk before it starts, and its exit code after it.
# Order: conversions expected to be safe first, the plan's form last.
#
# Usage: diagnose_fasterq_dump_reset.sh <log on shared disk> <SRR> [n default tries=6]
set -u
LOG="$1"; SRR="$2"; NDEF="${3:-6}"
if [ "$(free -g | awk '/^Mem:/{print $2}')" -lt 50 ]; then echo "[refuse] not a 64 GB CPU node"; exit 3; fi
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
MM="$HOME/bin/micromamba"
D="$(dirname "$LOG")"
say() { printf '%s\tuptime=%s\tmem_used_mb=%s\thome_used=%s\t%s\n' "$(date -u +%FT%TZ)" \
  "$(cut -d' ' -f1 /proc/uptime)" "$(free -m | awk '/^Mem:/{print $3}')" \
  "$(df -h --output=used "$HOME" | tail -1 | tr -d ' ')" "$*" >> "$LOG"; sync; }

if [ ! -x "$MM" ]; then
  mkdir -p "$HOME/bin"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$HOME" bin/micromamba
fi
say "BEGIN create env diag"
"$MM" create -y -n diag -c conda-forge -c bioconda sra-tools entrez-direct > /dev/null 2>&1
say "END create env rc=$? fasterq-dump=$("$MM" run -n diag fasterq-dump --version | tr -d '\n')"
mkdir -p "$HOME/diag_fqd" && cd "$HOME/diag_fqd"
say "BEGIN prefetch $SRR"
"$MM" run -n diag prefetch "$SRR" > /dev/null 2>&1
say "END prefetch $SRR rc=$? size=$(du -sh "$SRR" 2>/dev/null | cut -f1)"

run() {  # run <tag> <command...>
  tag="$1"; shift
  rm -rf out fasterq.tmp.*; mkdir -p out
  say "BEGIN $tag: $*"
  "$MM" run -n diag "$@" > "$D/$tag.out" 2> "$D/$tag.err"
  rc=$?
  say "END $tag rc=$rc files=$(ls out | tr '\n' ' ') bytes=$(du -sb out | cut -f1) err_bytes=$(wc -c < "$D/$tag.err") tmpdirs=$(ls -d fasterq.tmp.* 2>/dev/null | wc -l)"
}

run fastq_dump_legacy fastq-dump --split-files -O out "$SRR"
for k in 1 2 3; do run "fqd_threads1_try$k" fasterq-dump "$SRR" --split-files --threads 1 -O out; done
for k in 1 2 3; do run "fqd_threads2_try$k" fasterq-dump "$SRR" --split-files --threads 2 -O out; done
for k in $(seq 1 "$NDEF"); do run "fqd_default_try$k" fasterq-dump "$SRR" --split-files -O out; done
say "DONE"
