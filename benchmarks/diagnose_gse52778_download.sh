#!/usr/bin/env bash
# Diagnosis outside the counted runs (task T-c206f991bf7c): run the three parts
# of the GSE52778 plan's download command by hand, one SRR run at a time,
#   prefetch X && fasterq-dump X --split-files && gzip X*.fastq
# A line is written to a log on the shared disk BEFORE each command and its
# exit code and elapsed seconds after it; each command's stdout+stderr is
# tee'd to the shared disk as it is produced. If the node resets, the log ends
# on the command that was running.
#
# Usage: diagnose_gse52778_download.sh <out_dir on shared disk> <SRR> [<SRR> ...]
# Needs a micromamba env "diag" holding sra-tools. Work dir: $HOME/diag_gse52778.
set -u
out="$(realpath -m "$1")"; shift
[ "$(free -g | awk '/^Mem:/{print $2}')" -ge 50 ] || { echo "[refuse] not a 64 GB node"; exit 2; }
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
MM="$HOME/bin/micromamba"
work="$HOME/diag_gse52778"; mkdir -p "$work" "$out"
log="$out/commands.log"
note() { printf '%s\t%s\n' "$(date -u +%FT%TZ)" "$*" >> "$log"; sync "$log" 2>/dev/null; }
state() { echo "uptime=$(uptime | sed 's/.*up *//; s/, *[0-9]* user.*//') mem_used_mb=$(free -m | awk '/^Mem:/{print $3}') home_used_gb=$(df -BG --output=used "$HOME" | tail -1 | tr -d ' G')"; }

run() {  # run <label> <command string>
  local label="$1" cmd="$2" t0 rc
  note "BEFORE $label :: $cmd :: $(state)"
  t0=$(date +%s)
  ( cd "$work" && "$MM" run -n diag bash -c "$cmd" ) 2>&1 | tee "$out/$label.out"
  rc=${PIPESTATUS[0]}
  note "AFTER  $label :: exit=$rc elapsed_s=$(( $(date +%s) - t0 )) :: $(state)"
  ( cd "$work" && ls -la --time-style=+%T . "${label%%.*}" 2>/dev/null ) > "$out/$label.files_after.txt"
  return "$rc"
}

note "START host=$(hostname) nproc=$(nproc) $(state) sra-tools=$("$MM" run -n diag fasterq-dump --version | tr -d '\n')"
for srr in "$@"; do
  run "$srr.1_prefetch" "prefetch $srr" \
    && run "$srr.2_fasterq_dump" "fasterq-dump $srr --split-files" \
    && run "$srr.3_gzip" "gzip $srr*.fastq"
  note "DONE $srr chain_exit=$?"
done
note "END $(state)"
