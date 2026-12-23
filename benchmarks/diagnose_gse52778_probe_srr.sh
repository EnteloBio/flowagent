#!/usr/bin/env bash
# Follow-up to diagnose_gse52778_download.sh, outside the counted runs: look at
# why `fasterq-dump <SRR> --split-files` exits 1 with no message for a run
# whose prefetch succeeded. Read-only on the .sra; output tee'd to the shared disk.
#
# Usage: diagnose_gse52778_probe_srr.sh <out_dir on shared disk> <failing SRR> <working SRR>
set -u
out="$(realpath -m "$1")"; bad="$2"; good="$3"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
MM="$HOME/bin/micromamba"
log="$out/probe_$bad.log"
cd "$HOME/diag_gse52778" || exit 1

p() {  # p <label> <command string>
  local lab="$1" cmd="$2" t0 rc
  echo "=== $(date -u +%FT%TZ) $lab :: $cmd" | tee -a "$log"
  t0=$(date +%s)
  "$MM" run -n diag bash -c "$cmd" 2>&1 | tee -a "$log" | tail -40
  rc=${PIPESTATUS[0]}
  echo "--- exit=$rc elapsed_s=$(( $(date +%s) - t0 ))" | tee -a "$log"
}

p leftover_tmp "ls -la fasterq.tmp* 2>&1 | head"
p rerun_plain "fasterq-dump $bad --split-files; echo fasterq-dump_rc=\$?; ls"
p rerun_verbose "fasterq-dump $bad --split-files -v -L debug; echo fasterq-dump_rc=\$?"
p info_bad "vdb-dump --info $bad"
p info_good "vdb-dump --info $good"
p validate_bad "vdb-validate $bad"
p columns_bad "vdb-dump -R 1-3 -C READ_LEN,READ_TYPE,READ_START,SPOT_LEN $bad"
p columns_good "vdb-dump -R 1-3 -C READ_LEN,READ_TYPE,READ_START,SPOT_LEN $good"
p fastq_dump_first10 "fastq-dump -X 10 --split-files -O probe_fd $bad; echo fastq-dump_rc=\$?; ls -la probe_fd; head -4 probe_fd/*"
p limits "ulimit -a; df -h . /tmp | cat; nproc"
