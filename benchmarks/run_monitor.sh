#!/usr/bin/env bash
# Read-only sampler for a running fidelity repeat. Every INTERVAL seconds it
# appends one line of machine state to <dest>/run/monitor.tsv on the shared
# filesystem and refreshes copies of the run log and the generated plan there,
# so a node reset leaves evidence. It never writes to the run directory and
# never signals any process.
#
# Usage: run_monitor.sh <node-local cell dir> <archive rep dir> [interval_seconds=60]
#   e.g. run_monitor.sh "$HOME/clean_gse52778_dex_de_r1/fidelity_runs/gse52778_dex_de__claude-opus-5-5__rep0" \
#          results/fidelity_rna_e56d07e_claude-opus-5-5/gse52778_dex_de/rep1 &
# Stop it with `kill <pid>` after the driver returns (the runner does this).
set -u
work="$1"; dest="$2"; INTERVAL="${3:-60}"
mkdir -p "$dest/run/live"
out="$dest/run/monitor.tsv"
[ -s "$out" ] || printf "utc\tmem_total_mb\tmem_used_mb\tmem_free_mb\tmem_available_mb\tshmem_mb\ttmp_used_mb\thome_used_gb\thome_avail_gb\twork_gb\tload1\tn_procs\ttop_rss_mb\ttop_rss_cmd\tlast_step\n" > "$out"
while true; do
  read -r mt mu mf ms ma < <(free -m | awk '/^Mem:/{print $2, $3, $4, $5, $7}')
  tmp=$(du -sm /tmp 2>/dev/null | cut -f1)
  read -r hu ha < <(df -BG --output=used,avail "$HOME" | tail -1 | tr -d 'G')
  wg=$(du -s -BG "$work" 2>/dev/null | cut -f1 | tr -d 'G')
  l1=$(cut -d' ' -f1 /proc/loadavg)
  np=$(ps -e --no-headers | wc -l)
  top=$(ps -eo rss=,args= --sort=-rss | head -1 | awk '{printf "%d\t", $1/1024; $1=""; print substr($0, 2, 120)}')
  step=$(grep -a "Executing step:" "$work/run.log" 2>/dev/null | tail -1 | sed 's/.*Executing step: //')
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$(date -u +%FT%TZ)" "$mt" "$mu" "$mf" "$ma" "$ms" "${tmp:-NA}" "$hu" "$ha" "${wg:-NA}" "$l1" "$np" "$top" "${step:-NA}" >> "$out"
  cp "$work/run.log" "$dest/run/live/run.log" 2>/dev/null
  find "$work/flowagent_output" -name "workflow.json" -exec cp {} "$dest/run/live/workflow.json" \; 2>/dev/null
  sleep "$INTERVAL"
done
