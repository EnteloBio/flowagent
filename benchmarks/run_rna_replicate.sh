#!/usr/bin/env bash
# Run one RNA-seq fidelity replicate on a CPU node and archive its small outputs.
# The generated plan is never edited and nothing is resumed.
#
# Usage: run_rna_replicate.sh <case_id> <N>
#
# The run lives in $HOME/fidelity_rna_<case>_r<N>/ (node-local). Small outputs go
# to results/fidelity_rna_<commit>_<model>/<case>/rep<N>/. The large inputs are
# left in place for inspection; delete the node-local directory before the next
# run. outcome.json is written separately by write_rna_outcome.py.
set -uo pipefail
cd "$(dirname "$0")"

CASE="$1"; N="$2"
MODEL=claude-opus-5-5
EXPECTED=850dbe9
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
MM="$HOME/bin/micromamba"

# Only on a dedicated CPU node (64 GB). Commands fall back to the shared 16 GB
# workspace machine when a node disappears; never start a run there.
if [ "$(free -g | awk '/^Mem:/{print $2}')" -lt 50 ]; then
  echo "[refuse] this is not a 64 GB CPU node ($(free -g | awk '/^Mem:/{print $2}') GB RAM)"; exit 3
fi
commit="$(git rev-parse --short HEAD)"
branch="$(git branch --show-current)"
if [ "$commit" != "$EXPECTED" ] || [ "$branch" != "main" ]; then
  echo "[refuse] checkout is $branch@$commit, expected main@$EXPECTED"; exit 2
fi
base="$HOME/fidelity_rna_${CASE}_r${N}"
work="$base/fidelity_runs/${CASE}__${MODEL}__rep0"
dest="results/fidelity_rna_${commit}_${MODEL}/${CASE}/rep${N}"
if [ -e "$dest/run/run.log" ] || [ -e "$base" ]; then echo "[refuse] $CASE rep $N already exists"; exit 1; fi

echo "[start] $CASE rep $N commit $commit host $(hostname) nproc $(nproc) $(date -u +%FT%TZ) disk free $(df -h "$HOME" | tail -1 | awk '{print $4}')"
# Read-only sampler (memory, disk, current step); see run_monitor.sh.
bash run_monitor.sh "$work" "$dest" 60 & monpid=$!
trap 'kill "$monpid" 2>/dev/null' EXIT
LLM_PROVIDER=anthropic LLM_MODEL="$MODEL" "$MM" run -n fidelity \
  python bench_fidelity_run.py --cases config/fidelity_cases.yaml \
  --case "$CASE" --model "$MODEL" --results-base "$base" --no-score \
  --timeout-hours 24 2>&1 | grep --line-buffered -E "\[run\]|\[done\]|\[timeout\]|\[error\]"
kill "$monpid" 2>/dev/null

mkdir -p "$dest/run"
cp "$work/run.log" "$work/prompt.txt" "$dest/run/" 2>/dev/null
cp "$base/fidelity_runs/_driver_summary.json" "$dest/run/" 2>/dev/null
cp -r "$work/flowagent_output" "$dest/run/flowagent_output" 2>/dev/null
echo "$commit" > "$dest/run/commit.txt"

# Small result files: DE tables, R scripts, sample sheets, kallisto run info and logs.
( cd "$work" && find . -type f -size -30M \
    -not -path "./flowagent_output/*" -not -name "abundance.tsv" -not -name "*.h5" \
    \( -name "*.csv" -o -name "*.tsv" -o -name "*.R" -o -name "*.r" -o -name "*.Rmd" \
       -o -name "run_info.json" -o -name "*.log" -o -name "*sample*.txt" -o -name "*.sh" \
       -o -name "*design*" -o -name "*metadata*" \) \
    -not -name "run.log" -print0 2>/dev/null \
    | xargs -0 -r cp --parents -t "$OLDPWD/$dest" )

# Test every downloaded FASTQ before anything is deleted.
( cd "$work" && find . \( -name "*.fastq.gz" -o -name "*.fq.gz" -o -name "*.fastq" -o -name "*.fq" \) -print0 2>/dev/null \
    | while IFS= read -r -d '' f; do
        case "$f" in
          *.gz) if gzip -t "$f" 2>/dev/null; then s=ok; else s=DAMAGED; fi ;;
          *)    s=uncompressed ;;
        esac
        printf '%s\t%s\t%s\n' "$s" "$(stat -c %s "$f")" "$f"
      done ) > "$dest/run/gzip_test.tsv"
echo "fastq files: $(wc -l < "$dest/run/gzip_test.tsv"); by status: $(cut -f1 "$dest/run/gzip_test.tsv" | sort | uniq -c | tr '\n' ' ')"

grep -v OPENAI "$work/run.log" | grep -E "Workflow (completed|failed)|answers the request|NOT MET|does not answer" | tail -3 | cut -c1-200
echo "recovered: $(grep -c 'recovered successfully via LLM' "$work/run.log")"
( cd "$work" && find . -iname "*deseq2*results*" -o -iname "*results*.csv" | head -20 )
echo "[end] $CASE rep $N $(date -u +%FT%TZ) work dir size $(du -sh "$base" | cut -f1)"
