#!/usr/bin/env bash
# Clean re-run on main 850dbe9 (RNA-seq cases; copy of run_clean_replicate_e56d07e.sh with only EXPECT changed, which also sets the destination directory): run one repeat of
# one fidelity case on a CPU node and archive its small outputs. Adapted from
# run_hg002_cpunode.sh; changes are the destination names, the commit check,
# the gzip test and the generic case arguments. The generated plan is never
# edited and nothing is resumed. Large node-local files are left in place for
# scoring and removed afterwards with `rm -rf $HOME/clean_<case>_r<N>`.
#
# Usage: run_clean_replicate_e56d07e.sh <group> <cases.yaml> <case_id> <N> <timeout_hours> <score|noscore>
#   group: fidelity_nonrna | fidelity_rna
set -uo pipefail
cd "$(dirname "$0")"

GROUP="$1"; CASES="$2"; CASE="$3"; N="$4"; TMO="$5"; SCORE="$6"
MODEL=claude-opus-5-5
EXPECT=850dbe9
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
MM="$HOME/bin/micromamba"

commit="$(git rev-parse --short HEAD)"
branch="$(git branch --show-current)"
if [ "$commit" != "$EXPECT" ] || [ "$branch" != "main" ]; then
  echo "[refuse] checkout is $branch@$commit, expected main@$EXPECT"; exit 2; fi
base="$HOME/clean_${CASE}_r${N}"
work="$base/fidelity_runs/${CASE}__${MODEL}__rep0"
dest="results/${GROUP}_${EXPECT}_${MODEL}/${CASE}/rep${N}"
if [ -e "$dest/run/run.log" ] || [ -e "$base" ]; then echo "[refuse] run $N already exists"; exit 1; fi
mkdir -p "$dest/run"

noscore=(); [ "$SCORE" = "noscore" ] && noscore=(--no-score)
echo "[start] $CASE run $N commit $commit branch $branch host $(hostname) nproc $(nproc) $(date -u +%FT%TZ)" | tee "$dest/run/driver_stdout.txt"
monpid=""
if [ "$GROUP" = "fidelity_rna" ]; then   # read-only sampler, see run_monitor.sh
  bash run_monitor.sh "$work" "$dest" 60 & monpid=$!
  trap '[ -n "$monpid" ] && kill "$monpid" 2>/dev/null' EXIT
fi
LLM_PROVIDER=anthropic LLM_MODEL="$MODEL" "$MM" run -n fidelity \
  python bench_fidelity_run.py --cases "$CASES" \
  --case "$CASE" --model "$MODEL" --results-base "$base" "${noscore[@]}" \
  --timeout-hours "$TMO" 2>&1 | grep -v -i "api_key" | tee -a "$dest/run/driver_stdout.txt" \
  | grep --line-buffered -E "\[run\]|\[done\]"
[ -n "$monpid" ] && kill "$monpid" 2>/dev/null

cp "$work/run.log" "$work/prompt.txt" "$dest/run/" 2>/dev/null
cp -r "$work/flowagent_output/Unnamed_Workflow" "$dest/run/flowagent_output" 2>/dev/null \
  || cp -r "$work/flowagent_output" "$dest/run/flowagent_output" 2>/dev/null
echo "$commit" > "$dest/run/commit.txt"
[ -d "$base/fidelity" ] && cp -r "$base/fidelity" "$dest/run/driver_score"
cp "$base/fidelity_runs/_driver.log" "$dest/run/" 2>/dev/null
( cd "$work" && find . -type f -size -60M -not -path "./flowagent_output/*" \
    -not -name "abundance.tsv" -not -name "*.h5" -not -name "run.log" \
    \( -name "*.R" -o -name "*.r" -o -name "*.sh" -o -name "*sample*.txt" \
       -o -name "*.log" -o -name "*.vcf.gz" -o -name "*.vcf.gz.tbi" -o -name "*.vcf.gz.csi" -o -name "*.vcf" \
       -o -name "*flagstat*" -o -name "*.stats.txt" -o -name "*metrics*.txt" \
       -o -name "*deseq2*" -o -name "*DESeq2*" -o -name "*.csv" -o -name "*.tsv" \
       -o -name "run_info.json" -o -name "*.kallisto.log" \) -print0 2>/dev/null \
    | xargs -0 -r cp --parents -t "$OLDPWD/$dest" )

# Test every downloaded FASTQ before anything is deleted.
cp "$base/fidelity_runs/_driver_summary.json" "$dest/run/" 2>/dev/null
( cd "$work" && find . \( -name "*.fastq.gz" -o -name "*.fq.gz" \) -print0 2>/dev/null \
    | while IFS= read -r -d '' f; do
        if gzip -t "$f" 2>/dev/null; then s=ok; else s=DAMAGED; fi
        printf '%s\t%s\t%s\n' "$s" "$(stat -c %s "$f")" "$f"
      done ) > "$dest/run/gzip_test.tsv"
( cd "$work" && find . \( -name "*.fastq" -o -name "*.fq" -o -name "*.sra" \) -printf 'uncompressed_or_sra\t%s\t%p\n' 2>/dev/null ) >> "$dest/run/gzip_test.tsv"
echo "gzip test: $(grep -c '^ok' "$dest/run/gzip_test.tsv") ok, $(grep -c '^DAMAGED' "$dest/run/gzip_test.tsv") damaged"

grep -v OPENAI "$work/run.log" | grep -E "Workflow (completed|failed)" | tail -3 | cut -c1-200
echo "recovered: $(grep -c 'recovered successfully via LLM' "$work/run.log")"
grep -o 'bwa mem[^|>]*' "$dest/run/flowagent_output/workflow.json" 2>/dev/null | cut -c1-200
echo "[end] $CASE run $N $(date -u +%FT%TZ) work=$work"
