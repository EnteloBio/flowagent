#!/usr/bin/env bash
# Run one HG002 replicate on a separate CPU node and archive its small outputs.
# The generated plan is never edited and nothing is resumed.
#
# Usage: run_hg002_cpunode.sh <N>
set -uo pipefail
cd "$(dirname "$0")"

N="$1"
MODEL=claude-opus-5-5
CASE=giab_hg002_chr20_10_15mb
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
MM="$HOME/bin/micromamba"

commit="$(git rev-parse --short HEAD)"
branch="$(git branch --show-current)"
base="$HOME/fidelity_cpunode_r${N}"
work="$base/fidelity_runs/${CASE}__${MODEL}__rep0"
dest="results/fidelity_nonrna_c3f0584_${MODEL}/${CASE}/cpunode_rep${N}"
if [ -e "$dest/run/run.log" ] || [ -e "$base" ]; then echo "[refuse] run $N already exists"; exit 1; fi

echo "[start] run $N commit $commit branch $branch host $(hostname) nproc $(nproc) $(date -u +%FT%TZ)"
LLM_PROVIDER=anthropic LLM_MODEL="$MODEL" "$MM" run -n fidelity \
  python bench_fidelity_run.py --cases config/fidelity_cases_nonrna.yaml \
  --case "$CASE" --model "$MODEL" --results-base "$base" --no-score \
  --timeout-hours 4 2>&1 | grep --line-buffered -E "\[run\]|\[done\]"

mkdir -p "$dest/run"
cp "$work/run.log" "$work/prompt.txt" "$dest/run/" 2>/dev/null
cp -r "$work/flowagent_output/Unnamed_Workflow" "$dest/run/flowagent_output" 2>/dev/null
echo "$commit" > "$dest/run/commit.txt"
( cd "$work" && find results -type f -size -60M \
    \( -name "*.vcf.gz" -o -name "*.vcf.gz.tbi" -o -name "*.vcf.gz.csi" -o -name "*.vcf" \
       -o -name "*flagstat*" -o -name "*.stats.txt" -o -name "*metrics*.txt" \) -print0 2>/dev/null \
    | xargs -0 -r cp --parents -t "$OLDPWD/$dest" )
grep -v OPENAI "$work/run.log" | grep -E "Workflow (completed|failed)" | tail -3 | cut -c1-200
echo "recovered: $(grep -c 'recovered successfully via LLM' "$work/run.log")"
grep -o 'bwa mem[^|>]*' "$work/flowagent_output/Unnamed_Workflow/workflow.json" | cut -c1-200
echo "[end] run $N $(date -u +%FT%TZ)"
