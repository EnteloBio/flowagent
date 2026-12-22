#!/usr/bin/env bash
# Run extra replicates of the non-RNA fidelity cases, one at a time.
#
# Usage: run_nonrna_replicates.sh <model> <round> [<round> ...]
#   e.g. run_nonrna_replicates.sh claude-opus-5-5 1 2
#
# Each (case, round) runs in its own node-local directory under
# $HOME/fidelity_<model>_r<round>/. After a run, small outputs (logs, plan,
# peak files, VCFs, QC text) are copied to
# benchmarks/results/fidelity_nonrna_<commit>_<model>/<case>/rep<round>/ and
# the large inputs are deleted. The plan is never edited here. Scoring is a
# separate step because output paths are chosen by the model.
set -uo pipefail
cd "$(dirname "$0")"

MODEL="$1"; shift
# Set CASES in the environment to run a subset, e.g. CASES=atac_monocyte_runs.
CASES="${CASES:-giab_hg002_chr20_10_15mb er_chip_gsm798425_runs atac_monocyte_runs encsr000euq_suz12_h1}"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
MM="$HOME/bin/micromamba"

for round in "$@"; do
  for case in $CASES; do
    commit="$(git rev-parse --short HEAD)"
    base="$HOME/fidelity_${MODEL}_r${round}"
    work="$base/fidelity_runs/${case}__${MODEL}__rep0"
    dest="results/fidelity_nonrna_${commit}_${MODEL}/${case}/rep${round}"
    if [ -e "$dest/run/run.log" ]; then echo "[skip] $case round $round: already archived"; continue; fi

    echo "[start] $case round $round commit $commit $(date -u +%FT%TZ)"
    LLM_PROVIDER=anthropic LLM_MODEL="$MODEL" "$MM" run -n fidelity \
      python bench_fidelity_run.py --cases config/fidelity_cases_nonrna.yaml \
      --case "$case" --model "$MODEL" --results-base "$base" --no-score \
      --timeout-hours 20 2>&1 | grep --line-buffered -E "\[run\]|\[done\]"

    mkdir -p "$dest/run"
    cp "$work/run.log" "$work/prompt.txt" "$dest/run/" 2>/dev/null
    cp -r "$work/flowagent_output/Unnamed_Workflow" "$dest/run/flowagent_output" 2>/dev/null
    echo "$commit" > "$dest/run/commit.txt"
    ( cd "$work" && find results -type f -size -60M \
        \( -name "*Peak" -o -name "*.bed" -o -name "*_peaks.xls" -o -name "*.vcf.gz" \
           -o -name "*.vcf.gz.tbi" -o -name "*.vcf.gz.csi" -o -name "*.vcf" \
           -o -name "*.bowtie2.log" -o -name "*flagstat*" -o -name "*.stats.txt" \
           -o -name "frip.tsv" \) -print0 2>/dev/null \
        | xargs -0 -r cp --parents -t "$OLDPWD/$dest" )
    grep -v OPENAI "$work/run.log" | grep -E "Workflow (completed|failed)|answers the request|NOT MET|does not answer" | tail -3 | cut -c1-200

    # Test every downloaded FASTQ before it is deleted, so input integrity is
    # measured and not inferred afterwards.
    ( cd "$work" && find . -name "*.fastq.gz" -not -path "./results/*" -print0 2>/dev/null \
        | while IFS= read -r -d '' f; do
            if gzip -t "$f" 2>/dev/null; then s=ok; else s=DAMAGED; fi
            printf '%s\t%s\t%s\n' "$s" "$(stat -c %s "$f")" "$f"
          done ) > "$dest/run/gzip_test.tsv"
    cat "$dest/run/gzip_test.tsv"

    # Keep the small variant-calling directory in case a resume is needed.
    if [ "$case" != "giab_hg002_chr20_10_15mb" ]; then rm -rf "$work/raw_data" "$work/results" "$work/data"; fi
    echo "[end] $case round $round $(date -u +%FT%TZ) disk: $(df -h "$HOME" | tail -1 | awk '{print $4}') free"
  done
done
