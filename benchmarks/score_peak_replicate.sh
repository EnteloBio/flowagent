#!/usr/bin/env bash
# Score one archived peak-calling replicate and record its table row.
#
# Usage: score_peak_replicate.sh <case> <rep> <peak file relative to rep dir> \
#            <reference bed> <wall seconds> "<assay label>" [manual interventions]
#
# The peak file is named explicitly because output paths are chosen by the
# model. Candidate-choice rule, fixed before the replicates were scored:
#   ER      the peak caller's own narrowPeak output for the ChIP sample
#   ATAC    the set the plan labels high-confidence
#   SUZ12   the pooled-replicate set after the plan's own filters
set -euo pipefail
cd "$(dirname "$0")"
case_id="$1"; rep="$2"; peaks="$3"; ref="$4"; wall="$5"; assay="$6"; manual="${7:-0}"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
MM="$HOME/bin/micromamba"
# Set COMMIT when the same replicate number exists under more than one commit.
commit="${COMMIT:-$(cat results/fidelity_nonrna_*_claude-opus-5-5/"$case_id"/rep"$rep"/run/commit.txt)}"
base="results/fidelity_nonrna_${commit}_claude-opus-5-5"
dir="$base/$case_id/rep$rep"

cut -f1-3 "$dir/$peaks" > "$dir/candidate_peaks.bed"
echo "$peaks" > "$dir/candidate_source.txt"
"$MM" run -n fidelity python score_peak_fidelity.py "$dir/candidate_peaks.bed" "$ref" \
    --out "$dir/metrics.json" \
  | grep -E '"(n_candidate|n_reference|jaccard|precision|recall|f1|median_width_candidate)"'
python write_replicate_outcome.py "$dir" --assay "$assay" \
    --model-label "claude-opus-5-5 @ AC-openmodels $commit" \
    --wall-seconds "$wall" --manual-interventions "$manual" | cut -c1-260
python record_nonrna_fidelity_row.py "$case_id" --results-dir "$base" --subdir "rep$rep" \
    --tag "${commit}-claude-opus-5-5-rep${rep}" | cut -c1-80
