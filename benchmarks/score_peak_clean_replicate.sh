#!/usr/bin/env bash
# Score one archived peak-calling repeat of the clean re-run on e56d07e and
# write metrics.json and outcome.json (schema: CLEAN_RERUN_PROTOCOL.md).
#
# Usage: score_peak_clean_replicate.sh <case> <rep> <peak file relative to rep dir> \
#            <reference bed> <wall seconds> "<assay label>"
#
# The peak file is named explicitly because output paths are chosen by the
# model. Candidate-choice rule, fixed before any repeat was scored (unchanged
# from the earlier runs):
#   ER      the peak caller's own narrowPeak output for the ChIP sample
#   ATAC    the set the plan labels high-confidence
#   SUZ12   the pooled-replicate set after the plan's own filters
set -euo pipefail
cd "$(dirname "$0")"
case_id="$1"; rep="$2"; peaks="$3"; ref="$4"; wall="$5"; assay="$6"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
dir="results/fidelity_nonrna_e56d07e_claude-opus-5-5/$case_id/rep$rep"

cut -f1-3 "$dir/$peaks" > "$dir/candidate_peaks.bed"
"$HOME/bin/micromamba" run -n fidelity python score_peak_fidelity.py "$dir/candidate_peaks.bed" "$ref" \
    --out "$dir/metrics.json" \
  | grep -E '"(n_candidate|n_reference|jaccard|precision|recall|f1|median_width_candidate)"'
python3 - "$dir" "$case_id" "$rep" "$peaks" "$wall" "$assay" <<'EOF'
import json, sys
from pathlib import Path
d, case_id, rep, peaks, wall, assay = Path(sys.argv[1]), *sys.argv[2:]
log = (d / "run/run.log").read_text(errors="replace")
steps = json.loads((d / "run/flowagent_output/workflow.json").read_text())["steps"]
if "Workflow completed successfully" not in log:
    raise SystemExit("run did not complete: write its outcome by hand with the failure reason")
outcome = {
    "case_id": case_id, "assay": assay, "replicate": int(rep), "model": "claude-opus-5-5",
    "commit": (d / "run/commit.txt").read_text().strip(), "machine": "workspace CPU machine (8 vCPU)",
    "run_status": "completed", "failed_step": None, "failure_reason": None,
    "n_manual_interventions": 0, "wall_seconds": float(wall), "n_steps_planned": len(steps),
    "n_steps_recovered": log.count("recovered successfully via LLM"), "candidate_path": peaks,
}
(d / "outcome.json").write_text(json.dumps(outcome, indent=1) + "\n")
print(json.dumps(outcome))
EOF
