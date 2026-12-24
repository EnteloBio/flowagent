"""Write outcome.json (clean re-run schema, CLEAN_RERUN_PROTOCOL.md) for one
archived replicate.

    python write_clean_outcome.py <rep_dir> --case-id ID --assay "..." --replicate N \
        [--candidate-path PATH] [--failed-step NAME] [--failure-reason "..."]

Completion, recovery count and step count are read from the archived run log
and plan; wall time and return code from the archived driver summary. A run is
"completed" only if FlowAgent logged completion, the driver returned 0 and a
candidate file was located. The failed step and reason are passed in after
reading the log.
"""
import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rep_dir", type=Path)
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--assay", required=True)
    ap.add_argument("--replicate", type=int, required=True)
    ap.add_argument("--candidate-path", default=None)
    ap.add_argument("--failed-step", default=None)
    ap.add_argument("--failure-reason", default=None)
    ap.add_argument("--machine-failure", action="store_true",
                    help="Protocol rule 7: the attempt stopped for a cause that "
                         "belongs to the platform, shown outside FlowAgent")
    args = ap.parse_args()

    run = args.rep_dir / "run"
    log = (run / "run.log").read_text(errors="replace")
    plans = sorted((run / "flowagent_output").glob("**/workflow.json"))
    n_steps = len(json.loads(plans[0].read_text())["steps"]) if plans else 0
    summary = json.loads((run / "_driver_summary.json").read_text())["results"][0]
    completed = ("Workflow completed successfully" in log
                 and summary["returncode"] == 0
                 and args.candidate_path is not None)
    if not completed and not args.failure_reason:
        raise SystemExit("a failed run needs --failure-reason")

    outcome = {
        "case_id": args.case_id,
        "assay": args.assay,
        "replicate": args.replicate,
        "model": "claude-opus-5-5",
        "commit": (run / "commit.txt").read_text().strip(),
        "machine": "CPU node cpu-16c64g",
        "run_status": ("completed" if completed
                       else "machine_failure" if args.machine_failure else "failed"),
        "failed_step": None if completed else args.failed_step,
        "failure_reason": None if completed else args.failure_reason,
        "n_manual_interventions": 0,
        "wall_seconds": float(summary["wall_seconds"]),
        "n_steps_planned": n_steps,
        "n_steps_recovered": log.count("recovered successfully via LLM"),
        "candidate_path": args.candidate_path if completed else None,
    }
    (args.rep_dir / "outcome.json").write_text(json.dumps(outcome, indent=1) + "\n")
    print(json.dumps(outcome))


if __name__ == "__main__":
    main()
