"""Write outcome.json for one archived replicate from its own run log and plan.

    python write_replicate_outcome.py <rep_dir> --assay "..." --model-label "..." \
        --wall-seconds 694.6 [--manual-interventions 0] [--failed-step NAME]

Step counts come from the archived plan, completion and recovery from run.log.
Wall time and the number of operator interventions are passed in, because the
driver and the operator are the only sources for them.
"""
import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rep_dir", type=Path)
    ap.add_argument("--assay", required=True)
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--wall-seconds", type=float, required=True)
    ap.add_argument("--manual-interventions", type=int, default=0)
    ap.add_argument("--failed-step", default=None)
    ap.add_argument("--log", type=Path, default=None,
                    help="Log of the run that produced the scored output, when it "
                         "is a resumed run and not run/run.log")
    args = ap.parse_args()

    steps = json.loads(
        (args.rep_dir / "run/flowagent_output/workflow.json").read_text())["steps"]
    log = (args.log or args.rep_dir / "run/run.log").read_text(errors="replace")
    # `flowagent prompt` and `flowagent run --resume` report completion differently.
    completed = ("Workflow completed successfully" in log
                 or "[run] finished: success" in log)
    n_recovered = log.count("recovered successfully via LLM")
    n_failed_final = sum(
        1 for line in log.splitlines()
        if "could not be recovered" in line or "recovery exhausted" in line)

    if not completed:
        status = "failed"
    elif args.manual_interventions:
        status = "completed_with_manual_intervention"
    elif n_recovered:
        status = "completed_after_flowagent_recovery"
    else:
        status = "completed"

    outcome = {
        "assay": args.assay,
        "model": args.model_label,
        "run_status": status,
        "failed_step": args.failed_step,
        "n_steps_planned": len(steps),
        "n_steps_fixed_builder": 0,
        "n_steps_llm_generated": len(steps),
        "n_steps_succeeded": len(steps) if completed else None,
        "n_manual_interventions": args.manual_interventions,
        "wall_hours": round(args.wall_seconds / 3600, 4),
        "n_steps_recovered_by_flowagent": n_recovered,
        "n_unrecovered_messages": n_failed_final,
    }
    (args.rep_dir / "outcome.json").write_text(json.dumps(outcome, indent=1))
    print(json.dumps(outcome))


if __name__ == "__main__":
    main()
