"""Write one case's outcome to the shared non-RNA fidelity table.

Reads ``<results_dir>/<case>/outcome.json`` (run facts taken from the
FlowAgent run log) and, when present, ``metrics.json`` written by
``score_peak_fidelity.py``; writes a single row.

    # runs on main ff6440f (row id = case id)
    python record_nonrna_fidelity_row.py <case_id>
    # runs on another code version (row id = "<case_id>@<tag>")
    python record_nonrna_fidelity_row.py <case_id> --results-dir results/fidelity_nonrna_96c100b --tag 96c100b

The code version is carried in the ``model`` field of ``outcome.json``.
``n_steps_succeeded`` counts steps FlowAgent itself reported as completed.
"""
import argparse
import asyncio
import json
from pathlib import Path

import qualia

TABLE_ID = "C-b17603f19fc5"
FIELDS = ["case_id", "assay", "model", "run_status", "failed_step",
          "n_steps_planned", "n_steps_fixed_builder", "n_steps_llm_generated",
          "n_steps_succeeded", "n_manual_interventions", "wall_hours",
          "n_candidate", "n_reference", "jaccard", "precision", "recall",
          "f1", "snp_f1", "indel_f1"]


async def main(case_id: str, results_dir: str, tag: str | None,
               subdir: str | None = None) -> None:
    case_dir = Path(__file__).parent / results_dir / case_id
    if subdir:
        case_dir = case_dir / subdir
    row = dict.fromkeys(FIELDS)
    outcome = json.loads((case_dir / "outcome.json").read_text())
    row.update({k: outcome[k] for k in FIELDS if k in outcome})
    metrics_path = case_dir / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        row.update({k: metrics[k] for k in FIELDS if k in metrics})
    row["case_id"] = case_id
    row_id = f"{case_id}@{tag}" if tag else case_id
    table = qualia.table(table_id=TABLE_ID)
    receipt = await table.write([row], row_ids=[row_id])
    print(receipt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("case_id")
    ap.add_argument("--results-dir", default="results/fidelity_nonrna")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--subdir", default=None,
                    help="Replicate directory under the case, e.g. rep1")
    args = ap.parse_args()
    asyncio.run(main(args.case_id, args.results_dir, args.tag, args.subdir))
