"""Build the results table of the clean fidelity re-run on main e56d07e.

One row per archived attempt, read from the outcome.json (and metrics.json,
when the run completed) under
results/fidelity_{nonrna,rna}_e56d07e_claude-opus-5-5/<case>/<attempt>/.
Attempts with run_status "machine_failure" are kept as rows with counted=False
(CLEAN_RERUN_PROTOCOL.md rule 7). Re-running replaces this script's own rows.

  python build_clean_rerun_table.py          (default python, which has qualia)
"""
from __future__ import annotations
import asyncio, json
from pathlib import Path
import qualia

HERE = Path(__file__).resolve().parent
ROOTS = [HERE / "results" / f"fidelity_{g}_e56d07e_claude-opus-5-5" for g in ("nonrna", "rna")]
NAME, TITLE = "fidelity-clean-rerun-e56d07e", "Fidelity repeats on main e56d07e, one row per attempt"
SHORT = {"encsr000euq_suz12_h1": "SUZ12 ChIP-seq", "er_chip_gsm798425_runs": "ER-alpha ChIP-seq",
         "atac_monocyte_runs": "ATAC-seq monocytes", "giab_hg002_chr20_10_15mb": "HG002 variants",
         "gse52778_dex_de": "GSE52778 RNA-seq", "gse60450_mammary_de": "GSE60450 RNA-seq",
         "gse152418_covid_blood_de": "GSE152418 RNA-seq"}


def fnum(x):
    return None if x is None else float(x)


def row(d: Path) -> dict:
    o = json.loads((d / "outcome.json").read_text())
    m = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").exists() else {}
    if isinstance(m, list): m = m[0] if m else {}
    al = m.get("all", m) if isinstance(m.get("all"), dict) else m       # VCF scorer nests by variant class
    wall = o.get("wall_seconds")
    return {
        "case": SHORT[o["case_id"]], "case_id": o["case_id"], "attempt": d.name, "machine": o["machine"],
        "run_status": o["run_status"], "counted": o["run_status"] != "machine_failure",
        "failed_step": o.get("failed_step") or "", "failure_reason": o.get("failure_reason") or "",
        "n_manual_interventions": int(o["n_manual_interventions"]),
        "n_steps_planned": fnum(o.get("n_steps_planned")), "n_steps_recovered": fnum(o.get("n_steps_recovered")),
        "wall_hours": None if wall is None else round(float(wall) / 3600, 4),
        "n_candidate": fnum(al.get("n_candidate")), "n_reference": fnum(al.get("n_reference", al.get("n_truth"))),
        "precision": fnum(al.get("precision")), "recall": fnum(al.get("recall")), "f1": fnum(al.get("f1")),
        "jaccard": fnum(m.get("jaccard")),
    }   # No RNA-seq repeat produced an accepted table, so there are no DE-concordance columns.


async def main() -> None:
    dirs = sorted(p.parent for r in ROOTS for p in r.glob("*/*/outcome.json"))
    rows = [row(d) for d in dirs]
    for r in rows:
        print(f"{r['case']:20s} {r['attempt']:26s} {r['run_status']:16s} P={r['precision']} R={r['recall']} J={r['jaccard']}")
    table = qualia.table(NAME, title=TITLE, replace_own=True)
    receipt = await table.write(rows)
    await table.flush()
    print("table", receipt.get("table_id") if isinstance(receipt, dict) else receipt, "rows", len(rows))


if __name__ == "__main__":
    asyncio.run(main())
