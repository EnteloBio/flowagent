"""Create the shared results table for the non-RNA-seq fidelity cases.

One row per case (row id = case id). Run once by the coordinator; the
printed table id is what every case runner opens with
``qualia.table(table_id=...)``.
"""
import asyncio

import qualia

COLUMNS = [
    ("case_id", "str"), ("assay", "str"), ("model", "str"),
    # completed_unaided | completed_after_flowagent_recovery |
    # completed_with_manual_intervention | failed
    ("run_status", "str"),
    ("failed_step", "str"),
    ("n_steps_planned", "int"),
    ("n_steps_fixed_builder", "int"),
    ("n_steps_llm_generated", "int"),
    ("n_steps_succeeded", "int"),
    ("n_manual_interventions", "int"),
    ("wall_hours", "float"),
    ("n_candidate", "int"), ("n_reference", "int"),
    # peaks: reciprocal-50%-overlap Jaccard (repo scorer). vcf: null.
    ("jaccard", "float"),
    # peaks: fraction of candidate peaks overlapping any reference peak.
    # vcf: precision inside GIAB high-confidence regions.
    ("precision", "float"),
    # peaks: fraction of reference peaks overlapped by any candidate peak.
    # vcf: recall inside GIAB high-confidence regions.
    ("recall", "float"),
    ("f1", "float"),
    ("snp_f1", "float"), ("indel_f1", "float"),
]


async def main():
    table = await qualia.Table.create(
        title="Fidelity of non-RNA-seq cases against published references",
        columns=[{"name": n, "type": t, "nullable": True} for n, t in COLUMNS],
    )
    print((await table.read())["table_id"])


asyncio.run(main())
