"""Supplementary table: every output-fidelity case with the metrics that fit its assay.

Reads one or more ``metrics.csv`` files written by ``bench_fidelity.py`` and
writes one row per case and model, averaged over replicates:

* differential expression: Spearman correlation of log2 fold change, and
  Jaccard overlap of the top significant genes;
* peak sets: precision, recall and Jaccard under 50% reciprocal overlap,
  with the numbers of candidate and reference peaks;
* variant calls: precision, recall and F1 on exact alleles, inside the
  confident regions of the truth set when the case supplies them.

Cases defined in the corpus but absent from the metrics, and runs that
produced no scorable output, are listed with the reason rather than left
out. The last columns say how much of each workflow a model wrote, taken
from the run manifests (empty for runs made before that was recorded).

  python make_supp_table_fidelity.py results/fidelity/<run>/metrics.csv [more.csv ...]
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from harness.runner import load_yaml  # noqa: E402

OUT = HERE / "results" / "rerun_2026-12" / "manuscript" / "supp_tables"
ASSAY = {"de_table": "differential expression", "peak_bed": "peak set", "vcf": "variant calls",
         "cluster_markers": "cluster markers", "methylation_table": "methylation", "taxonomic_profile": "taxonomic profile"}
METRICS = {"de_table": ["spearman_lfc", "jaccard_top_n"], "peak_bed": ["precision", "recall", "jaccard_peak"],
           "vcf": ["precision", "recall", "f1", "snv_precision", "snv_recall"]}
COLUMNS = ["case", "accession", "assay", "model", "runs_scored", "runs_failed", "n_candidate", "n_reference",
           "spearman_lfc", "jaccard_top_n", "precision", "recall", "f1", "jaccard_peak", "snv_precision", "snv_recall",
           "steps", "steps_written_by_model", "steps_from_fixed_code", "fixed_steps_with_model_content", "steps_recovered_by_model", "note"]


def _num(v: Any) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _mean(vals: List[float]) -> str:
    vals = [v for v in vals if not math.isnan(v)]
    return f"{sum(vals) / len(vals):.3f}" if vals else ""


def _count(vals: List[float]) -> str:
    vals = [v for v in vals if not math.isnan(v)]
    return f"{sum(vals) / len(vals):.0f}" if vals else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metrics", nargs="+", help="metrics.csv files from bench_fidelity.py")
    ap.add_argument("--cases", nargs="+", default=[str(HERE / "config" / "fidelity_cases.yaml")],
                    help="case files; cases with no scored run are listed as not run")
    ap.add_argument("--out", default=str(OUT / "Supplementary_Table_fidelity_all_cases.tsv"))
    args = ap.parse_args()
    cases: Dict[str, Dict[str, Any]] = {}
    for c in args.cases:
        if Path(c).exists():
            cases.update({k["id"]: k for k in load_yaml(Path(c)).get("cases", [])})
    groups: Dict[tuple, List[Dict[str, str]]] = defaultdict(list)
    for m in args.metrics:
        with open(m, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                groups[(r["case_id"], r.get("model", ""))].append(r)
    rows = []
    for (cid, model), rs in sorted(groups.items()):
        case = cases.get(cid, {})
        cmp_name = next((r["comparison"] for r in rs if r.get("comparison")), case.get("comparison", ""))
        ok = [r for r in rs if not r.get("error")]
        row = {"case": cid, "accession": case.get("accession") or next((r.get("accession") for r in rs if r.get("accession")), ""),
               "assay": ASSAY.get(cmp_name, cmp_name), "model": model, "runs_scored": len(ok), "runs_failed": len(rs) - len(ok)}
        for k in METRICS.get(cmp_name, []):
            row[k] = _mean([_num(r.get(k)) for r in ok])
        for k in ("n_candidate", "n_reference"):
            row[k] = _count([_num(r.get(k)) for r in ok])
        for src, dst in (("n_steps", "steps"), ("n_steps_model", "steps_written_by_model"), ("n_steps_builder", "steps_from_fixed_code"),
                         ("n_steps_builder_with_model_content", "fixed_steps_with_model_content"), ("n_steps_recovered_by_model", "steps_recovered_by_model")):
            row[dst] = _count([_num(r.get(src)) for r in ok])
        notes = []
        if not ok:
            notes.append("no scorable output: " + "; ".join(sorted({(r.get("error") or "")[:90] for r in rs})))
        if any(str(r.get("degenerate")).lower() == "true" for r in ok):
            notes.append("candidate peak set under 1% of the reference count; precision not reported")
        if cmp_name == "vcf" and ok and not any(str(r.get("restricted_to_confident_regions")).lower() == "true" for r in ok):
            notes.append("not restricted to confident regions")
        row["note"] = " | ".join(notes)
        rows.append(row)
    scored = {r["case"] for r in rows}
    for cid, case in cases.items():
        if cid not in scored:
            rows.append({"case": cid, "accession": case.get("accession", ""), "assay": ASSAY.get(case.get("comparison", ""), case.get("comparison", "")),
                         "runs_scored": 0, "runs_failed": 0, "note": "defined in the corpus; not run"})
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLUMNS, delimiter="\t", extrasaction="ignore"); wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in COLUMNS})
    for r in rows:
        shown = "  ".join(f"{k}={r[k]}" for k in COLUMNS[6:16] if r.get(k))
        print(f"{r['case']:28} {r.get('model', '') or '-':14} scored {r['runs_scored']} failed {r['runs_failed']}  {shown}  {r.get('note', '')[:90]}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
