# Workflow Analysis Report
Generated: 2026-12-21 21:56:14
Directory: /home/user/fidelity_claude/fidelity_runs/atac_monocyte_runs__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow

## Summary
- Log files analyzed: 0
- QC metrics analyzed: 4 samples
- Issues found: 1
- Recommendations: 4

## Issue 1: MultiQC parsing failure (critical)
- **Error:** `'str' object has no attribute 'items'`
- **Likely cause:** The parser iterates over a section of `multiqc_data.json` expecting a dictionary of dictionaries, but hits a string value. Possible reasons:
- A MultiQC version change in the JSON schema, for example in `report_general_stats_data`, `report_saved_raw_data`, or config/metadata keys.
- The parser looping over top-level keys indiscriminately, including string fields such as `config_title` or `report_creation_date`.
- **Impact:** The entire downstream report is empty.

## Issue 2: Recommendations are likely spurious (important)
The report flags **"Low base quality scores detected"** for all four files. These flags are almost certainly **artifacts**, not real findings:
- The `sequence_quality` dictionaries the recommendations would be based on are empty.
- The identical message for every file suggests a default or fallback condition was triggered, for example "no quality value ≥ threshold found."
- **Do not act on these recommendations** (e.g., stricter trimming) until real quality data has been checked.

## Issue 3: Missing provenance
- `tool_versions` and `parameters` are empty, so the analysis cannot be reproduced or audited from this report.

## Issue 4: Missing ATAC-specific QC
Even if parsing had succeeded, the schema does not capture the essential ATAC-seq metrics:
- Mitochondrial read fraction
- Fragment length distribution (nucleosome periodicity)
- TSS enrichment score
- FRiP (fraction of reads in peaks)
- Peak count
- Library complexity (NRF, PBC1/PBC2)

## Minor observation
- The `workflow_date` (2026-12-21) looks like a system clock or metadata anomaly. Confirm that timestamps are correct for provenance.

---

## 4. Recommendations

## Immediate: recover the actual QC data
**a) Inspect the MultiQC JSON structure directly:**
```bash
cd /home/user/fidelity_claude/fidelity_runs/atac_monocyte_runs__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow
find . -name "multiqc_data.json"
python -c "import json; d=json.load(open('path/to/multiqc_data.json')); print({k: type(v).__name__ for k,v in d.items()})"
multiqc --version
```
Then fix the parser to check `isinstance(v, dict)` before calling `.items()`. Alternatively, read `report_general_stats_data` explicitly, since it is a **list** of dicts in current MultiQC versions.

**b) Bypass the parser and use the tab-delimited outputs instead:**
```bash
cat multiqc_data/multiqc_general_stats.txt
cat multiqc_data/multiqc_fastqc.txt
```

**c) Check the raw tool outputs directly:**
```bash
# FastQC
unzip -p SRR2920475_1_fastqc.zip */summary.txt
# Alignment
cat *.bowtie2.log        # or samtools flagstat *.bam
# Duplicates
grep -A2 "## METRICS" *.markdup.metrics.txt
# Mitochondrial fraction
samtools idxstats sample.bam | awk '$1=="chrM"{m=$3} {t+=$3} END{print m/t}'
```

## Verify that the actual ATAC-seq QC meets expected thresholds
Once the data is recovered, evaluate each sample against these thresholds (approximately ENCODE-aligned):

| Metric | Acceptable | Ideal |
|---|---|---|
| Alignment rate | >80% | >95% |
| Mitochondrial reads | <20–30% | <10% (Omni-ATAC) |
| Non-redundant fraction (NRF) | >0.8 | >0.9 |
| PBC1 / PBC2 | >0.7 / >1 | >0.9 / >3 |
| TSS enrichment (hg38) | >5 | >7 |
| FRiP | >0.2 | >0.3 |
| Fragment size distribution | Clear peaks at <100 bp (nucleosome-free), ~200 bp (mono-nucleosome), ~400 bp (di-nucleosome) | — |
| Nextera adapter content | Expected before trimming; should be ~0 after trimming | — |

SRR2920475/SRR2920476 appear to come from an older ATAC-seq dataset (pre-Omni-ATAC era). Elevated mitochondrial read fractions are therefore plausible and should be checked explicitly rather than treated as a failure.

## Fix the reporting pipeline
1. Patch the MultiQC parser to handle mixed-type values and the current schema.
2. Make the pipeline **fail loudly** when parsing fails, rather than emitting recommendations from empty data.
3. Capture `tool_versions` (e.g., from `multiqc_software_versions.txt`) and run parameters.
4. Add an ATAC-specific QC module covering chrM %, TSS enrichment, FRiP, fragment-size histogram, peak counts, and replicate concordance (e.g., IDR or peak overlap between the two samples).

## Do not proceed downstream yet
Hold off on differential accessibility, motif enrichment, or footprinting until the basic QC metrics above have been confirmed for both samples.

---

**Summary:** This report is a failed QC summary, not a failed experiment. A MultiQC JSON parsing bug left every metric empty, and the "low base quality" warnings are most likely false positives produced from that empty data. Recover the metrics from the MultiQC text files or the raw tool logs, then evaluate them against ATAC-seq-specific criteria before drawing any conclusions.

