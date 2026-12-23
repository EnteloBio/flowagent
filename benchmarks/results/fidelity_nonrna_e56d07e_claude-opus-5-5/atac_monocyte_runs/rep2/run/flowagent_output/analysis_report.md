# Workflow Analysis Report
Generated: 2026-12-23 12:30:16
Directory: /home/user/fidelity_claude-opus-5-5_r2/fidelity_runs/atac_monocyte_runs__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow

## Summary
- Log files analyzed: 0
- QC metrics analyzed: 4 samples
- Issues found: 1
- Recommendations: 4

## Important caveat about the recommendations
The report recommends stricter quality filtering for all four FASTQ files. **These recommendations are almost certainly artifacts and should not be acted on.** The evidence:

- The `sequence_quality` entries for all four files are empty.
- Identical warnings appear for every file, which suggests a default or fallback trigger rather than a measured result.
- The parser crashed before extracting any metrics. The "low quality" flag most likely fired because no quality value existed (e.g., missing value treated as failing a threshold).

Do not change trimming parameters based on these messages until real per-base quality data have been checked.

---

## 2. Key Metrics and Statistics

| Category | Metric | Value | Status |
|---|---|---|---|
| FastQC | Per-base quality | Not available | Parse failure |
| FastQC | Adapter content | Not available | Parse failure |
| FastQC | Duplication rate | Not available | Parse failure |
| FastQC | Overrepresented sequences | Not available | Parse failure |
| Alignment | Overall alignment rate | `null` | Missing |
| Alignment | Unique / multi-mapped / unmapped | `null` | Missing |
| Alignment | Insert size distribution | Not available | Missing |
| Quantification | Total / mapped reads | `null` | Missing |
| Tool versions / parameters | — | Empty | Not recorded |

**Confirmed information only:**
- 2 samples, paired-end (4 FASTQ files detected).
- FastQC outputs appear to have been located, since sample keys were populated, but their contents were not extracted.
- No tool versions or parameters were recorded, which limits reproducibility.

---

## 3. Issues Found

## Issue 1 (Critical): MultiQC JSON parsing failure
`'str' object has no attribute 'items'` means the parser expected a dictionary but received a string. Likely causes:

1. **MultiQC version mismatch.** The structure of `multiqc_data.json` has changed between MultiQC releases (notably around v1.20+ and the 1.2x refactors). A parser written for one schema can fail on another, for example where `report_general_stats_data` or `report_saved_raw_data` entries changed type.
2. **Partial or malformed JSON.** MultiQC ran but a module wrote an unexpected value, such as an error string instead of a data block.
3. **Parser wrong for the file layout.** The parser may be iterating over a key whose value is a path string or a sample name.

## Issue 2 (High): No alignment metrics
All alignment fields are `null`. Either alignment did not run, its logs (Bowtie2 or BWA, Picard, samtools flagstat) were not collected, or their parsing depended on the failed MultiQC step. It is unclear whether the pipeline completed past QC.

## Issue 3 (Moderate): Report template does not fit ATAC-seq
The `expression` section (quantified targets, total/mapped reads per sample) is an RNA-seq template. ATAC-seq quality depends on a different set of metrics, and none of them appear in the schema:

- Fragment size distribution (nucleosome-free peak below 100 bp, mono-/di-nucleosome periodicity)
- TSS enrichment score
- FRiP (fraction of reads in peaks)
- Mitochondrial read fraction (often high in ATAC-seq)
- Library complexity (NRF, PBC1/PBC2)
- Peak counts

Even a successful parse of this template would not show whether these ATAC libraries are good.

## Issue 4 (Low): No provenance
`tool_versions` and `parameters` are empty, so the run cannot be reproduced or audited.

---

## 4. Recommendations

## Immediate: recover the actual QC data
**a. Inspect the MultiQC output directly**
```bash
cd <workflow_dir>
multiqc --version
python -c "import json; d=json.load(open('multiqc_data/multiqc_data.json')); print({k: type(v).__name__ for k,v in d.items()})"
```
This shows which top-level key holds a string where the parser expects a dict.

**b. Use the tab-delimited MultiQC tables instead of the JSON**
```bash
cat multiqc_data/multiqc_general_stats.txt
cat multiqc_data/multiqc_fastqc.txt
```

**c. Bypass MultiQC and read FastQC results directly**
```bash
for z in *_fastqc.zip; do unzip -p "$z" '*/summary.txt'; done
```
This gives PASS/WARN/FAIL per module and will confirm or refute the "low base quality" flags.

**d. Fix the parser.** Add type checks (`isinstance(v, dict)`) before calling `.items()`, or pin the MultiQC version the parser was written for.

## Verify that the pipeline ran to completion
Confirm that BAM files, alignment logs, and peak files (e.g., MACS2 `narrowPeak`) exist:
```bash
ls -lh *.bam *.bai *.narrowPeak 2>/dev/null
samtools flagstat <sample>.bam
```

## Add ATAC-seq-specific QC
Once data are recovered, evaluate against standard ATAC-seq benchmarks (ENCODE guidelines):

| Metric | Tool | Target |
|---|---|---|
| Alignment rate | Bowtie2 log | >80% (ideally >90%) |
| Mitochondrial reads | `samtools idxstats` | As low as possible; often high in standard ATAC, so remove before peak calling |
| Duplication | Picard MarkDuplicates | Record and remove |
| Library complexity | NRF / PBC1 / PBC2 | NRF >0.9, PBC1 >0.9, PBC2 >3 |
| Fragment size | deepTools `bamPEFragmentSize` / ATACseqQC | Clear nucleosome-free peak plus nucleosomal ladder |
| TSS enrichment | ATACseqQC / deepTools | >7 (ENCODE: <5 concerning, >7 ideal for hg38 RefSeq) |
| FRiP | featureCounts on peaks | >0.2 (ENCODE minimum ~0.3 preferred) |
| Peaks | MACS2 (`-f BAMPE`, no model) | Typically tens of thousands for good libraries |

Also confirm that:
- **Nextera/Tn5 adapters** (`CTGTCTCTTATACACATCT`) were trimmed. Short ATAC fragments cause heavy adapter read-through.
- **Tn5 offset correction** (+4/−5 bp) was applied if downstream analyses need base-pair precision (footprinting, motif analysis).
- Reads were filtered for MAPQ (e.g., ≥30), proper pairs, chrM, and blacklisted regions.

## Improve provenance
Record tool versions (`fastqc --version`, `bowtie2 --version`, `macs2 --version`, `multiqc --version`) and all parameters in the metadata block.

---

## Summary

| Item | Assessment |
|---|---|
| Data quality | **Unknown.** No metrics were extracted. |
| Root cause | MultiQC JSON parsing error, likely a schema or version mismatch |
| "Low base quality" warnings | **Probably spurious.** They are triggered by empty data, not measured values. |
| Pipeline completion | Unverified past FastQC |
| Report suitability for ATAC-seq | Inadequate. Key ATAC metrics are missing. |
| Next step | Fix or bypass the parser, read FastQC/alignment logs directly, then run ATAC-specific QC |

**Bottom line:** This output reflects a reporting failure, not a data-quality result. Neither SRR2920475 nor SRR2920476 should be judged good or bad, or reprocessed with stricter filtering, until the underlying QC files have been inspected directly.

