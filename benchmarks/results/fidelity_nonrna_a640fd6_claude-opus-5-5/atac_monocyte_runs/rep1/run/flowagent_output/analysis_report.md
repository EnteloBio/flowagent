# Workflow Analysis Report
Generated: 2026-12-22 17:18:13
Directory: /home/user/fidelity_claude-opus-5-5_r4/fidelity_runs/atac_monocyte_runs__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow

## Summary
- Log files analyzed: 0
- QC metrics analyzed: 4 samples
- Issues found: 1
- Recommendations: 4

## ATAC-seq metrics that should be reported but are absent
| Metric | Typical target (ENCODE-style guidance) |
|---|---|
| Alignment rate | >80–95% |
| Mitochondrial read fraction | Ideally <20%; often higher in older protocols |
| Duplication rate / NRF / PBC1 / PBC2 | NRF >0.9, PBC1 >0.9, PBC2 >3 |
| Fragment size distribution | Clear nucleosome-free (<100 bp), mono- (~200 bp), and di-nucleosome peaks |
| TSS enrichment score | >7 acceptable; >10 good (depends on annotation used) |
| FRiP (fraction of reads in peaks) | >0.2 acceptable; >0.3 good |
| Peak count | Tens of thousands or more per replicate |
| Replicate concordance (IDR / correlation) | High overlap between SRR2920475 and SRR2920476 if they are replicates |
| Nextera adapter content | Commonly high in ATAC because of short fragments, so trimming is essential |

---

## 3. Issues Found

## Issue 1: MultiQC JSON parsing failure (Critical, reporting)
- **Error:** `'str' object has no attribute 'items'`
- **Likely cause:** The parser calls `.items()` on a field it expects to be a dictionary, but the field is a string. MultiQC's `multiqc_data.json` structure differs across versions. For example, `report_general_stats_data` is a list of dicts, `report_saved_raw_data` keys vary, and some entries are strings such as config or version fields. The parser is probably incompatible with the installed MultiQC version.
- **Impact:** All downstream summary metrics are empty, so the whole report is uninformative.

## Issue 2: Probable false-positive quality warnings (Moderate)
- Identical "Low base quality" recommendations for all 4 files despite empty quality data.
- These should not drive any trimming or filtering decisions until verified.

## Issue 3: No provenance captured (Moderate, reproducibility)
- `tool_versions: {}` and `parameters: {}`. The aligner, trimmer, peak caller, genome build, and their settings are unrecorded, so results cannot be reproduced or audited.

## Issue 4: Assay-inappropriate report template (Moderate)
- The RNA-seq-style `expression` block is used, and ATAC-specific metrics (TSS enrichment, FRiP, fragment sizes, chrM fraction, peaks) have no fields.
- It is unknown whether peak calling ran at all. The summary contains no peak information.

---

## 4. Recommendations

## Immediate: recover the actual QC data
1. **Inspect the raw outputs directly** instead of relying on the summary:
```bash
cd /home/user/.../Unnamed_Workflow
find . -name "*_fastqc.zip" -o -name "*fastqc_data.txt"
find . -name "multiqc_general_stats.txt"
cat multiqc_data/multiqc_general_stats.txt
```
The tab-delimited `multiqc_general_stats.txt` is usually easier and more robust to read than the JSON.
2. **Check whether the low-quality warnings are real.** Open each FastQC HTML report, or grep the module status:
```bash
unzip -p SRR2920475_1_fastqc.zip */summary.txt
```
Look at "Per base sequence quality" (PASS/WARN/FAIL).
3. **Fix the parser.** Add type checks before calling `.items()`, for example `if isinstance(v, dict)`. Alternatively, pin the MultiQC version the parser was written for, or read `multiqc_data/*.txt` files instead.

## Verify that the pipeline actually completed
4. Confirm that BAMs, filtered BAMs, and peak files exist:
```bash
find . -name "*.bam" -o -name "*.narrowPeak" -o -name "*.bw"
samtools flagstat <sample>.bam
samtools idxstats <sample>.bam | grep -E "chrM|MT"   # mitochondrial fraction
```

## Compute ATAC-specific QC
5. **Fragment size distribution:** `picard CollectInsertSizeMetrics` or `deepTools bamPEFragmentSize`. Confirm nucleosomal periodicity.
6. **TSS enrichment:** ATACseqQC, `deepTools computeMatrix reference-point`, or ArchR/ENCODE scripts.
7. **FRiP:** `bedtools intersect -u -a reads.bed -b peaks.narrowPeak | wc -l` divided by total reads, or use `featureCounts` with a SAF of the peaks.
8. **Library complexity:** Picard `MarkDuplicates` and `EstimateLibraryComplexity`, or ENCODE NRF/PBC calculations.
9. **Replicate concordance:** If SRR2920475 and SRR2920476 are monocyte replicates, run IDR or compute correlation with `deepTools multiBigwigSummary` and `plotCorrelation`.

## Pipeline hygiene for future runs
10. **Trim Nextera adapters** (CTGTCTCTTATACACATCT) with Trim Galore, cutadapt, or fastp before alignment. Apply quality trimming only if FastQC confirms a real quality drop.
11. **Standard ATAC filtering:** remove chrM reads, duplicates, MAPQ <30 reads, and ENCODE blacklist regions. Shift Tn5 cut sites (+4/−5 bp) for footprinting or high-resolution analysis.
12. **Record provenance:** log tool versions (`--version` outputs, conda env export) and all parameters into the metadata block.
13. **Use an ATAC-aware report template**, or consider an established pipeline such as nf-core/atacseq or ENCODE ATAC-seq, which produce standardized ATAC QC reports.

---

## Bottom line
This output **does not contain evidence about data quality, good or bad**. The single real finding is a reporting failure (a MultiQC JSON parsing error) that left every metric empty. The four "low base quality" recommendations are most likely artifacts of that failure. The next step is to read the raw FastQC/MultiQC text outputs and alignment files directly, then compute the ATAC-specific metrics (TSS enrichment, FRiP, fragment size, chrM fraction, complexity) before drawing any biological or technical conclusions about the monocyte samples.

