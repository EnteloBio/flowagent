# Workflow Analysis Report
Generated: 2026-12-22 15:24:31
Directory: /home/user/fidelity_claude-opus-5-5_r3/fidelity_runs/atac_monocyte_runs__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow

## Summary
- Log files analyzed: 0
- QC metrics analyzed: 4 samples
- Issues found: 1
- Recommendations: 4

## Issue 1 (critical): MultiQC parsing failure
```
Error parsing MultiQC data from multiqc_data.json: 'str' object has no attribute 'items'
```
**Interpretation:** the parser expected a dictionary, called `.items()` on it, and got a string. Likely causes:
- **MultiQC version mismatch.** The structure of `multiqc_data.json` has changed across versions. For example, some fields such as `report_saved_raw_data`, `report_general_stats_data`, and `report_plot_data` differ in nesting or format. The parser may be iterating one level too shallow or deep.
- **Error or placeholder content.** A MultiQC module may have written a string (such as an error or "no data" message) where a dict was expected.
- **Wrong file.** The workflow may have pointed at a file that is not genuine MultiQC JSON.

**Impact:** all downstream fields are empty because of this one failure.

## Issue 2 (high): The low-quality recommendations are probably false positives
All four files received the identical message "Low base quality scores detected." This happened even though `sequence_quality` is `{}` for every file. The likely cause is that the recommendation logic treats missing data as a failure, for example a default value of 0 compared against a Phred threshold. **These warnings are unsupported by data and should not trigger extra trimming.**

## Issue 3 (medium): No provenance
`tool_versions` and `parameters` are empty. The analysis cannot be reproduced or audited: aligner, genome build, trimming settings, and peak caller are all unknown.

## Issue 4 (medium): Wrong report schema for the assay
The report checks RNA-seq expression fields and has no fields for the core ATAC-seq QC metrics listed in Section 2.

## Issue 5 (low): Empty `warnings` list despite a critical error
The parse failure should have raised warnings for each empty section. The empty `warnings` list gives a false sense of completeness.

---

## 4. Recommendations

## Immediate: fix the reporting
1. **Inspect the JSON directly:**
```bash
python -c "import json; d=json.load(open('multiqc_data.json')); print({k: type(v).__name__ for k,v in d.items()})"
```
Find which key holds a `str` where the parser expects a `dict`.
2. **Use the flat MultiQC tables instead.** Read `multiqc_data/multiqc_general_stats.txt` and the per-module `multiqc_fastqc.txt`. These tab-delimited files are far more stable across versions than the JSON.
3. **Check the MultiQC version** (`multiqc --version`) and align the parser with it, or pin the version.
4. **Make the parser robust:** type-check before calling `.items()`, and report "data unavailable" rather than producing default recommendations.
5. **Re-check the raw outputs manually.** Open the FastQC HTML reports to confirm whether quality is actually low before acting on the auto-generated warnings.

## Verify pipeline completion
```bash
ls -lh *.bam *.bai *narrowPeak* 2>/dev/null
samtools flagstat <sample>.bam
samtools idxstats <sample>.bam | grep -E "chrM|MT"   # mitochondrial fraction
```

## Add ATAC-seq-specific QC
- **Fragment size distribution:** `picard CollectInsertSizeMetrics` or `ATACseqQC::fragSizeDist`. Look for nucleosomal periodicity.
- **TSS enrichment:** `deeptools computeMatrix reference-point` plus `plotProfile`, or ATACseqQC.
- **Mitochondrial reads:** remove them and report the fraction.
- **Duplicates:** mark and remove with Picard `MarkDuplicates`, and report NRF/PBC.
- **Filtering:** keep MAPQ ≥30 and properly paired reads, and exclude ENCODE blacklist regions.
- **Tn5 shift:** apply the +4/−5 bp offset for footprinting or high-resolution analyses.
- **Peak calling:** for example, MACS2 with `-f BAMPE` (or `--nomodel --shift -100 --extsize 200` for single-end-style calling). Then report FRiP and peak counts.
- **Replicate concordance:** if the two runs are biological replicates, use IDR or a correlation check (deeptools `multiBamSummary` plus `plotCorrelation`).

## Monocyte-specific sanity checks (once data are available)
After peaks are called, confirm open chromatin at myeloid and monocyte loci such as *CD14*, *LYZ*, *SPI1* (PU.1), *CSF1R*, and *ITGAM*. Lymphoid-specific loci (e.g., *CD3E*, *CD19*) should show relatively low accessibility. This verifies sample identity and purity.

## Record provenance
Capture tool versions, the reference genome build (hg19 vs hg38), and all parameters in the metadata block for reproducibility.

---

## Bottom Line
The workflow's report is **non-informative because of a MultiQC JSON parsing bug**, not because of evidence about the data itself. The four low-quality warnings are most likely artifacts. Fix the parser (or read the MultiQC text tables), confirm the pipeline produced BAM and peak files, and add ATAC-seq-specific QC before drawing any conclusions about these monocyte samples.

