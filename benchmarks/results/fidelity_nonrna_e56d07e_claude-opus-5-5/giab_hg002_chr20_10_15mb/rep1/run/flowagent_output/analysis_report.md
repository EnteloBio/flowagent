# Workflow Analysis Report
Generated: 2026-12-23 06:42:05
Directory: /home/user/clean_giab_hg002_chr20_10_15mb_r1/fidelity_runs/giab_hg002_chr20_10_15mb__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow

## Summary
- Log files analyzed: 0
- QC metrics analyzed: 2 samples
- Issues found: 1
- Recommendations: 2

## Issue 1 (Critical): MultiQC JSON parsing failure
```
Error parsing MultiQC data from multiqc_data.json: 'str' object has no attribute 'items'
```
**What it means:** The parser expected a dictionary at some key and called `.items()` on it, but found a string instead.

**Likely causes:**
- **MultiQC version schema change.** The structure of `multiqc_data.json` has changed across releases, for example in `report_general_stats_data`, `report_saved_raw_data`, `report_plot_data`, and newer config/metadata fields. A parser written for one version often breaks on another. With `tool_versions` empty, the version cannot be confirmed.
- **A module that wrote a string where a dict was expected.** This can happen with a sample whose FastQC failed, or with an error message written into the data block.
- **An incomplete or corrupted JSON.** For example, MultiQC ran on an empty directory or was interrupted.

## Issue 2 (High): The quality recommendations are likely false positives
The report says "Low base quality scores detected" for both R1 and R2. However, `sequence_quality` is empty for both reads. These warnings were almost certainly triggered because missing values were treated as zero or below threshold, not because low quality was observed. GIAB HG002 Illumina data is generally high quality. **Do not act on these recommendations until you verify them against the raw FastQC output.**

## Issue 3 (Medium): No provenance captured
`tool_versions` and `parameters` are both empty. This undermines reproducibility, which matters especially for a fidelity/benchmark run (`rep0` implies replicates will be compared). Without this provenance, you cannot attribute differences between replicates to the tools, parameters, or data.

## Issue 4 (Medium): Report schema does not fit the analysis type
There are no fields for:
- Coverage or depth
- Variant statistics
- Benchmarking (hap.py/vcfeval) results

Even a fully successful parse would not summarize whether the variant calls are correct, which is the primary goal of an HG002 workflow.

---

## 4. Recommendations

## Immediate: recover the actual results
1. **Check whether upstream outputs exist and are non-empty:**
```bash
ls -lh <workflow_dir>/**/*fastqc*  <workflow_dir>/**/*.bam  <workflow_dir>/**/*.vcf.gz
```
2. **Inspect the MultiQC JSON directly** to find the offending key:
```bash
multiqc --version
python -c "import json;d=json.load(open('multiqc_data.json'));print({k:type(v).__name__ for k,v in d.items()})"
```
Then update the parser to handle the current schema, adding type checks before calling `.items()`. Alternatively, pin MultiQC to the version the parser was written for.
3. **Read FastQC results directly** from `fastqc_data.txt` or `summary.txt` for HG002_R1 and HG002_R2. Confirm or refute the "low base quality" claim before changing any trimming or filtering parameters.

## Generate the metrics that matter for HG002
4. **Alignment QC:** `samtools flagstat`, `samtools stats` (insert size, error rate), and Picard `MarkDuplicates` metrics.
5. **Coverage:** run `mosdepth` restricted to chr20:10,000,000–15,000,000. Confirm uniform depth and look for dropouts.
6. **Variant QC:** use `bcftools stats` to get SNV/indel counts, Ti/Tv, and het/hom ratio.
7. **Benchmarking (most important):** run `hap.py` or `rtg vcfeval` against the GIAB HG002 v4.2.1 truth VCF and high-confidence BED. Intersect both with chr20:10–15 Mb and use the matching reference build. Report precision, recall, and F1 separately for SNVs and indels.

## Fix the reporting pipeline
8. **Make the reporter fail loudly.** It should not emit heuristic recommendations when the underlying metrics are missing. Missing data should produce a "data unavailable" status, not a quality warning.
9. **Capture provenance.** Record tool versions (BWA, samtools, GATK/DeepVariant, FastQC, MultiQC), the reference build, and all parameters into `metadata`.
10. **Use a variant-calling report template** for DNA-seq runs. Drop the `expression` block and add coverage, variant-stat, and benchmark sections.

## Before comparing replicates
11. Do not use this `rep0` output in any fidelity or replicate comparison until the metrics are regenerated. Its current contents would make any run look identical (all empty) or falsely flag quality problems.

---

**Bottom line:** This report reflects a reporting/parsing failure, not a data-quality finding. The sequencing and variant-calling quality of this HG002 run is currently unknown. Recover the metrics from the raw tool outputs, fix the MultiQC parser, and benchmark against the GIAB truth set before drawing any conclusions.

