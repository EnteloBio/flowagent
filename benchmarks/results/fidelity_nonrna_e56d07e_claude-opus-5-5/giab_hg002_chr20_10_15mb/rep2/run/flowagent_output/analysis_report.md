# Workflow Analysis Report
Generated: 2026-12-23 06:49:39
Directory: /home/user/clean_giab_hg002_chr20_10_15mb_r2/fidelity_runs/giab_hg002_chr20_10_15mb__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow

## Summary
- Log files analyzed: 0
- QC metrics analyzed: 0 samples
- Issues found: 1
- Recommendations: 0

## Issue 1 (Critical): MultiQC parse failure
```
Error parsing MultiQC data from multiqc_data.json: 'str' object has no attribute 'items'
```

**What it means:** The report parser called `.items()` on something it expected to be a dictionary, but the value was a string.

**Likely causes:**

1. **MultiQC version or schema drift.** The JSON structure has changed across MultiQC releases. Sections such as `report_general_stats_data`, `report_saved_raw_data`, or `report_plot_data` may now hold a string, list, or differently nested object where the parser expects a dict.
2. **Unexpected modules.** DNA-seq modules such as samtools, mosdepth, Picard, and bcftools may produce data shapes the parser was not written for, since it appears RNA-seq oriented.
3. **Degenerate input.** If upstream steps produced no recognized logs, MultiQC may emit placeholder or string values. The JSON could also be truncated, or be an error message saved as JSON.

## Issue 2 (High): No captured tool versions or parameters
This prevents reproducibility assessment, which matters for a replicate-based fidelity run.

## Issue 3 (Medium): Report schema does not fit the assay
There is no section for variant-calling outputs, and the RNA-seq expression fields are irrelevant.

## Issue 4 (Medium): Silent failure mode
The parse error left `warnings` and `recommendations` empty, and every metric shows as null with no further flags. A downstream consumer could misread this as a clean run.

---

## 4. Recommendations

## Immediate: find out where the failure occurred
1. **Inspect the MultiQC JSON directly:**
```bash
python -c "import json; d=json.load(open('multiqc_data.json')); \
print({k: type(v).__name__ for k,v in d.items()})"
```
Find which top-level or nested key is a `str` where a dict is expected, and check the MultiQC version (`config_version` or `multiqc --version`).
2. **Check whether the actual pipeline outputs exist:** BAM/CRAM with index, VCF/gVCF, and logs. List them and confirm their file sizes are non-zero.
3. **Review per-step logs** (`.log`, `.err`, or workflow engine logs) for upstream failures.

## Recover the metrics without the broken parser
```bash
samtools flagstat sample.bam                       # mapping / pairing
samtools stats sample.bam | grep ^SN               # insert size, error rate
mosdepth -n --by 10000 out sample.bam              # coverage over chr20:10-15Mb
bcftools stats sample.vcf.gz > vcf.stats           # counts, Ti/Tv, het/hom
```

## Benchmark against GIAB, which is the core purpose of this dataset
```bash
hap.py HG002_GRCh38_v4.2.1_benchmark.vcf.gz sample.vcf.gz \
-f HG002_GRCh38_v4.2.1_benchmark.bed \
-T region_chr20_10-15Mb.bed \
-r GRCh38.fa -o happy_out --engine vcfeval
```
- Restrict evaluation to the intersection of the target region and the GIAB confident BED.
- Report SNV and indel precision, recall, and F1 separately.
- Make sure the reference build and chromosome naming (`chr20` vs `20`) match the truth set.

## Fix the reporting layer
- Make the parser defensive: check types with `isinstance(x, dict)` before calling `.items()`, and log the offending key instead of aborting the whole parse.
- Pin the MultiQC version, or support both old and new JSON layouts.
- Add a variant-calling section to the schema (bcftools stats, hap.py summary). Drop or hide expression fields for DNA assays.
- Treat an all-null report as a hard failure rather than a silent pass.

## Improve provenance for fidelity runs
- Capture tool versions (aligner, caller, samtools, bcftools, MultiQC), the reference genome build and checksum, and all parameters.
- Give the workflow a proper name.
- Compare `rep0` against other replicates only after metrics are actually recovered. Variant-level concordance between replicates is the most informative fidelity measure.

---

**Bottom line:** This report gives no evidence about data or pipeline quality. A reporting-layer bug in MultiQC JSON parsing blocked all metric extraction. Before drawing any conclusion about the HG002 chr20:10–15 Mb run, check the raw outputs directly and benchmark the VCF against the GIAB v4.2.1 truth set.

