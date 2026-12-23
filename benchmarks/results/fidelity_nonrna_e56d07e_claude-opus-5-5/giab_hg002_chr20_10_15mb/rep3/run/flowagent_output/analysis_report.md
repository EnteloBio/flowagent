# Workflow Analysis Report
Generated: 2026-12-23 09:40:59
Directory: /home/user/clean_giab_hg002_chr20_10_15mb_r3/fidelity_runs/giab_hg002_chr20_10_15mb__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow

## Summary
- Log files analyzed: 0
- QC metrics analyzed: 2 samples
- Issues found: 1
- Recommendations: 2

## Context mismatch
The sample (GIAB HG002, chr20:10–15 Mb) points to a **germline variant-calling benchmark**. The report template, however, is RNA-seq oriented: it has an `expression` section with `quantified_targets` and no variant-calling section. So even a successful parse would leave out the metrics that matter most here: variant counts, Ti/Tv, and concordance with the GIAB truth set.

## 2. Key Metrics and Statistics

| Category | Metric | Value | Interpretation |
|---|---|---|---|
| Samples | FastQC entries | R1, R2 detected | Paired-end input was found |
| Read QC | Per-base quality, adapters, duplication | Empty | Not parsed |
| Alignment | Overall/unique/multi-mapped/unmapped rate | `null` | Not parsed |
| Alignment | Insert size | Empty | Not parsed |
| Expression | All fields | `null` / empty | Not applicable to this DNA workflow |
| Provenance | Tool versions | Empty | **Not captured, which is a reproducibility gap** |
| Provenance | Parameters | Empty | **Not captured** |
| Variants | Any | Absent from schema | Not reported |

**The only confirmed fact** is that FastQC (or MultiQC) saw two inputs, `HG002_region_R1` and `HG002_region_R2`.

## Reference expectations for later validation
These are approximate figures for HG002 Illumina WGS restricted to chr20:10–15 Mb:
- **Mean Phred quality:** typically ≥30 across most of the read. Some 3′ decline is normal.
- **Mapping rate:** >99% if the reads were extracted from a GRCh38/GRCh37 alignment of this region.
- **Variant count:** on the order of several thousand small variants (roughly 5,000–7,000 SNVs and indels in 5 Mb, depending on depth and confident regions).
- **Ti/Tv (SNVs):** about 2.0–2.1.
- **Het/hom-alt ratio:** about 1.5–2.0.
- **Benchmark (hap.py vs GIAB v4.2.1):** SNV F1 >0.99 and indel F1 >0.98 are typical for a standard BWA-MEM + GATK/DeepVariant pipeline.

## 3. Issues Found

## Critical
1. **MultiQC JSON parsing failure.** The parser calls `.items()` on a value it expects to be a dict, but the value is a string. Likely causes:
- A **MultiQC version schema change**. Newer versions changed the structure of `report_general_stats_data`, `report_saved_raw_data`, and related keys.
- A module returned a string, such as an error message or path, instead of a data dict.
- The JSON is truncated or a placeholder (for example, MultiQC found no modules).
2. **Spurious recommendations.** The low-quality warnings are produced even though no quality data exists. This is a logic bug in the report generator, and it creates false-positive alerts.

## Major
3. **No provenance captured.** `tool_versions` and `parameters` are empty, so the run cannot be reproduced or audited. This matters especially for a "fidelity run" benchmark.
4. **Wrong report schema for the assay.** The template has no variant-calling metrics, and the expression fields don't apply to this assay.

## Minor
5. The workflow is named `Unnamed_Workflow`, which makes it harder to trace in multi-run comparisons.
6. The `warnings` list is empty even though there is a critical parse error. Severity classification is inconsistent.

## 4. Recommendations

## Immediate: recover the actual metrics
1. **Inspect the MultiQC output directly:**
```bash
multiqc --version
python -c "import json; d=json.load(open('multiqc_data/multiqc_data.json')); print({k: type(v).__name__ for k,v in d.items()})"
```
Find which key holds a string where a dict is expected.
2. **Bypass the parser by reading the per-tool outputs:**
```bash
unzip -p *_fastqc.zip '*/fastqc_data.txt' | grep -A50 "Per base sequence quality"
cat multiqc_data/multiqc_general_stats.txt
samtools flagstat aligned.bam
samtools stats aligned.bam | grep ^SN
mosdepth -n --by 1000 cov aligned.bam   # check depth across 10–15 Mb
```
3. **Check the quality warnings.** Confirm or refute them from the FastQC per-base quality modules before applying any extra trimming. Unnecessary aggressive trimming can lower indel sensitivity.

## Assay-appropriate evaluation
4. **Benchmark the variant calls** against the GIAB truth set, restricted to the region:
```bash
hap.py HG002_GRCh38_v4.2.1_benchmark.vcf.gz calls.vcf.gz \
-f HG002_GRCh38_v4.2.1_benchmark_noinconsistent.bed \
-T <(echo -e "chr20\t10000000\t15000000") \
-r GRCh38.fa -o happy_out --engine vcfeval
```
Report precision, recall, and F1 separately for SNVs and indels.
5. **Collect VCF-level statistics** with `bcftools stats`: Ti/Tv, het/hom ratio, and indel length distribution.

## Workflow and reporting fixes
6. **Fix the report generator:**
- Add type checks and version-aware parsing for `multiqc_data.json`, or parse the stable `multiqc_data/*.txt` tables instead.
- Generate recommendations only when metric values are actually present.
- Treat parse failures as both an issue and a reason to suppress downstream conclusions.
7. **Add a variant-calling section** to the report schema and drop or hide the expression fields for DNA workflows.
8. **Capture provenance:** tool versions (for example from `--version` or container digests), reference genome build, and key parameters such as aligner, caller, and filters.
9. **Name the workflow** so benchmark replicates can be compared.

## Bottom line
No conclusion about data quality or variant-calling accuracy can be drawn from this output. The run should be treated as **unvalidated** until the raw QC and alignment metrics are recovered and a hap.py comparison against the GIAB truth set is done.

