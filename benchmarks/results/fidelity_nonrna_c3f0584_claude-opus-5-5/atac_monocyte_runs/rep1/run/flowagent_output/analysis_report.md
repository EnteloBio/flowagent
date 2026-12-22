# Workflow Analysis Report
Generated: 2026-12-22 07:16:45
Directory: /home/user/fidelity_claude-opus-5-5_r1/fidelity_runs/atac_monocyte_runs__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow

## Summary
- Log files analyzed: 0
- QC metrics analyzed: 4 samples
- Issues found: 1
- Recommendations: 4

## Structural observation: the report template doesn't fit ATAC-seq
The output schema uses an **RNA-seq template**. It has an `expression` block with `quantified_targets` and a `read_distribution` field. It lacks the metrics that define ATAC-seq library quality. Even with successful parsing, the report would miss these:

| ATAC-seq metric | Typical acceptable threshold (ENCODE guidance) |
|---|---|
| Uniquely mapped reads | >25–50M non-duplicate, non-mito fragments recommended for peak calling |
| Alignment rate | >80–95% |
| Mitochondrial read fraction | Ideally <20%. Older protocols often show 30–60% |
| TSS enrichment score | >5 marginal, >7 good (hg38, ENCODE definitions vary by annotation) |
| FRiP (fraction of reads in peaks) | >0.2 (ideally >0.3) |
| Fragment length distribution | Clear nucleosome-free peak (<100 bp) plus mono-/di-nucleosome periodicity (~200, ~400 bp) |
| Library complexity (NRF / PBC1 / PBC2) | NRF >0.9, PBC1 >0.9, PBC2 >3 |
| IDR / replicate concordance | Reproducible peaks between the 2 samples |

---

## 3. Issues Found

## 🔴 Issue 1: MultiQC parsing failure (critical)
```
Error parsing MultiQC data from multiqc_data.json: 'str' object has no attribute 'items'
```
**What it means:** The parsing code expected a dictionary at some key in `multiqc_data.json` and got a string. Likely causes:

- **MultiQC version schema change.** Newer MultiQC releases (v1.20+ and especially v1.22+) restructured `multiqc_data.json`. Some sections that were nested dicts are now lists, strings, or differently keyed objects.
- **A section with a string placeholder,** for example a module that wrote a message instead of data.
- **Iterating over the wrong level,** such as calling `.items()` on `report_saved_raw_data` values when they are file paths or strings.

**Impact:** This single error explains why every downstream field is empty.

## 🟠 Issue 2: The "low base quality" recommendations are probably spurious
All four FASTQ files got the identical warning, yet their `sequence_quality` entries are **empty dictionaries**. The recommendation logic most likely does something like "if mean quality < threshold → warn". It then treats missing values as 0 or `None`, or treats the absence of a PASS as a fail.

**Do not trim more aggressively on this basis.** Over-trimming ATAC-seq reads can:
- shorten fragments and distort the fragment-size distribution,
- reduce mappability,
- bias nucleosome-positioning inferences.

Check the actual FastQC reports first.

## 🟡 Issue 3: Missing provenance
`tool_versions` and `parameters` are empty. Without them, you cannot verify:
- which genome build was used (hg19 vs hg38 affects blacklist and TSS annotations),
- whether Tn5 shift correction (+4/−5 bp) was applied,
- whether mitochondrial reads and duplicates were removed,
- which peak caller was used, and with which settings (e.g., MACS2 `--nomodel --shift -100 --extsize 200` or `-f BAMPE`).

## 🟡 Issue 4: Assay/template mismatch
The workflow's reporting module is not ATAC-aware (see Section 2). This is a design issue, not a data issue, but it means "success" in this report would not show ATAC library quality.

## ℹ️ Context note
The SRR29204xx accessions fall in a range consistent with published human hematopoietic ATAC-seq datasets. I have not verified the exact GEO series. If they are older Omni-ATAC-predecessor libraries, expect **high mitochondrial fractions** and plan filtering accordingly.

---

## 4. Recommendations

## Immediate: recover the actual QC data
**a) Inspect the FastQC outputs directly, bypassing MultiQC:**
```bash
for f in */*_fastqc.zip; do
unzip -p "$f" '*/summary.txt'
done | sort | uniq -c | sort -k2

# Per-base quality, adapter content, duplication
unzip -p SRR2920475_1_fastqc.zip '*/fastqc_data.txt' | \
awk '/>>Per base sequence quality/,/>>END_MODULE/'
```

**b) Check the MultiQC version and JSON structure to fix the parser:**
```bash
multiqc --version
python -c "
import json; d=json.load(open('multiqc_data/multiqc_data.json'))
for k,v in d.items(): print(k, type(v).__name__)
"
```
Then make the parser defensive. Use `isinstance(v, dict)` checks before `.items()`. Alternatively, parse the flat TSV files (`multiqc_general_stats.txt`, `multiqc_fastqc.txt`), which are much more stable across versions.

**c) Fix the recommendation logic** so it reports "metric unavailable" when data is missing, rather than inferring low quality.

## Short-term: generate the ATAC-specific QC that matters
```bash
# Mitochondrial fraction
samtools idxstats sample.bam | awk '$1=="chrM"{m=$3} {t+=$3} END{print m/t}'

# Fragment size distribution
picard CollectInsertSizeMetrics I=sample.bam O=insert.txt H=insert_hist.pdf

# Library complexity
picard MarkDuplicates I=sample.bam O=dedup.bam M=dup_metrics.txt
# or preseq lc_extrap for complexity curves

# TSS enrichment and FRiP
# ATACseqQC (R), or deeptools computeMatrix reference-point + plotProfile
# FRiP: bedtools intersect -u -a reads.bed -b peaks.narrowPeak | wc -l
```
Also consider a dedicated pipeline (**nf-core/atacseq** or the **ENCODE ATAC-seq pipeline**). Both produce these metrics natively and record versions and parameters.

## Processing checks to confirm
1. **Adapter trimming:** Trim Nextera/Tn5 adapters (`CTGTCTCTTATACACATCT`). Short ATAC fragments often read into the adapter, so trimming is usually needed regardless of FastQC flags.
2. **Filtering:** Remove chrM reads, MAPQ <30, improperly paired reads, PCR duplicates, and ENCODE blacklist regions.
3. **Tn5 offset correction:** Shift + strand +4 bp and − strand −5 bp. This is especially important for footprinting.
4. **Replicate concordance:** With two samples, run IDR or compute correlation on a consensus peak set before merging.

## Process / reproducibility
- Populate `tool_versions` and `parameters` in the metadata. Capture the genome build, aligner (Bowtie2 is typical for ATAC), and peak caller settings.
- Replace the RNA-seq `expression` block with ATAC fields: `peaks`, `frip`, `tss_enrichment`, `mito_fraction`, `fragment_size`.

---

## Bottom Line

| Question | Answer |
|---|---|
| Is the data good quality? | **Unknown.** No metrics were successfully extracted |
| Is there evidence of low base quality? | **No reliable evidence.** The warnings come from empty data |
| Can downstream analysis (peaks, differential accessibility) proceed? | **Not yet.** First fix the parsing and review FastQC, alignment, and ATAC-specific QC |
| Highest priority action | Fix or bypass the MultiQC JSON parser, then generate fragment-size, mito-fraction, TSS-enrichment, and FRiP metrics |

