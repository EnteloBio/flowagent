# atac_monocyte_runs, claude-opus-5-5 on AC-openmodels c3f0584 — run notes

One replicate. Wall 5877.9 s (1.63 h). No manual intervention. FlowAgent status:
completed; its request check reported "answers the request, with deviations" (MACS3
used where MACS2 was asked for).

Outcome: **a valid monocyte peak set, nearly all of which lies inside the published
consensus. The comparison shows the peaks are in known open chromatin; it cannot
show that the set is complete or that it is monocyte-specific.**

## What this case is, and is not

The prompt names two paired-end monocyte runs from one donor (SRR2920475,
SRR2920476; GSM1937385 and GSM1937386, donor 4983) and no GEO series, so the fixed GEO
builder is not used and all 11 steps are model-written. The series-level case
(`gse74912_atac_immune`) was not run: it would download all 130 runs (about 394 GB of
FASTQ) and no available machine has the disk.

## What ran

create_directories, download_fastq_ena, download_hg19_bowtie2_index,
download_blacklist, fastqc_raw, trim_adapters_fastp, bowtie2_align,
filter_chrM_dedup, macs3_broad_peaks, high_confidence_peaks, multiqc.

- FASTQs from ENA; HTTPS transfers were cut and FlowAgent's recovery added resume,
  retries and an FTP fallback. A FastQC flag error was also repaired.
- bowtie2 `--very-sensitive -X 2000 --dovetail` to hg19; MAPQ >= 30, proper pairs,
  chrM removed, duplicates removed.
- MACS3 `--broad -f BAMPE` on the pooled replicates and on each replicate.
- "High-confidence" was defined by the model as: pooled broad peaks with
  -log10(q) > 5, outside the hg19 blacklist, and overlapping a peak in both
  replicates. 15,849 of 40,950 pooled peaks pass.

## Metrics against the Corces consensus (590,650 peaks, hg19, all 13 cell types)

| Candidate set | n | Precision | Recall | Jaccard (50% reciprocal) |
|---|---|---|---|---|
| high-confidence (`metrics.json`) | 15,849 | 0.998 | 0.043 | 0.019 |
| all pooled broad peaks (`metrics_pooled_all.json`) | 40,950 | 0.962 | 0.095 | 0.041 |

**Chance baseline for precision.** Placing the 15,841 autosomal and sex-chromosome
peaks at random positions on the same chromosome (5 shuffles,
`run/shuffle_baseline_counts.txt`) gives 3,326 to 3,480 overlapping the consensus,
about 21%. The observed 99.8% is far above that.

## Reading the numbers

- **Precision is the only informative metric here.** The reference pools 13 cell
  types, so one cell type can recover only a small part of it. Recall of 0.04 and
  Jaccard of 0.02 are consequences of that design and say nothing about quality.
- **There is no monocyte-only reference in this comparison.** A sharper test would
  score against peaks called from the monocyte columns of the deposited count matrix.
  That was not done.

## Quality observations

- Overall alignment rate is 68.9% and 68.0%, lower than typical for ATAC-seq. Not
  investigated; adapter trimming with fastp ran before alignment.
- FRiP in the high-confidence set: 0.152 (SRR2920475) and 0.258 (SRR2920476).
- Final read counts after filtering: 8.45 M (SRR2920475) and 6.70 M (SRR2920476).
  These are shallow libraries, which limits how many peaks can be called.

## Scope

One run, one donor, one cell type, one model. Not repeated.
