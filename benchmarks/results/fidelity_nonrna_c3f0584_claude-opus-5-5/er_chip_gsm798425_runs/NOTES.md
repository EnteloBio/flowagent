# er_chip_gsm798425_runs, claude-opus-5-5 on AC-openmodels c3f0584 — run notes

One replicate. Wall 4212.7 s (1.17 h). No manual intervention. FlowAgent status:
completed; its request check reported "answers the request, with deviations" (MACS3
used where MACS2 was asked for).

Outcome: **a valid peak set that agrees closely in location with the peaks the
original authors deposited for the same sample.**

## What this case is, and is not

The prompt names two runs and no GEO series: SRR1021789 (ER ChIP, GSM798425) and
SRR1021804 (its input, GSM798440). The pairing comes from the deposited peak file's
own name (`GSM798425_SLX-2943.469.s_2_SLX-2574.433.s_2_peaks`) and the GEO sample
titles. Because there is no series accession, FlowAgent's fixed GEO builder is not
used and all 7 steps are model-written.

The series-level case (`gse32222_er_chip`, "download GSE32222") was not run: the
fixed builder fetches all 62 runs with `fasterq-dump`, which does not work on this
machine. This case therefore tests one sample with the inputs identified for the
tool, not the tool's handling of the series.

## What ran

create_directories, download_fastq_ena, download_hg19_bowtie2_index, fastqc,
bowtie2_align, macs3_callpeak, multiqc.

- FASTQs from ENA over HTTPS. The first attempt was cut by the network; FlowAgent's
  recovery added a resume-and-retry loop and the download completed.
- Prebuilt hg19 bowtie2 index. Single-end alignment, about 99.8% aligned by
  FlowAgent's own summary.
- `macs3 callpeak -t SRR1021789.sorted.bam -c SRR1021804.sorted.bam -f BAM -g hs
  -q 0.05`: 29.0 M treatment tags, 22.0 M control tags, d = 130.
- A FastQC flag error was also repaired by FlowAgent.

## Metrics against the deposited GSM798425 peaks, lifted hg18 to hg19 (67,123 peaks)

| Candidate set | n | Precision | Recall | Jaccard (50% reciprocal) |
|---|---|---|---|---|
| all peaks, q < 0.05 (`metrics.json`) | 65,040 | 0.966 | 0.869 | 0.092 |
| top 20,000 by q-value (`metrics_top20000.json`) | 20,000 | 0.994 | 0.284 | 0.091 |

Precision: fraction of candidate peaks overlapping a reference peak by 1 bp or more.
Recall: fraction of reference peaks overlapped by a candidate peak.

## Reading the numbers

- **Location agreement is high.** 97% of called peaks fall on a deposited peak and 87%
  of deposited peaks are recovered, with similar peak counts (65,040 vs 67,123).
- **Jaccard is low because of peak width, not location.** The deposited peaks have a
  median width of 654 bp (MACS 1.3.7); these have 245 bp (MACS3). A 245 bp peak inside
  a 654 bp peak covers under 50% of it, so the reciprocal-overlap rule rejects the
  pair. Only 11,093 pairs pass it. This metric is unsuitable for comparing peak sets
  from different MACS generations and should not be the headline number.
- **The build conversion matters.** The same candidate against the unconverted hg18
  reference gives precision 0.033 and recall 0.030. The repo's case config states
  hg19 for this reference; the deposit is hg18.
- This is the same sample, same reads, re-analysed 14 years later with a different
  aligner (bowtie2 vs BWA 0.5), a different genome build and a different MACS version.

## Scope

One run, one sample, one model. Not repeated.
