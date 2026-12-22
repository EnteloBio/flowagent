# encsr000euq_suz12_h1, claude-opus-5-5 on AC-openmodels c3f0584 — run notes

One replicate, same prompt as the Gemini runs. Wall 8761.2 s (2.43 h). No manual
intervention. FlowAgent status: completed. Its request check reported "answers the
request, with deviations" (MACS3 used where MACS2 was asked for).

Outcome: **a valid peak set, called against the matched input control.**

## What ran (11 steps, all model-generated; ENCODE has no fixed builder)

create_directories, write_encode_resolver, resolve_encode_fastqs, download_fastqs,
download_bowtie2_index, download_blacklist, fastqc, bowtie2_align_filter,
macs3_callpeak, filter_peaks_qvalue_blacklist, multiqc.

- ChIP: ENCFF000WVS, ENCFF000WVX (ENCSR000EUQ). Control: ENCFF000WUW, which ENCODE
  lists under ENCSR000EUR, the experiment's matched control. Checked against the
  ENCODE API after the run.
- Alignment to GRCh38 (prebuilt `GRCh38_noalt_as` index), MAPQ >= 30, duplicates
  removed, blacklist filtered.
- MACS command line (from the `.xls`): `callpeak -t WVS.final.bam WVX.final.bam
  -c WUW.final.bam -f BAM -g hs -q 0.05 --keep-dup all`. 20.5 M treatment tags,
  22.5 M control tags.
- Two steps failed once and were repaired by FlowAgent's own recovery: the index
  archive extraction path, and a FastQC flag.

## Metrics against the ENCODE optimal IDR thresholded peaks (4,299 peaks, GRCh38)

Candidate: `SUZ12_ENCSR000EUQ_pooled.q05.filtered.narrowPeak`, chosen because it is
the pooled, filtered set the request asked for.

| Candidate set | n | Recall | Precision | Jaccard (50% reciprocal) |
|---|---|---|---|---|
| all peaks, q < 0.05 (`metrics.json`) | 8,573 | 0.798 | 0.358 | 0.191 |
| top 4,299 by q-value (`metrics_top4299.json`) | 4,299 | 0.613 | 0.520 | 0.203 |

Recall is the fraction of reference peaks overlapped by a candidate peak; precision is
the fraction of candidate peaks overlapping a reference peak (1 bp or more).

## Reading the numbers

- The two sets are built to different stringency. The reference is the IDR-thresholded
  set, which keeps only peaks reproducible across replicates. The candidate is a
  pooled q < 0.05 call, as the prompt specified, so it is about twice as large. Low
  precision against an IDR set is expected from that design and is not evidence of
  false peaks. Recall is the more informative number here.
- Jaccard with 50% reciprocal overlap also penalises width differences (median 207 bp
  candidate, 270 bp reference), so it understates agreement in location.
- Rep 2 (ENCFF000WVX) aligned at 51% in an earlier run and yields fewer peaks alone
  (2,332 vs 4,902 for rep 1).

## Scope

One run. The three Gemini runs of this same prompt each ended differently, so this
result has not been shown to be repeatable.
