# encsr000euq_suz12_h1 on AC-openmodels 96c100b — FlowAgent run notes

Model: gemini-2.5-flash. One replicate. Same prompt as the `main` run
(`config/fidelity_cases_nonrna.yaml`). Wall time 1398.7 s. No manual intervention.

Outcome: **FlowAgent reported "Workflow completed successfully", but the peak set is
not a valid result: it contains 1 peak, against 4,299 in the ENCODE reference.**

## Why the output is degenerate

The matched input control was never downloaded. The plan fetched only the two ChIP
FASTQs of ENCSR000EUQ (ENCFF000WVS, ENCFF000WVX); the control experiment ENCSR000EUR
was not queried. `raw_data/groups.json` therefore lists both files as ChIP and no
control. The model-written peak-calling script then falls back to "last BAM is the
control", so MACS3 ran with:

- treatment = merged ENCFF000WVS + ENCFF000WVX
- control   = ENCFF000WVX

One ChIP replicate was used as the background for a pool that contains it, which
removes nearly all enrichment. The MACS command line is in
`suz12_encsr000euq_peaks.xls`.

## Metrics (`metrics.json`), with their meaning here

| Metric | Value | Reading |
|---|---|---|
| candidate peaks | 1 | |
| reference peaks | 4,299 | ENCODE optimal IDR thresholded peaks, GRCh38 |
| Jaccard (50% reciprocal) | 0.00023 | 1 matched pair |
| recall | 0.00023 | 1 of 4,299 reference peaks recovered |
| precision | 1.0 | 1 of 1 candidate peaks overlaps a reference peak. With a single peak this number carries no information and should not be quoted as a precision. |

## What the new code changed relative to `main`

- Before execution, the plan's download URLs were checked. One bowtie2 index URL did
  not exist (`.../bt/GRCh38_noalt.tar.gz`); the repair round rewrote 6 steps and the
  index then downloaded. On `main` this was the point of failure.
- `call_peaks_macs3` failed once (missing `import os` in a model-written snippet) and
  FlowAgent's recovery fixed it.

## Steps (6, all model-generated; ENCODE accessions have no fixed builder)

create_directories, fetch_encode_metadata_and_fastqs, download_bowtie2_index,
align_reads, call_peaks_macs3 (recovered once), multiqc_report.

## Other observations

- Alignment rates: ENCFF000WVS 87.3%, ENCFF000WVX 51.1% (`run/*.bt2.log`).
- The prompt asked for MACS2; MACS3 3.0.4 was used.
- The declared output path in the case config (`results/macs2/peaks.narrowPeak`) was
  not produced; the candidate was taken from `results/peaks/suz12_encsr000euq_peaks.narrowPeak`.
- These fixes were made after the `main` run failed on this same case, so this run is
  not a first-attempt test of the tool on this case.
