# ATAC-seq monocyte case, claude-opus-5-5 on AC-openmodels a640fd6 — three replicates

These runs repeat `atac_monocyte_runs` after a code change. a640fd6 contains adf8ab7
("Check the files each step writes and stop a run at a failed step"), which was
written after ATAC replicate 2 on c3f0584 failed on a damaged download. They are a
re-run on later code, not further like-for-like replicates of the c3f0584 runs, and
the two sets are shown side by side below without pooling.

Same prompt (`config/fidelity_cases_nonrna.yaml`), same machine (workspace CPU, 8 vCPU,
15 GB), same runner (`run_nonrna_replicates.sh` with `CASES=atac_monocyte_runs`), one
run at a time on 2026-12-22, each planned from scratch. HEAD was a640fd6 at the start
of every run. Plans were run as generated; there was no operator intervention.

## Completion: 2 of 3 reported complete; the third was reported failed with a complete analysis

| Rep | FlowAgent status | Steps | Repaired by FlowAgent | Wall | High-confidence peaks |
|---|---|---|---|---|---|
| 0 | completed | 11 | 2 | 59 min | 20,125 |
| 1 | completed | 11 | 3 | 113 min | 15,849 |
| 2 | **failed** (final output check) | 12 | 4 | 64 min | 15,843 |

## Input integrity, measured

`gzip -t` was run on every downloaded FASTQ before cleanup (`rep*/run/gzip_test.tsv`).
All four files passed in all three runs, and their sizes equal the byte counts ENA
lists (358,715,536; 366,469,496; 325,066,084; 331,550,052). bowtie2 input for
SRR2920476 was 7,350,428 pairs in reps 0 and 1 and 7,349,264 in rep 2; rep 2's plan
used different fastp trimming settings, and its raw FASTQs are byte-identical in size
to the others.

So none of these three runs had a damaged FASTQ, and the new check was never
exercised on the failure it was written for.

## Metrics against the Corces consensus (590,650 peaks, hg19)

| Rep | Candidate | Precision | Recall | Jaccard | In results table |
|---|---|---|---|---|---|
| 0 | 20,125 | 0.998 | 0.055 | 0.023 | yes |
| 1 | 15,849 | 0.998 | 0.043 | 0.019 | yes |
| 2 | 15,843 | 0.998 | 0.043 | 0.019 | no: run reported failed (`rep2/metrics_reported_failed.json`) |

Candidate-selection rule as before: the set the plan labels high-confidence.

Parameters each plan chose:

| Rep | MACS3 call | High-confidence filter |
|---|---|---|
| 0 | `--broad --broad-cutoff 0.1 -q 0.05` | overlaps both replicates, not blacklisted, -log10 q > 2 |
| 1 | `--broad --broad-cutoff 0.1 -q 0.01` | -log10 q > 5, overlaps both replicates, not blacklisted |
| 2 | `--broad --broad-cutoff 0.1 -q 0.05` | -log10 q > 5, not blacklisted, overlaps both replicates |

## What the new output check did

The check logs only when it finds something, so a passing check leaves no line in
`run.log`. Its behaviour on the FASTQ download step is therefore known only as
"no damage reported" in all three runs.

It did act in reps 1 and 2, on the wrong file:

1. **It deleted another step's unfinished download.** The plan downloads the blacklist,
   the FASTQs and the bowtie2 index in parallel. When the small blacklist step
   finished, the check examined every file written in the run directory since that
   step started, found `raw_data/hg19.zip` (the 3.4 GB index archive, still being
   written by the index step), reported it as "a damaged or truncated archive" and
   removed it (`rep1/run/run.log` line 310; `rep2/run/run.log` line 224). The index
   step then failed with `unzip: cannot find or open raw_data/hg19.zip`. FlowAgent's
   recovery downloaded the archive again. In rep 1 this roughly doubled the wall time.
   Rep 0's plan started the same three downloads in parallel and was not affected; I
   did not determine why, so the behaviour is intermittent as far as these runs show.
2. **It turned a completed analysis into a reported failure (rep 2).** The recovery
   command for the index step deleted `hg19.zip` after extracting it, to save disk.
   All later steps ran and FlowAgent's own summary says the run did what was asked,
   but the final check reported `missing output: download_hg19_bowtie2_index:
   raw_data/hg19.zip is MISSING` and the run exited as failed.

Neither behaviour was caused by damaged data. The same mechanism could remove a FASTQ
that a parallel step is still downloading.

## Side by side with c3f0584

| Commit | Rep | Status | Candidate | Precision | Recall | FASTQ integrity |
|---|---|---|---|---|---|---|
| c3f0584 | 0 | completed | 15,849 | 0.998 | 0.043 | not measured |
| c3f0584 | 1 | completed | 17,690 | 0.998 | 0.049 | not measured |
| c3f0584 | 2 | failed, one FASTQ damaged (inferred) | not scored | | | not measured |
| a640fd6 | 0 | completed | 20,125 | 0.998 | 0.055 | 4 of 4 ok |
| a640fd6 | 1 | completed | 15,849 | 0.998 | 0.043 | 4 of 4 ok |
| a640fd6 | 2 | failed, final output check | not scored in table | | | 4 of 4 ok |

## Limits

- Three runs, one model, one machine. No run had a damaged FASTQ, so these runs do not
  show whether the new check stops a run at a damaged download.
- Precision against a pan-lineage consensus shows the peaks lie in known open
  chromatin. Recall is bounded far below 1 for one cell type.
- MACS3 was used where the prompt asked for MACS2, in all three runs.
