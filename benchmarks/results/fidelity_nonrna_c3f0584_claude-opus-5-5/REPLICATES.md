# Non-RNA fidelity cases, claude-opus-5-5 on AC-openmodels c3f0584 — three replicates

Each replicate plans from scratch from the same prompt (`config/fidelity_cases_nonrna.yaml`)
and runs on the workspace CPU machine (8 vCPU, 15 GB). Replicate 0 was run on
2026-12-21; replicates 1 and 2 with `run_nonrna_replicates.sh` on 2026-12-22, one
case at a time. Plans were run as generated. Per-replicate artifacts are in
`<case>/` (replicate 0) and `<case>/rep1`, `<case>/rep2`.

## Completion: 9 of 12 unaided, 2 with one operator change, 1 failed

| Case | Rep 0 | Rep 1 | Rep 2 |
|---|---|---|---|
| SUZ12 ChIP-seq | completed | completed | completed |
| ER ChIP-seq | completed | completed | completed |
| ATAC-seq monocytes | completed | completed | **failed** |
| HG002 chr20:10-15 Mb | completed after operator change | completed | completed after operator change |

"Completed" includes steps that failed once and were repaired by FlowAgent's own
recovery (one to three per run; a FastQC flag error in every run).

## Metrics

| Case | Rep | Called | Precision | Recall | Jaccard | F1 |
|---|---|---|---|---|---|---|
| SUZ12 | 0 | 8,573 | 0.358 | 0.798 | 0.191 | |
| SUZ12 | 1 | 10,546 | 0.308 | 0.846 | 0.161 | |
| SUZ12 | 2 | 7,503 | 0.394 | 0.772 | 0.207 | |
| ER | 0 | 65,040 | 0.966 | 0.869 | 0.092 | |
| ER | 1 | 57,179 | 0.984 | 0.780 | 0.069 | |
| ER | 2 | 57,179 | 0.984 | 0.780 | 0.069 | |
| ATAC | 0 | 15,849 | 0.998 | 0.043 | 0.019 | |
| ATAC | 1 | 17,690 | 0.998 | 0.049 | 0.021 | |
| ATAC | 2 | not scored (run failed) | | | | |
| HG002 | 0, 1, 2 | 7,120 | 0.997 | 0.997 | | 0.997 |

References: SUZ12, ENCODE IDR thresholded peaks (4,299); ER, deposited GSM798425 peaks
lifted to hg19 (67,123); ATAC, Corces pan-lineage consensus (590,650); HG002, GIAB
v4.2.1 within high-confidence regions (7,119).

## Why the numbers differ between replicates

The inputs are the same each time. The differences come from analysis choices the
model makes when it writes the plan:

- **SUZ12.** Rep 0 removed duplicates and blacklisted regions; rep 1 removed duplicates
  and kept `--keep-dup all`; rep 2 removed duplicates, pooled the BAMs, and
  called with MACS3's default duplicate setting. All three used q < 0.05 and the same matched control (ENCFF000WUW).
- **ER.** Rep 0 called at q < 0.05 on the sorted alignments, leaving duplicate handling
  to MACS3's default; reps 1 and 2 removed duplicates from the alignments first and
  called at q < 0.01, and produced identical peak files.
- **ATAC.** "High-confidence" was defined each time as pooled peaks above a q-value
  cutoff that overlap a peak in both replicates, but the cutoffs differed
  (-log10 q > 5 with broad-cutoff 0.1 in rep 0; > 2 with broad-cutoff 0.05 in rep 1).
- **HG002.** All three plans used bwa mem, GATK MarkDuplicates and HaplotypeCaller, and
  gave identical variant sites. Identical output shows the pipeline is deterministic
  given the same plan; it is not three independent confirmations of accuracy.

## The two runs that needed an operator change (HG002 reps 0 and 2)

The plan used `bwa mem -t 8`, which segfaults on this machine (reproduced outside
FlowAgent; 4 and 2 threads work). FlowAgent's recovery proposed no patch. Changing 8
to 4 in the plan and running `flowagent run --resume` completed all 13 steps. Rep 1's
plan happened to choose 4 threads and completed unaided. Whether these two runs
would complete unaided on another machine is untested.

## The run that failed (ATAC rep 2)

`SRR2920476_2.fastq.gz` was damaged in transfer. This plan's download step had no
integrity check; the plans in reps 0 and 1 ran `gzip -t` on each file. FastQC aborted
partway through the file, FlowAgent's recovery judged it an input problem it should
not patch around, and the run was reported as failed.

The later steps still ran and produced a peak set from the partial data: bowtie2 saw
6,398,477 pairs for that sample against 7,350,428 in the other replicates. Those
peaks score precision 0.998 and recall 0.054 (`rep2/metrics_partial_input.json`), but
they are not counted as a result because one input was incomplete. The raw file was
deleted by the runner's cleanup before I could run `gzip -t` on it, so the damage is
inferred from the read count and the FastQC abort.

## Re-run of the ATAC case on later code

The ATAC case was run three more times on a640fd6, which adds a check on the files
each step writes. Those runs are reported separately in
`../fidelity_nonrna_a640fd6_claude-opus-5-5/REPLICATES.md` and are not pooled with the
runs above. HG002 was also run once on a separate CPU node; see
`giab_hg002_chr20_10_15mb/CPUNODE_NOTES.md`.

## Limits

- One model, one code version, one machine, three replicates per case.
- Network transfers on this machine are unreliable, which affects every run's
  download step and caused the one failure.
- ER, ATAC and HG002 prompts name the specific runs or file. The series-level GEO
  cases were not run.
- MACS3 was used in every peak-calling run where the prompt asked for MACS2.
