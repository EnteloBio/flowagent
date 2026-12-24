# gse52778_dex_de, claude-opus-5-5, main `e56d07e`: clean re-run notes (second node)

Date: 2026-12-23. Machine: CPU node `cpu-16c64g` (`nproc` 16, 58.8 GB RAM seen
by `free`, 99 GB node-local disk, `/tmp` RAM-backed 31 GB, kernel string
`4.19.0-gvisor`). Protocol: `benchmarks/CLEAN_RERUN_PROTOCOL.md`. Runner:
`benchmarks/run_clean_replicate_e56d07e.sh` with driver scoring on and a 24 h
timeout. No plan was edited, nothing was resumed, no operator intervention.

## For whoever runs this case next

1. This node reset three times in the download step, at 78, 103.5 and 146 min,
   with memory and disk far from their limits (traces:
   `machine_failure_attempt_2/run/monitor.tsv`, `_3/run/monitor.tsv`). Run the
   sampler `benchmarks/run_monitor.sh` so a reset leaves evidence.
2. SRR1039513, SRR1039515 and SRR1039516 produced no FASTQ under this plan's
   download command; expect a step failure there. Reason not captured.
3. If all 16 runs convert, the plan needs about 104 GB on a 99 GB disk.
4. Run `micromamba clean --all -y` after provisioning (frees about 1.6 GB).
5. The frozen R provisioning command leaves `bcftools` unable to load
   (`libcrypto.so.1.0.0` missing) on this node. This case's plans do not call
   bcftools, but any variant-calling run on a provisioned node will hit it; see
   the HG002 notes, "Environment during attempt 4".
6. The reference table `benchmarks/references/gse52778_himes_DE.tsv` is built
   (33,469 genes).

Details for each point are below.

## Result

**No repeat of this case finished on this node, so there are no scores.** Three
attempts were made. In each one the node's sandbox restarted during the FASTQ
download step and `$HOME` came back empty (run directory, log, downloads and
the tool env gone). All three are excluded under protocol rule 7 as machine
failures (count of excluded attempts: 3), and the case was stopped on this node
as the rule requires. The directories `rep1` to `rep3` do not exist here.

| Attempt | Directory | Started (UTC) | Reset after | Node uptime at reset | Agent check-ins during the run | RAM used / disk free in last sample |
|---|---|---|---|---|---|---|
| 1 | `machine_failure_attempt_1/` | 07:06:23 | about 78 min | about 2 h 04 | one at 14 min, then a silent wait | not sampled |
| 2 | `machine_failure_attempt_2/` | 09:41:56 | 103.5 min | about 3 h 01 | one at 16 min, then a silent wait | 337 MB / 55 GB |
| 3 | `machine_failure_attempt_3/` | 12:10:33 | about 146 min | about 3 h 11 | every 9 minutes | 338 MB / 42 GB |

Reset times come from `uptime` at the first check after each reset (09:20 up
57 min; 11:58:38 up 33 min; 14:42:17 up 5 min) and, for attempts 2 and 3, from
the last line of `run/monitor.tsv` (11:25:29 and 14:36:19). The uptime of
attempt 1's node at reset assumes the node booted shortly before my first
command at 06:21; I did not record its boot time.

## What the evidence shows about the cause

- **The run's own commands did not exhaust memory or disk.** Attempts 2 and 3
  were sampled once a minute by `benchmarks/run_monitor.sh` (read-only; it
  writes to the shared archive, never to the run directory). Peak RAM used was
  745 MB (attempt 2) and 747 MB (attempt 3) of 58,824 MB; `/tmp` stayed at
  1 MB; peak disk used was 59 GB and 70 GB of 99 GB. The largest process seen
  was `fasterq-dump` at about 600 MB resident.
- **Agent silence is not the cause.** Attempts 1 and 2 reset during long silent
  waits. Attempt 3 was checked every 9 minutes and reset 6 minutes after a
  check. The coordinator also reports that the other `cpu-16c64g` node survived
  silent waits of 7,200 s and 5,200 s during 3.5 h runs.
- **Cause not identified.** All three resets came in the same step, which
  writes tens of GB under `$HOME`. HG002 runs of 4 to 8 minutes on this node
  were never interrupted. I cannot tell whether this workload triggers the
  restart or whether the node is unstable regardless of workload. Attempt 1
  left almost no evidence (`run/driver_stdout.txt` and one progress check), so
  its classification rests on attempts 2 and 3 failing the same way.

## What the plans chose

The plans of attempts 2 and 3 are saved in `run/live/workflow.json`; their 13
step commands are identical. Attempt 1's plan was lost; its log line at 07:06
also said 13 steps and it reached the same step.

Steps: `create_directories`, `download_geo_metadata` (esearch | elink | efetch
runinfo), `extract_srr_ids`, `download_fastq_files`, `download_reference`
(Ensembl release 112 cDNA and GTF), `build_sample_sheet` (GEO family SOFT file,
`flowagent.utils.build_sample_sheet`), `fastqc`, `kallisto_index`,
`kallisto_quant` (4 samples in parallel, 2 threads each), `tximport` (tx2gene
from the GTF with rtracklayer), `generate_deseq2_script`, `deseq2`, `multiqc`.
The intended output is `results/rna_seq_kallisto/deseq2/deseq2_results.csv`,
the configured path.

The download step is
`cat GSE52778_srr_ids.txt | xargs -I{} sh -c 'prefetch {} && fasterq-dump {} --split-files && gzip {}*.fastq'`:
one run at a time, single-threaded `gzip`, prefetch directories kept. It is
slow here: 11 of 16 runs had been processed after 141 minutes.

### Two things the next node should expect from this plan

1. **Three runs produced no FASTQ.** At 14:31 UTC in attempt 3
   (`machine_failure_attempt_3/run/progress_check_1431utc.txt`), SRR1039513,
   SRR1039515 and SRR1039516 each had a prefetch directory but no FASTQ file,
   while eight other runs had both mates gzipped. One of the three chained
   commands failed for those runs. I do not have the error text, because the
   step's output is logged only when the step ends. These are the runs whose
   average read length in the runinfo is 87, 114 and 120 and not 126; whether
   that is the reason is untested. The plan's `kallisto_quant` step exits with
   "FAIL: no FASTQ" for a run with no files, and `xargs` returns non-zero when
   any item fails, so the download or quantification step is likely to fail
   and FlowAgent's recovery would have to act.
2. **Disk.** Measured sizes: `.sra` about 0.55 bytes per base, FASTQ.gz about
   0.90, uncompressed FASTQ about 4.2. If all 16 runs (57.2 Gbases) convert,
   the finished download is about 83 GB, plus about 8 GB of tool env and about
   16 GB of uncompressed FASTQ for the last run: about 104 GB wanted on a 99 GB
   disk. That projection was not reached, because of point 1.

## R packages and dependency installation

| Attempt | R packages named in the plan's dependency list | Already present | Installed during the run | Dependency phase |
|---|---|---|---|---|
| 1 | unknown (log lost) | | | |
| 2 | tximport, rtracklayer, rhdf5, DESeq2, GenomicRanges, readr, jsonlite | all | none; `conda install r-base>=4.2` ran for 7 s and changed nothing I could detect | 09:42:03 to 09:42:18, 15 s |
| 3 | tximport, rtracklayer, rhdf5, DESeq2, readr, GenomicRanges | all | none; `conda install r-base>=4.2` ran for 7 s | 12:10:41 to 12:10:57, 16 s |

No package outside the frozen list was requested. Source: lines 27 to 146 of
each `run/live/run.log`.

## Node setup

- `benchmarks/setup_fidelity_env.sh`, then the frozen R package command in
  `benchmarks/RNA_NODE_PROVISIONING.md`, verbatim, then
  `references/install_r_deps.R` (installed nothing further). Done three times,
  once before each attempt, because each reset wiped the env.
- Versions: `node2_package_versions.txt` (builds 1 and 2, identical) and
  `node2_package_versions_build3.txt`. Build 3 has `r-jsonlite` 2.1.0 where
  builds 1 and 2 had 2.0.0. Against the first RNA-seq node, this node has
  `r-base` 4.5.2 instead of 4.5.3 and a different `libxml2` build string; all
  `bioconductor-*` versions are identical.
- Between attempts 2 and 3 an HG002 repeat ran on this node and FlowAgent's
  recovery reinstalled bcftools there; that env was wiped before attempt 3.
- 13:39:43 UTC, during attempt 3, with the coordinator's permission:
  `micromamba clean --all -y` on the package cache. `df` used space went from
  60,222 MB to 58,610 MB. Nothing in the run directory was touched.
- Reference `references/gse52778_himes_DE.tsv` was absent and was built with
  `references/make_reference_gse52778.R`: 33,469 genes. It is on the shared
  filesystem and ready for the other node.
- `fasterq-dump` and `prefetch` 3.4.1 start on this node and converted 13 of
  the 16 runs they were given across attempt 3.

## Files

- `machine_failure_attempt_<k>/outcome.json`: `run_status` "machine_failure".
  `wall_seconds` is null in all three because the driver never returned; the
  time to reset is in the table above.
- `machine_failure_attempt_2/run/` and `_3/run/`: `monitor.tsv` (104 and 146
  one-minute samples), `live/run.log` and `live/workflow.json` (last copies
  before the reset), `driver_stdout.txt`.
- `benchmarks/run_monitor.sh`: the sampler. `benchmarks/run_clean_replicate_e56d07e.sh`
  starts and stops it for RNA-seq runs.

---

# Third node (task T-14410c984d4b), 2026-12-23 14:49 to 18:45 UTC

Machine: a new CPU node `cpu-16c64g` (same shape and kernel string as the
second node). Runner `benchmarks/run_clean_replicate_e56d07e.sh` with driver
scoring on, a 24 h timeout and the monitor running. No script was changed, no
plan edited, nothing resumed, no operator intervention.

## Result

**No repeat finished on this node either; there are still no scores for this
case.** Two attempts at rep1 were made. In both, the sandbox restarted during
`download_fastq_files` and `$HOME` came back empty. Both are filed under rule 7
(excluded attempts for this case: 5 in total, on two nodes). I stopped after the
second reset, as the task instructed. `rep1` to `rep3` do not exist.

| Attempt | Directory | Started (UTC) | Last monitor sample | Reset after | Node uptime at reset | RAM used / disk free in last sample | FASTQ state at last agent check |
|---|---|---|---|---|---|---|---|
| 4 | `machine_failure_attempt_4/` | 15:02:05 | 16:44:35 | about 103 min | about 1 h 56 | 565 MB / 56 GB | 16:24: 508 to 512 gzipped, 513 none, 514 compressing; `fasterq-dump SRR1039516` in the last sample |
| 5 | `machine_failure_attempt_5/` | 17:13:01 | 18:29:25 | about 77 min | about 1 h 45 | 337 MB / 69 GB | 17:58: 508 to 510 gzipped, 511 compressing |

Reset times: `uptime` gave "up 6 min" at 16:51:34 and "up 5 min" at 18:35:07.
The node first booted at about 14:49 (`up 0 min` at 14:49:48). Each attempt's
`run/reset_evidence.txt` lists the agent's check times and what was lost.

## What this adds to the evidence

- Peaks over the one-minute samples: RAM used 743 MB (attempt 4) and 742 MB
  (attempt 5) of 58,824 MB; disk used 58 GB and 43 GB of 99 GB; `/tmp` 1 MB.
  The run did not exhaust memory or disk.
- The node was checked by a command at 9 to 36 minute intervals and by a wait on
  the driver every 9 minutes. Check-ins did not prevent the resets.
- All five resets, on two nodes, came in this one step. No attempt of this case
  has got past it, so nothing here shows whether the node would survive the
  later steps. The cause is still not identified. The step is the common factor;
  whether it triggers the restart is untested.
- Both plans have the same 13 step commands as attempts 2 and 3 (compared
  command by command between `machine_failure_attempt_4` and `_5`; the download
  command is the same string quoted above).
- SRR1039513 again had a prefetch directory and no FASTQ (attempt 4, 16:24
  check), as in attempt 3. The step's output was again lost with the node, so
  the error text is still not captured.

## Node setup

Built twice (14:50 and 17:02 UTC): `setup_fidelity_env.sh`, the frozen command
in `RNA_NODE_PROVISIONING.md` verbatim, `micromamba clean --all -y`. Versions:
`node3_package_versions.txt` and `node3_package_versions_build2.txt` (one build
string differs between them, `r-statmod`). Against the first node: `r-base`
4.5.2, `r-jsonlite` 2.1.0 and another `libxml2` build, as on the second node's
third build. Nothing outside the frozen list was installed. The env was wiped
again by the 18:30 reset and has not been rebuilt.
