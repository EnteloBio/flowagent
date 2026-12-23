# gse152418_covid_blood_de, claude-opus-5-5, main `850dbe9`: notes

Machine: a new CPU node `cpu-16c64g` (`nproc` 16, 58.8 GB RAM seen by `free`,
99 GB node-local disk, kernel string `4.19.0-gvisor`), first booted about
20:30 UTC on 2026-12-23. Protocol: `benchmarks/CLEAN_RERUN_PROTOCOL.md`.

## Reset diagnosis (outside FlowAgent, before any counted run)

**Finding: `fasterq-dump` with more than 2 threads does not work on this node,
and its failure is sometimes followed within seconds by a restart of the
node's sandbox.** The plan's download command calls `fasterq-dump {}
--split-files` with no thread option, which means 6 threads.

Method: the plan's early commands were run by hand, one at a time, on
GSE152418's first run (SRR12007821: 315 MB `.sra`, single-end, 101 bp,
10,691,439 spots). A line was written to the shared disk before each command
and its exit code after it. sra-tools 3.4.1 from bioconda in a minimal env.
Files are in `reset_diagnosis/`.

| Command | Tries | Worked | Exit 1, no message, no FASTQ | Followed by a node reset |
|---|---|---|---|---|
| `esearch \| elink \| efetch -format runinfo` | 1 | 1 (68 runs) | 0 | 0 |
| `prefetch` | 4 | 4 | 0 | 0 |
| `fastq-dump --split-files` (older tool) | 1 | 1 | 0 | 0 |
| `fasterq-dump --split-files --threads 1` | 3 | 3 | 0 | 0 |
| `fasterq-dump --split-files --threads 2` | 3 | 3 | 0 | 0 |
| `fasterq-dump --split-files --threads 3` | 2 | 0 | 1 | 1 |
| `fasterq-dump --split-files` (default, the plan's form) | 6 | 0 | 4 | 2 |

Every successful conversion wrote the same 3,034,690,020-byte FASTQ. The
failures took about 3 seconds, returned exit code 1 and wrote nothing to
stderr. `vdb-validate` reports the `.sra` consistent. Memory in use stayed
between 166 and 168 MB in every log line. Threads 4 and 5 were not tested,
because each failing test can cost a node reset.

The three resets and the log line each log ends on:

| Boot time (UTC, from `/proc/uptime`) | Last line written before the reset | Log |
|---|---|---|
| about 20:33 | default `fasterq-dump`, try 2 of the probe, started 20:32:59 | `fasterq_dump_probe.tsv` (try 1 line), `diagnosis.log` |
| about 20:45:41 | `BEGIN fqd_default_try1` at 20:45:36 | `diagnosis2.log` |
| about 20:49:14 | `BEGIN fasterq-dump ... --threads 3 try 2` at 20:49:11 | `diagnosis3.log` |

The first boot time is less exact: uptime was 577 s at 20:42:39, which gives
20:33:02.

In the first pass the two default tries inside `diagnose_gse152418_reset.sh`
and one more by hand all returned exit 1 without a reset, so a silent failure
does not always bring the node down: of 8 failing tries, 3 were followed by a
reset.

Other observations: the runinfo query printed `curl: (56) Unexpected TLS EOF`
errors from efetch and still returned all 68 rows with exit 0. GSE152418 has 68
runs for 34 samples (two runs per sample), 78.7 Gbases, 23.1 GB of `.sra`.

### What this does and does not establish

- It establishes, by hand and with a working setting on the same file, that
  the conversion command in the plan fails on this node and can reset it. This
  is the kind of evidence protocol rule 7 asks for.
- It fits the earlier losses: both `e56d07e` attempts at this case died 72 and
  86 seconds after launch, about when the download step reaches its first
  `fasterq-dump`; GSE52778 had runs with a prefetch directory and no FASTQ
  (the silent exit 1) and was reset five times in its download step, once with
  `fasterq-dump SRR1039516` as the largest process in the last sample.
- It does not explain why GSE60450 converted 12 runs twice on the first node,
  or why 13 of 16 GSE52778 runs converted, with the same default command. The
  failure may depend on the run. I tested one run on one node.
- The mechanism is not known. A multithreaded tool dying under the gVisor
  sandbox above some thread count is the same pattern as `bwa mem` at 8 or
  more threads, but nothing here shows the two share a cause.

Scripts: `benchmarks/diagnose_gse152418_reset.sh` (as given),
`benchmarks/diagnose_fasterq_dump_threads.sh`,
`benchmarks/diagnose_fasterq_dump_reset.sh`,
`benchmarks/diagnose_fasterq_dump_threshold.sh` (added by me).

## Every reset and node disappearance on 2026-12-23, all cases (UTC)

Times are boot times read from `uptime` or `/proc/uptime` after the event, so
each is good to about a minute unless a monitor sample pins it down. Sources:
the NOTES.md of each case and `benchmarks/RNA_NODE_PROVISIONING.md`.

| Time | Node | What was running | Run started | Evidence of what the node was doing |
|---|---|---|---|---|
| about 08:24 | second (T-49dc8d79b929) | GSE52778 attempt 1, `download_fastq_files` | 07:06:23 | none saved |
| about 11:25:30 | second | GSE52778 attempt 2, `download_fastq_files` | 09:41:56 | last sample 11:25:29, 337 MB RAM |
| about 14:17:26 | first (RNA-seq agent) | GSE152418 attempt 1, `download_fastq_files` began 14:17:03 | 14:16:14 | last sample 14:17:12 |
| about 14:37 | second | GSE52778 attempt 3, `download_fastq_files` | 12:10:33 | last sample 14:36:19; SRR1039513, 515, 516 had no FASTQ at 14:31 |
| about 14:59:51 | first | GSE152418 attempt 2, shortly after `download_geo_metadata` | 14:58:25 | last sample 14:59:23 |
| about 15:15 | first | nothing; node disappeared from the workspace | | |
| about 16:45 | third (T-14410c984d4b) | GSE52778 attempt 4, `download_fastq_files` | 15:02:05 | last sample 16:44:35, largest process `fasterq-dump SRR1039516` |
| about 18:30 | third | GSE52778 attempt 5, `download_fastq_files` | 17:13:01 | last sample 18:29:25 |
| about 20:33 | fourth (this task) | hand diagnosis, default `fasterq-dump` | | `reset_diagnosis/` |
| about 20:45:41 | fourth | hand diagnosis, default `fasterq-dump` | | `reset_diagnosis/diagnosis2.log` |
| about 20:49:14 | fourth | hand diagnosis, `fasterq-dump --threads 3` | | `reset_diagnosis/diagnosis3.log` |

Ten resets and one disappearance. All ten resets came while a FASTQ download
step or a hand-run `fasterq-dump` was active. No reset was recorded during any
non-RNA case, during the two 3.5 h GSE60450 runs, or while a node was idle.

## Counted repeats

None. The user cancelled the RNA-seq runs on 2026-12-23 after the diagnosis
above, before any counted run of this case or of `gse60450_mammary_de` was
started on `850dbe9`. There is no DE table, `metrics.json`, `outcome.json` or
score for this case on `850dbe9`.

State left behind: the full tool env was being rebuilt on the node when the
cancellation arrived and the build was interrupted; the frozen R list was not
confirmed installed. `benchmarks/run_rna_replicate.sh` now expects commit
`850dbe9` (the one change I made to it).
