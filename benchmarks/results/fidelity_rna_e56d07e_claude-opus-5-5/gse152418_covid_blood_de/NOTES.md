# gse152418_covid_blood_de: clean re-run on main e56d07e, claude-opus-5-5

Machine: CPU node cpu-16c64g (the node that ran GSE60450 rep1 and rep2).
Runner: `benchmarks/run_rna_replicate.sh`. No plan was edited, nothing resumed.
Reference `references/gse152418_covid_blood_DE.tsv`: 53,704 genes, built with
`make_reference_gse152418.R`.

No repeat of this case has run to an end yet. Two attempts were lost to
restarts of the node's sandbox, and the node was then removed from the
workspace.

## machine_failure_attempt_1 (launched 14:16:14 UTC, lost at about 14:17:26)

- Plan (from `run/live/workflow.json`, copied by the monitor before the
  restart): 13 steps, same shape as the GSE60450 plans. Reference Ensembl
  release 112, `Homo_sapiens.GRCh38.cdna.all.fa.gz` and
  `Homo_sapiens.GRCh38.112.gtf.gz`. Download command
  `xargs -I{} sh -c 'prefetch {} && fasterq-dump {} --split-files && gzip {}*.fastq'`.
  Sample sheet labels `COVID,Healthy`.
- `download_fastq_files` began at 14:17:03. Last monitor sample 14:17:12:
  338 MB of 58,824 MB memory in use, `/tmp` 1 MB, `$HOME` 11 GB used and
  89 GB free, load 0.00.
- `/proc/uptime` read at 14:45:48 was 1,702 s, so the sandbox booted at about
  14:17:26. `$HOME` was empty afterwards: run directory and tool environment
  gone. `wall_seconds` 72 in `outcome.json` is launch to that boot time.
- The operator made tool calls at about 14:16:02, 14:17:05 and from 14:18, so
  the restart did not follow a period of operator silence.
- The same shell command that launched this run had, seconds earlier, deleted
  the previous 53 GB run directory. Not shown to be related.

## machine_failure_attempt_2 (launched 14:58:25 UTC, lost at about 14:59:51)

- Environment rebuilt first (see `benchmarks/RNA_NODE_PROVISIONING.md`); the
  node had been idle for several minutes and nothing was deleted near the
  launch.
- Plan: 13 steps (from `run/live/workflow.json`).
- Steps began at 14:58:56. Last monitor sample 14:59:23: 333 MB memory in
  use, `/tmp` 1 MB, 92 GB free, load 0.00, last step seen
  `download_geo_metadata`. Whether `download_fastq_files` had started is not
  known; in attempt 1 it started 25 s after the metadata step.
- `/proc/uptime` read at 15:14:41 was 890 s, so the sandbox booted at about
  14:59:51. `$HOME` was empty again. `wall_seconds` 86 is launch to boot.

## What is and is not established

- Both restarts came within about 90 seconds of launch and within about 60
  seconds of the GEO metadata step, with memory, `/tmp` and disk nearly idle.
  The two GSE60450 runs on the same node ran 3.5 h each without a restart.
- Two events at the same point of the same case suggest that a command early
  in this case's plan triggers the restart, but this has not been tested. A
  step-by-step reproduction outside FlowAgent
  (`benchmarks/diagnose_gse152418_reset.sh`: runinfo query, then `prefetch`,
  `fasterq-dump`, `gzip` on the first runs, logging to the shared disk before
  each command) was written but could not be run: at about 15:15 UTC the node
  disappeared from the workspace's compute list and commands fell back to the
  shared workspace machine. The script was stopped there after 12 seconds,
  before it had created anything.
- Rule 7 asks for the cause to be shown outside FlowAgent. What is shown is
  that the platform wiped the node twice; what triggered it is unknown.

## Final state when the task was closed (2026-12-23)

- Counted repeats: none. rep1, rep2 and rep3 were not run.
- machine_failure_attempt_1 and machine_failure_attempt_2: excluded under
  rule 7; both lost to restarts of the node's sandbox.
- The coordinator closed the task without requesting another node, after
  GSE52778 had also been reset in its download step on other nodes. The hand
  diagnosis (`benchmarks/diagnose_gse152418_reset.sh`) was never run on a
  node, so the trigger of the restarts remains unknown.
- No DE table, `metrics.json` or score exists for this case.
