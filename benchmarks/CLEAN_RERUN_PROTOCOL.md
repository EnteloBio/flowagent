# Clean fidelity re-run on main `e56d07e`: protocol for every agent

Requested by Adam Cribbs, 2026-12-23: all seven fidelity cases, three repeats
each, `claude-opus-5-5`, current `main` (commit `e56d07e`). Earlier runs are in
`benchmarks/old_results/superseded_2026-12-23/` and must not be reused, copied
from or mixed in. Read them for background only.

## Update 2026-12-23 20:30 UTC: RNA-seq cases move to `850dbe9`

`main` was fast-forwarded to `850dbe9`. It changes the differential-expression
step (a limma-voom or edgeR script is written when the request names one) and
lets the request check read small scripts that a command names. Decision by
Adam Cribbs:

- The 12 completed non-RNA repeats (SUZ12, ER, ATAC, HG002) stay on `e56d07e`.
- All three RNA-seq cases are run three times each on `850dbe9`, archived under
  `benchmarks/results/fidelity_rna_850dbe9_claude-opus-5-5/<case_id>/rep<N>/`.
- Everything under `fidelity_rna_e56d07e_claude-opus-5-5/` is the record of the
  earlier attempts on `e56d07e` and stays untouched. Machine-failure numbering
  restarts at 1 in the new directory.
- Wherever the rules below say `e56d07e`, RNA-seq runs now check for `850dbe9`.

## Rules

1. **No operator interventions.** Never edit a generated plan, never resume a
   run, never change a thread count or any command by hand. A run that fails is
   recorded as failed. That is a reportable result.
2. Each repeat is planned from scratch in a fresh node-local directory under
   `$HOME`. Runs on one machine go one at a time, with nothing else running.
3. The checkout must be on `main` at `e56d07e`. Check
   `git rev-parse --short HEAD` before every run. If it differs, stop and
   message the coordinator. Do not commit, push, pull, switch branch or stash.
4. Do not edit FlowAgent source (`flowagent/`). Benchmark scripts under
   `benchmarks/` may be adapted minimally (for example output directory names);
   say what you changed.
5. Verify every reported number from files on disk. Never print API keys.
6. If a repeat fails for a reason that belongs to the machine and not to
   FlowAgent (a tool that cannot run here, a download that cannot complete),
   do not repeat the same failure three times. Record the first, diagnose it
   on the smallest case, and message the coordinator before continuing.

7. **Machine-specific failures are not FlowAgent failures** (decision by Adam
   Cribbs, 2026-12-23). An attempt that stops for a cause belonging to this
   platform is not one of the three repeats. Two causes qualify so far:
   `bwa mem` segfaulting at 8 or more threads under the gVisor sandbox, and a
   node with no prebuilt R packages. To qualify, the cause must be shown
   outside FlowAgent on the attempt's own files (for example the same command
   crashing by hand and working with a setting the machine supports).
   - Move the attempt to `<case_id>/machine_failure_attempt_<k>/`, keep all its
     files, and set `run_status` to `"machine_failure"` in its `outcome.json`.
   - Run a fresh repeat in its place, planned from scratch as usual, until the
     case has three repeats that either completed or failed for a reason that
     belongs to FlowAgent. Stop and message the coordinator after three
     machine failures in one case.
   - Every excluded attempt is counted and reported beside the results. A
     failure whose cause is uncertain stays a failed repeat.

## Setup on a new node

- Build the tools with `benchmarks/setup_fidelity_env.sh` (micromamba env
  `fidelity` under `$HOME`, FlowAgent installed editable from the workspace root).
- Run as `MAMBA_ROOT_PREFIX=$HOME/micromamba $HOME/bin/micromamba run -n fidelity ...`.
- `ANTHROPIC_API_KEY` is in the environment. Use `LLM_PROVIDER=anthropic
  LLM_MODEL=claude-opus-5-5`.
- Check `df -h $HOME` before large downloads. Large inputs stay under `$HOME`
  and are deleted after each repeat is archived.
- On earlier machines here `fasterq-dump` was broken and long HTTPS transfers
  dropped. Check before assuming either.

## Driver

`python bench_fidelity_run.py --cases <config> --case <case_id> --model claude-opus-5-5
--results-base <fresh $HOME dir> --timeout-hours <h>` from `benchmarks/`.
`run_nonrna_replicates.sh` and `run_hg002_cpunode.sh` show the full pattern,
including what to archive and the `gzip -t` test of every downloaded FASTQ
before cleanup. Do the `gzip -t` test for every case.

## Archive layout (shared filesystem, small files only)

`benchmarks/results/<group>_e56d07e_claude-opus-5-5/<case_id>/rep<N>/`, N = 1, 2, 3,
where `<group>` is `fidelity_nonrna` for the peak and variant cases and
`fidelity_rna` for the RNA-seq cases. Each repeat directory holds:

- `run/run.log`, `run/prompt.txt`, `run/commit.txt`, `run/gzip_test.tsv`,
  `run/flowagent_output/` (plan, manifest, reports)
- the small result files the score was computed from (VCF, DE table, QC text)
- `metrics.json`: the scorer's output, only when FlowAgent reported the run
  complete and the requested output exists
- `outcome.json` with exactly these keys:
  `case_id` (str), `assay` (str), `replicate` (int), `model` (str),
  `commit` (str), `machine` (str, e.g. "CPU node cpu-16c64g"),
  `run_status` ("completed" or "failed"), `failed_step` (str or null),
  `failure_reason` (one sentence or null), `n_manual_interventions` (int, must be 0),
  `wall_seconds` (float), `n_steps_planned` (int),
  `n_steps_recovered` (int, FlowAgent's own automatic repairs),
  `candidate_path` (str or null, the file that was scored)

Do not write to any results table. The coordinator builds one table from the
`outcome.json` and `metrics.json` files when all runs are in.

Write a short `NOTES.md` in each case directory: what each repeat's plan chose
(tools, key parameters), what failed and why, and anything a reader needs to
interpret the scores.
