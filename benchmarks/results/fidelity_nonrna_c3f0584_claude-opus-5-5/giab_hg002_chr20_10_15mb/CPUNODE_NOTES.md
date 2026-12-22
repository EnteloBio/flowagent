# giab_hg002_chr20_10_15mb on a separate CPU node — notes

Date: 2026-12-22. Node: CPU node `cpu-8c32g` (`nproc` 8, `free` reports 26 GB,
kernel string `4.19.0-gvisor`). Tool environment built with
`benchmarks/setup_fidelity_env.sh`; bwa 0.7.19-r1273, samtools 1.25, GATK 4.6.2.0.

## Result in one paragraph

**This node does not meet the precondition.** `bwa mem -t 8` segfaults here as it
does on the workspace CPU machine. Following the task rule, only run 1 was done;
runs 2 and 3 were not started. Run 1 completed unaided, but its plan chose
`bwa mem -t 4`, so it does not test the 8-thread condition. The question "does
FlowAgent complete this case unaided where `bwa mem -t 8` works" is still untested.

## Precondition check: bwa thread count on this node

Run outside FlowAgent, inside the `fidelity` env, on run 1's own files
(`raw_data/reference/chr20.fa` index, `raw_data/reads/HG002_region_{1,2}.fastq.gz`),
SAM to a file or to `grep -vc '^@'`. stderr of each is in
`cpunode_rep1/bwa_thread_check/`.

| `bwa mem -t` | Exit code | Alignment records |
|---|---|---|
| 8 (first try) | 139 | 0 |
| 8 (second try) | 139 | 0 |
| 8 (third try) | 139 | 0 |
| 7 | 139 | 0 |
| 6 | 0 | 2,137,650 |
| 5 | 0 | 2,137,650 |
| 4 | 0 | 2,137,650 |

The 8-thread crash took about 15 s and used under 0.7 GB resident memory, so it is
not an out-of-memory kill. The last stderr lines before the crash are ordinary
`mem_pestat` messages. 7 threads was tried once, 6 and 5 once each.

The earlier notes recorded the crash on the workspace CPU machine at 8 threads with
4 and 2 working. This node adds that 7 also crashes and 5 and 6 work. I did not
check whether the workspace CPU machine runs the same kernel/sandbox, so I do not
claim a shared cause.

## Run 1 (`cpunode_rep1/`)

| Fact | Value | Source |
|---|---|---|
| Outcome | completed, no operator intervention | `run/run.log`: "Workflow completed successfully" |
| Failed step | none | |
| `bwa mem` threads chosen by the plan | **4** | `run/flowagent_output/workflow.json` |
| Steps planned | 10 | `workflow.json` |
| Steps repaired by FlowAgent recovery | 0 | no "recovered successfully via LLM" in `run.log` |
| Wall time | 414.2 s | driver `[done]` line (`rc=0`) |
| Final VCF | `results/giab_hg002_chr20/variants/HG002.chr20_10-15Mb.vcf.gz` | |
| VCF sample / contig / records | HG002 / chr20 / 7,854 (pos 10,002,077 to 14,998,573) | `bcftools` |
| Variant sites vs earlier `candidate.vcf.gz` | identical (chrom, pos, ref, alt; 7,854 lines each) | `cmp` |
| Operator interventions | 0 | |

The driver printed `produced=False` because the plan wrote its VCF to a path other
than the case's `output_relpath` (`results/gatk/variants.vcf.gz`). The VCF exists at
the path above.

Metrics (`cpunode_rep1/metrics.json`, same scorer and inputs as before):

| | Candidate | Truth | Precision | Recall | F1 |
|---|---|---|---|---|---|
| All | 7,120 | 7,119 | 0.9972 | 0.9973 | 0.9973 |
| SNPs | 6,049 | 6,044 | 0.9967 | 0.9975 | 0.9971 |
| Indels | 1,071 | 1,075 | 1.0000 | 0.9963 | 0.9981 |

These equal the earlier result, as expected from identical sites.

Recorded in table C-b17603f19fc5 as row
`giab_hg002_chr20_10_15mb@c3f0584-claude-opus-5-5-cpunode-rep1`.

## Runs 2 and 3

Not run. Reason: precondition failed (rule in the task). No rows recorded for them.

## Code version

`git rev-parse --short HEAD` was `c3f0584` on `AC-openmodels` when run 1 started
(14:02:21 UTC; `run/commit.txt`). The repository is shared, and someone else moved
it while I was working (`git reflog`):

- 14:07:09 UTC, during run 1: a commit `e96761e` was made on top of c3f0584.
  `git diff c3f0584 e96761e -- flowagent setup.py pyproject.toml` is empty and
  `bench_fidelity_run.py` is unchanged, so FlowAgent source was still c3f0584.
- 14:10:27 to 14:11:15 UTC, after run 1 ended (14:09:18): a rebase onto
  `origin/AC-openmodels` moved HEAD to `61b541e`, which changes
  `flowagent/core/` (for example `workflow_manager.py`, new `integrity.py`).

So run 1 ran c3f0584 FlowAgent source. Scoring and recording were done after the
rebase; the scripts used for that (`score_vcf_fidelity.py`,
`write_replicate_outcome.py`, `record_nonrna_fidelity_row.py`) do not differ
between e96761e and 61b541e. **The working tree is no longer c3f0584**, so any
further run from this checkout would be on 61b541e unless the checkout is changed.
I did not change it.

## Limits

- One run on this node, with a 4-thread plan. It is a second unaided completion
  of a 4-thread plan and says nothing about 8-thread plans.
- Across the four HG002 plans generated so far, two chose 8 threads and two chose 4
  (rep 1 and this run). That is too few to estimate how often a plan picks 8.
- The bwa crash was characterised only by thread count on one input. I did not
  test another bwa build, bwa-mem2, or a non-sandboxed machine, so the cause is
  not identified.
- All earlier limits in `NOTES.md` apply (allele-level match only, reads not
  independent of the truth set, 5 Mb window, prescriptive prompt).

## Files

- `benchmarks/run_hg002_cpunode.sh`: runner used for run 1 (runs the driver, then
  archives; never edits or resumes a plan).
- `cpunode_rep1/run/`: `run.log`, `prompt.txt`, `commit.txt`, `flowagent_output/`.
- `cpunode_rep1/results/`: final VCFs and indexes, flagstat, duplicate metrics.
- `cpunode_rep1/metrics.json`, `cpunode_rep1/outcome.json`.
- `cpunode_rep1/bwa_thread_check/`: bwa stderr for the thread-count checks
  (`t8.err`, `t4.err` from the first pass; `rep_t8.err` holds the last of the two
  repeat 8-thread tries, `rep_t7.err`, `rep_t6.err`, `rep_t5.err`).
