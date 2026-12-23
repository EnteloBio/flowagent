# gse60450_mammary_de: clean re-run on main e56d07e, claude-opus-5-5

Machine: CPU node cpu-16c64g (16 vCPU, 64 GB RAM, 99 GB node-local disk).
Runner: `benchmarks/run_rna_replicate.sh <case> <N>`; outcome written by
`benchmarks/write_rna_outcome.py`. No plan was edited and nothing was resumed.

## Node setup (before rep1)

- `benchmarks/setup_fidelity_env.sh` as written. It installs no R.
- Added to the same `fidelity` env with micromamba, so the reference scripts
  could run: `r-base` 4.5, `bioconductor-deseq2`, `-edger`, `-limma`, `-glimma`,
  `-org.mm.eg.db`, `-org.hs.eg.db`, `-airway`, `-summarizedexperiment`; then
  `references/install_r_deps.R` (installed BiocManager only, everything else
  was present).
- Not preinstalled: `tximport`, `rtracklayer`, `rhdf5`, `readr`.
- Pre-run check: `fasterq-dump --threads 4 SRR1552444` completed in 148 s
  (27,919,481 reads, 9.7 GB uncompressed FASTQ). The download tool works here.
- Reference `references/gse60450_fu_DE.tsv` built with
  `make_reference_gse60450.R`: 14,659 genes.

## machine_failure_attempt_1: stopped before any workflow step (wall 331.5 s)

Not one of the three repeats. Protocol rule 7 (decision by Adam Cribbs,
2026-12-23) names "a node with no prebuilt R packages" as a machine cause, so
this attempt is archived in `machine_failure_attempt_1/` with `run_status`
`"machine_failure"`. It was first archived as `rep1`, then as
`unprovisioned_attempt`; the files are unchanged apart from that one field.
The text below still calls it rep1 where it quotes the log.

What the plan chose: nothing was recorded. The archived `workflow.json` has
zero steps because FlowAgent stopped during dependency installation. The
dependency list the model produced (in `run/run.log`) names sra-tools,
entrez-direct, fastqc, kallisto, multiqc, python, r-base and the R packages
tximport, rtracklayer, rhdf5, limma and GenomicRanges, so the intended route
was kallisto, then tximport with a GTF-derived tx2gene, then limma-voom.

Sequence in `run/run.log`:

1. 06:37:28 dependency check starts. FlowAgent arms a 300-second alarm
   (`flowagent/core/workflow_manager.py`, `signal.alarm(300)`).
2. 06:37:43 `tximport` installed through BiocManager (7 s; it stays in the env).
3. 06:37:50 to 06:40:49 `rtracklayer` through BiocManager, 179 s, not installed
   afterwards. FlowAgent did not log the failure.
4. 06:40:49 `rhdf5` through BiocManager, compiling from source.
5. 06:42:28 the alarm fires: "Failed to install R package rhdf5: Dependency
   checking timed out", then "Dependencies not installed. Cannot execute
   workflow." No step ran, no data were downloaded, `gzip_test.tsv` is empty.

Diagnosis, reproduced outside the run in a scratch R library:
`BiocManager::install("rtracklayer")` fails on this node with
`Cannot find xml2-config` / `configuration failed for package 'XML'`. The node
has no libxml2 development files, so `XML`, `restfulr` and `rtracklayer`
cannot be built from source here. `rhdf5` has to compile its bundled HDF5
library, which did not finish in the 99 s left of the 300 s budget.

Classification: the cause is shared. The machine has no prebuilt copies of the
R packages the plan asked for and cannot compile one of them; FlowAgent
installs R packages from source under a fixed 300-second limit and treats the
timeout as fatal. A second repeat on the same node would meet the same
obstacle for `rtracklayer` and `rhdf5`, so repeats 2 and 3 were held under
protocol rule 6 and the coordinator was asked how to proceed.

Environment change caused by rep1: `tximport` is now installed in the
`fidelity` env. `conda install r-base>=4.2` changed nothing ("all requested
packages already installed"); the unquoted `>=4.2` wrote a stray file named
`=4.2` in the run directory.

## Provisioning before the counted repeats

2026-12-23 06:45 UTC: the frozen R package list in
`benchmarks/RNA_NODE_PROVISIONING.md` was installed (coordinator decision).
From rep2 on, `run_monitor.sh` samples memory, disk and the current step every
60 s into `run/monitor.tsv`; for rep1 it was started by hand at 09:22 UTC, so
rep1's samples cover only the last hour.

## rep1: failed, rejected by FlowAgent's own request check (wall 12,865.7 s)

All 13 planned steps ran, one after an automatic repair, and
`results/rna_seq_kallisto/deseq2/deseq2_results.csv` was written. FlowAgent
then reported "The run finished, but it did NOT do what was asked ... NOT MET:
Differential expression with edgeR/limma-voom" and exited with code 1. The
prompt asks for edgeR/limma-voom; the DE step is FlowAgent's fixed
`flowagent.utils.generate_deseq2_script`, which wrote a DESeq2 script. The
script itself carries the comment "the user intent mentions edgeR/limma-voom;
this pipeline step uses DESeq2 as specified". This is a FlowAgent failure, not
a machine one. No `metrics.json` is written because FlowAgent did not report
the run complete.

For information only, the rejected table was scored with the benchmark scorer
and the result saved as `rep1/score_of_rejected_output.json`: Spearman of
log2 fold change 0.978 over 14,093 shared genes, top-200 Jaccard 0.587. It is
not a fidelity result for this repeat.

What the plan chose:

- Reference: Ensembl release 112, `Mus_musculus.GRCm39.cdna.all.fa.gz` and
  `Mus_musculus.GRCm39.112.gtf.gz`.
- Download: `prefetch` + `fasterq-dump --split-files` + single-thread `gzip`,
  one run at a time. This step took 3 h 0 min 40 s of the 3 h 34 min run.
  12 FASTQ files, all pass `gzip -t`.
- kallisto 0.52.0: default index (k = 31, 115,988 targets); `quant --single
  -l 200 -s 20 -t 2`, four samples in parallel, no bootstraps. SRR1552444:
  86.0 % of 27,919,481 reads pseudoaligned.
- Gene summarisation: tximport with a tx2gene table from the GTF via
  rtracklayer, `ignoreTxVersion=TRUE`.
- Sample sheet (built from the GEO SOFT file with labels basal, luminal):
  SRR1552444 to SRR1552449 luminal, SRR1552450 to SRR1552455 basal.
- DE: DESeq2, design `~condition`, luminal as reference, contrast basal vs
  luminal, genes with zero total count removed. The developmental stage is not
  in the design (the reference recipe uses `~ stage + cell` with limma-voom).
- Automatic repair: `fastqc -o DIR` failed at 09:47:11; FlowAgent replaced
  `-o` with `--outdir` and the step passed (15 min).

Dependencies: the plan's list named R packages tximport, rtracklayer, rhdf5,
DESeq2, edgeR, limma and readr. All seven were already present; none was
installed at run time. Dependency checking took 15 s (06:45:57 to 06:46:12),
of which 7 s was a no-op `conda install r-base>=4.2`.

Resources (monitor, last hour only): peak memory in use 4.7 GB of 64 GB,
`/tmp` 1 MB, node disk in use at most 69 GB of 99 GB.

Request check, rep1, verbatim from `rep1/run/run.log` (every line the check
printed that is not a plain pass is a NOT MET or unclear line):

```
NOT MET: Differential expression with edgeR/limma-voom — The DE step was generated by 'flowagent.utils.generate_deseq2_script', run as 'Rscript scripts/run_deseq2.R', and wrote 'deseq2_results.csv'. Its log shows DESeq2 output ('estimating size factors', 'gene-wise dispersion estimates', 'mean-dispersion relationship', 'fitting model and testing'). No edgeR or limma-voom calls (DGEList, calcNormFactors, voom, lmFit, eBayes) appear anywhere.
unclear: Luminal as the reference level — The R script contents were not shown, and nothing printed indicates the factor level or contrast direction.
Download, the GRCm39 reference, kallisto quantification of all 12 bulk samples and the basal/luminal sample sheet (6 vs 6) all match the request. However, the user explicitly asked for edgeR/limma-voom differential expression, and the run instead generated and ran a DESeq2 script. The log shows DESeq2-specific steps and the output is deseq2_results.csv, so the main DE result does not come from the requested method. It is also unclear from the evidence whether luminal was set as the reference level.
```

Reference level in the archived `rep1/scripts/run_deseq2.R`: luminal
(`relevel(factor(coldata$condition), ref = "luminal")`, contrast
`c("condition", "basal", "luminal")`). The check called this "unclear" only
because it was not shown the script.

## rep2: failed, same rejection as rep1 (wall 12,899.1 s)

Same ending as rep1: all 13 steps ran, one automatic repair (`fastqc -o` to
`--outdir` again), the results table was written, and FlowAgent's request
check rejected the run because DESeq2 was used where edgeR/limma-voom was
asked for. Exit code 1, `run_status` "failed", no `metrics.json`.

For information only (`rep2/score_of_rejected_output.json`): Spearman of
log2 fold change 0.980 over 14,026 shared genes, top-200 Jaccard 0.587.

What the plan chose, compared with rep1:

- The 13 step names and all 13 commands are identical to rep1 (Ensembl
  release 112, same download command, same kallisto options, same tximport
  call). The sample sheet is identical.
- The DESeq2 script is not identical. `generate_deseq2_script` has a model
  write the R code, so it differs between repeats. Design `~condition`,
  reference luminal and contrast basal vs luminal are the same. The
  pre-filter differs: rep1 kept genes with total count > 0 (24,622 genes in
  the table), rep2 kept genes with total count >= 10 (19,464 genes). That is
  why the two tables differ.
- Timings: download step 2 h 59 min 44 s; 12 FASTQ files, all pass `gzip -t`.

Dependencies: same list as rep1 (tximport, rtracklayer, rhdf5, DESeq2, edgeR,
limma, readr), all present, none installed at run time; dependency checking
took 15 s (10:31:04 to 10:31:19).

Resources (monitor, whole run, 214 samples): peak memory in use 4.7 GB of
64 GB, `/tmp` 1 MB, node disk in use at most 69 GB of 99 GB.

Request check, rep2, verbatim from `rep2/run/run.log`:

```
NOT MET: Differential expression with edgeR/limma-voom — The DE step ran 'Rscript scripts/run_deseq2.R', a script produced by generate_deseq2_script. Its output is the DESeq2 workflow ('estimating size factors ... estimating dispersions ... fitting model and testing', 'DESeq2 results written to: .../deseq2_results.csv'). No edgeR or limma-voom step appears anywhere. The method the request named was replaced with a different statistical framework.
unclear: Luminal as the reference level — The contents of scripts/run_deseq2.R are not shown. Its log does not state the reference level or contrast. The script was LLM-generated from a prompt that mentions luminal as reference, but it cannot be confirmed that luminal was actually set as the reference.
Data download (12 bulk samples, 6 basal and 6 luminal), the GRCm39 Ensembl reference, and kallisto quantification all match the request. The differential expression, however, was run with DESeq2 rather than the requested edgeR/limma-voom, so the main result was not produced with the method asked for. The evidence does not show whether luminal was set as the reference level.
```

Reference level in the archived `rep2/scripts/run_deseq2.R`: luminal
(`relevel(factor(coldata$condition), ref = 'luminal')`, contrast
`c("condition", "basal", "luminal")`).

## rep3: not run yet

Held by the coordinator after rep2, pending a decision on how to handle the
edgeR/limma-voom request.

## Operator check-in cadence

rep1: silent waits of 2,037 s, 7,200 s and about 3,450 s between tool calls.
rep2: one silent wait of 5,200 s, then check-ins every 540 s from 11:58 UTC
(coordinator instruction after the other node was reset during long waits).
Neither run on this node was interrupted.

## State at 15:25 UTC, 2026-12-23

Counted repeats: rep1 failed, rep2 failed (both FlowAgent's own rejection of a
DESeq2 result where edgeR/limma-voom was requested). rep3 has not been run.
Excluded: machine_failure_attempt_1. The node that ran these was reset twice
during the next case (see `../gse152418_covid_blood_de/NOTES.md`) and then
removed from the workspace, so rep3 needs a new node, the setup script and the
provisioning command in `benchmarks/RNA_NODE_PROVISIONING.md`, with the three
pins recorded there if the build is to match rep1 and rep2.

## Final state when the task was closed (2026-12-23)

- rep1: failed. FlowAgent's request check rejected the finished run.
- rep2: failed, same reason.
- rep3: deliberately not run. The coordinator held it after rep2 pending the
  user's decision on the edgeR/limma-voom request, and no node was available
  afterwards. The case therefore has two counted repeats, not three.
- machine_failure_attempt_1: excluded under rule 7 (cause shared between the
  node and FlowAgent, as described above).
- No `metrics.json` exists for this case. The two
  `score_of_rejected_output.json` files are informational only.
