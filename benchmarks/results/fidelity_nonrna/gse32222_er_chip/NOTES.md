# gse32222_er_chip — FlowAgent run notes

Model: gemini-2.5-flash. One replicate, repo at `main` `ff6440f` when launched.
Outcome: **aborted by the operator after 40 minutes; not a valid fidelity result.**
No peak set was produced and nothing was scored.

## What happened

Plan: 10 steps, 4 from the model-independent GEO builder (create_directories,
download_geo_metadata, extract_srr_ids, download_fastq_files) and 6 written by the model.

1. **download_reference_genome (model-written) failed in the parallel pass.** The model
   used `https://hgdownload.cse.ucsc.edu/goldenpath/hg19/bigZips/hg19.fa.gz`. That host
   name fails TLS verification; FlowAgent's recovery added `--no-check-certificate`, got
   HTTP 404, and declared the step unrecoverable. The standard URL
   (`hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz`) returned 200 from the
   same machine at the same time, so this is the generated URL and not the network.
2. FlowAgent fell back to sequential execution and started **download_fastq_files
   (fixed builder)** for all 62 runs. It would have retried the reference step afterwards.
3. **Every `fasterq-dump` call failed in this sandbox** (`KQueuePop() ...
   rcTimeout,rcExhausted`, exit 1, also with `--threads 1`; `vdb-validate` passes and
   `fastq-dump` works on the same file). After 34 runs there were 61 GB of `.sra`
   downloads and zero FASTQ files. The builder's
   `xargs -I{} sh -c 'prefetch {} && fasterq-dump {} ... && gzip ...'` does not stop on
   the first failure, so it kept downloading.
4. The operator stopped the run to protect the shared workspace disk. The sequential
   retry of the reference step was never reached.

## What can and cannot be concluded

- Attributable to FlowAgent on this run: the model-written reference URL was wrong and
  recovery did not fix it on the first pass.
- Attributable to this environment: `fasterq-dump` 3.4.1 does not run in the sandbox,
  so no GEO/SRA case that uses the fixed download builder can complete here as is.
- Unknown: whether the sequential retry would have recovered the reference step, and
  everything downstream (alignment, ChIP/input assignment, peak calling).

## Other notes

- Operator actions: `raw_data` was symlinked to workspace storage before launch (storage
  layout only), and the run was interrupted (counted as 1 manual intervention).
- The working tree was switched to the `AC-openmodels` branch content at about 13:25
  while this run was still downloading. The run was already void by then.
- Reference build: the GEO peak file for GSM798425 is in hg18 coordinates. Lifted copies
  are in `benchmarks/references/gse32222_er_canonical.hg19.bed` (67,123 of 67,130 peaks
  mapped) and `.hg38.bed` (67,116 mapped) for scoring a future run.
- The run behind the reference sample GSM798425 is SRR1021789.
