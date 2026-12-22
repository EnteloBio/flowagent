# giab_hg002_chr20: FlowAgent fidelity run (gemini-2.5-flash)

**Outcome: failed.** No candidate VCF was produced, so no precision/recall/F1
exists for this case. Nothing was scored and no metric should be reported.

- Run: `bench_fidelity_run.py --case giab_hg002_chr20 --model gemini-2.5-flash --no-score`,
  one replicate, 2026-12-21, 8 vCPU / 32 GB CPU node.
- Driver result: `rc=1`, `produced_output=false`, wall 42.0 s (`_driver_summary.json`).
- Steps did execute (this is not the "Dependencies not installed" silent exit):
  `run.log` shows all 7 steps attempted in the sequential pass.
- Manual interventions: **0**. The plan and commands were not edited and the
  run was not restarted.

## Cause

FlowAgent had no local files and no GEO accession, so it took its
"inferred-download" path, where the LLM names the data source and writes the
whole plan from memory (`flowagent/core/llm.py::_create_inferred_download_workflow`).
Every download URL the model wrote returned HTTP 404 from NCBI:

| Step | URL (as generated) | Result |
| --- | --- | --- |
| download_reference_genome | `ftp-trace.ncbi.nlm.nih.gov/giab/ftp/data/AshkenazimTrio/analysis/NIST_Illumina_2x150bp_bwa_mem_GRCh38_noALT_0.05percent_mismatch_12032015/GRCh38_full_analysis_set_plus_decoy_hla.fa.gz` | 404 |
| download_reference_genome (fallback) | `ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/001/405/GCA_000001405.15_GRCh38/seqs/for_ucsc_browsers/hg38.fa.gz` | 404 |
| download_hg002_chr20_fastqs (R1) | `.../HG002_NA24385_son/NIST_Illumina_2x150bp_121220/fastqs/HG002_S1_L001_R1_001.fastq.gz` | 404 |
| download_hg002_chr20_fastqs (R1 fallback) | `.../HG002_NA24385_son/NIST_HighConfidence_Illumina_2x150bp/chains/GIAB_HG002_chr20_R1.fastq.gz` | 404 |
| download_hg002_chr20_fastqs (R2) | `.../NIST_HighConfidence_Illumina_2x150bp/chains/GIAB_HG002_chr20_R2.fastq.gz` | not attempted by the run (shell `A || B && C` short-circuit); 404 when probed afterwards |

The server answered every request, so this is not a network fault. GIAB does
not publish chr20-restricted HG002 FASTQs at any path the model named. The
prompt asks for "reads restricted to chr20", which in practice means slicing a
hosted BAM by region or downloading a whole-genome read set; the model
invented a convenience file instead.

The separate dry-run plan (`plan/workflow.json`, generated minutes earlier
from the same prompt) chose different URLs, and its two FASTQ URLs
(`.../NIST_Illumina_2x150bps/reads/HG002_chr20_R{1,2}.fastq.gz`) also return
404. Two independent plans therefore both fabricated the read source. That is
two samples, not a rate. The dry run's reference URLs (a GDC link with an
all-zero UUID and a UCSC `chr20.fa.gz` fallback) gave no HTTP response from
this node within 60 s, so their status is unknown.

FlowAgent's command validator flagged 2 issues on the executed plan (4 on the
dry-run plan) and logged "retry is disabled, not feeding back to LLM". The
log does not say what the issues were.

## Per-step record (executed plan, `executed_workflow.json`)

All 7 steps are LLM-generated. None come from FlowAgent's model-independent
builders.

| # | Step | Origin | Result | FlowAgent recovery |
| --- | --- | --- | --- | --- |
| 1 | create_directories | LLM | succeeded | n/a |
| 2 | download_reference_genome | LLM | **failed** (404 on both URLs; first failure) | LLM judged unrecoverable |
| 3 | download_hg002_chr20_fastqs | LLM | failed (404) | LLM judged unrecoverable |
| 4 | prepare_reference | LLM | failed (0-byte `.fa.gz` left by wget: "unexpected end of file") | LLM judged unrecoverable |
| 5 | align_reads | LLM | failed (no bwa index) | LLM proposed a pipeline patch (`insert_before`); not recovered |
| 6 | sort_and_mark_duplicates | LLM | failed (input BAM missing) | LLM judged unrecoverable |
| 7 | call_variants | LLM | failed (no `.fai`) | 3 recovery attempts, all failed; max attempts reached |

Planned 7, fixed-builder 0, LLM-generated 7, succeeded 1, recovered 0.

Steps 4 to 7 are downstream casualties of steps 2 and 3. Their failures say
nothing about whether the alignment and calling commands were correct.
After a critical step fails, FlowAgent's sequential fallback keeps executing
the remaining steps and asks the LLM to "fix" each one. For step 7 the
recovery prompts produced three edits (add `samtools index`, delete the
`.dict`, add `mkdir -p`) that did not address the missing reference.

## What was and was not verified

- Truth file `benchmarks/references/giab_na12878_chr20_truth.vcf.gz`: sample
  column `HG002`, 85,951 records (confirmed with bcftools). The filename is
  wrong; the content is HG002.
- High-confidence BED `HG002_GRCh38_1_22_v4.2.1_benchmark_noinconsistent.bed`
  was downloaded: 10,192 chr20 intervals covering 56,916,239 bp. It was not
  used, because there is no candidate to restrict.
- Not done: sample/contig check of a candidate VCF, region restriction,
  `bcftools norm`, Ti/Tv, the repo scorer's unrestricted F1. All require a
  candidate. No scoring script was written for this case, since it could not
  have been tested against real output.
- The plan, had its downloads worked, aligned to a whole-genome GRCh38 FASTA
  and called with `-L chr20` and `SM:HG002`, which would have satisfied the
  sample and contig checks. This is a reading of the commands, not a tested
  result.

## Environment

Provisioning only, none of it a workflow intervention:

- `bash benchmarks/setup_fidelity_env.sh` (micromamba env `fidelity`, with the
  `conda` shim). No extra tools were installed by hand.
- FlowAgent's dependency manager ran `conda install -y -c bioconda gatk4>=4.2.0`
  through a shell without quoting. gatk4 was already present so it was a
  no-op, but the unquoted `>` redirected the installer's output into a file
  named `=4.2.0` in the run directory. This is a FlowAgent bug that did not
  affect the outcome.

Versions: FlowAgent 0.2.0 (repo `ff6440f`), bwa 0.7.19-r1273, samtools 1.25,
bcftools 1.25, GATK 4.6.2.0, picard 3.5.0, OpenJDK 17.0.14, wget 1.21.4,
Python 3.11.17.

## Files here

- `plan/`: dry-run plan from `flowagent plan` (6 steps; differs from the executed plan).
- `executed_workflow.json`, `workflow_manifest.json`, `report.json`: what the run actually used and recorded.
- `run.log`, `_driver.log`, `_driver_summary.json`, `prompt.txt`.
- `record_giab_hg002_chr20_row.py`: derives the shared-table row from the files above.
- No candidate VCF (none was produced).

Raw run directory (node-local, will not persist):
`$HOME/fidelity/fidelity_runs/giab_hg002_chr20__gemini-2.5-flash__rep0/`.
