# giab_hg002_chr20_10_15mb, claude-opus-5-5, main `e56d07e`: clean re-run notes

Date: 2026-12-23. Machine: CPU node `cpu-16c64g` (`nproc` 16, `uname -r`
`4.19.0-gvisor`), a node the earlier work had not used. Tools from
`benchmarks/setup_fidelity_env.sh`: bwa 0.7.19-r1273, samtools 1.25, GATK 4.6.2.0.
Protocol: `benchmarks/CLEAN_RERUN_PROTOCOL.md`. No plan was edited, nothing was
resumed, no operator intervention in any repeat.

## Result

Three repeats completed. **One attempt is excluded** under protocol rule 7 as a
machine failure (count of excluded attempts: 1). Four attempts were made in all.

| Attempt | Directory | Status | `bwa mem -t` in the plan | Steps planned | Steps repaired by FlowAgent | Wall (s) | F1 (all) |
|---|---|---|---|---|---|---|---|
| 1 | `rep1/` | completed | 4 | 14 | 1 (`fastqc`: `-o` flag) | 457.0 | 0.9973 |
| 2 | `rep2/` | completed | 4 (`T=${THREADS:-4}`, `THREADS` unset) | 11 | 0 | 392.1 | 0.9973 |
| 3 | `machine_failure_attempt_1/` | **machine_failure**, stopped at `bwa_mem_align`; excluded | 8 | 12 | 1 (`fastqc`) | 212.6 | not scored |
| 4 | `rep3/` | completed | 8, lowered to 4 by FlowAgent's own recovery | 13 | 3 (`fastqc`, `bwa_mem_align`, `variant_stats`) | 487.7 | 0.9971 |

Two of the four plans chose 8 threads and both hit the node's bwa crash. In
attempt 3 FlowAgent's recovery declined to change the command and the run
stopped. In attempt 4 the recovery rewrote the step with 4 threads and the run
completed. So the same machine fault was repaired by FlowAgent once and not
repaired once. A reader deciding how to count attempt 3 should know that: it is
excluded here because the user's rule 7 says a bwa crash at 8 or more threads
belongs to the platform, and the crash was reproduced by hand on that attempt's
own files.

Attempt 3 was first archived as `rep3` with `run_status` "failed" and was moved
and relabelled after rule 7 was added. Attempt 4 ran after the node's sandbox
had restarted and the tool environment had been rebuilt (see "Environment
during attempt 4").

## bwa thread check on this node, before any FlowAgent run

Run outside FlowAgent with `benchmarks/bwa_thread_check_e56d07e.sh` and
`bwa_thread_check_extra_e56d07e.sh`. Input: 421,564 real HG002 read pairs
(chr20:10,000,000-12,000,000 of the GIAB 60x BAM, collated to paired FASTQ)
against UCSC hg38 `chr20.fa`. SAM written to a file; alignment records are
non-header lines. Files: `bwa_thread_check/summary.tsv` (the five tries the task
asked for), `summary_extra.tsv` (five more per thread count), stderr per try.

Tries requested by the task:

| `bwa mem -t` | Try | Exit code | Alignment records |
|---|---|---|---|
| 8 | 1 | 0 | 844,005 |
| 8 | 2 | 139 | 0 |
| 8 | 3 | 139 | 0 |
| 16 | 1 | 139 | 0 |
| 4 | 1 | 0 | 844,005 |

All tries, both scripts combined:

| `bwa mem -t` | Tries | Succeeded (exit 0, 844,005 records) | Crashed (exit 139, 0 records) |
|---|---|---|---|
| 16 | 6 | 0 | 6 |
| 12 | 5 | 0 | 5 |
| 8 | 8 | 1 | 7 |
| 7 | 5 | 5 | 0 |
| 6 | 5 | 5 | 0 |
| 4 | 6 | 6 | 0 |

So a 16-vCPU node does not make 8 aligner threads work. The crash at 8 threads
is not strictly deterministic here (1 success in 8 tries). On the earlier 8-vCPU
node 7 threads also crashed (one try); here 7 worked in 5 of 5 tries. The cause
is not identified: I did not test another bwa build, bwa-mem2 or a machine
without the gVisor sandbox.

## Repeat 1 (`rep1/`)

Plan: curl UCSC hg38 `chr20.fa.gz`; `samtools faidx`, `bwa index`,
`gatk CreateSequenceDictionary`; fetch the remote `.bai`, detect the contig
name, `samtools view` of the remote BAM for the region; `samtools collate` +
`samtools fastq`; FastQC; `bwa mem -t 4` with a read group piped to
`samtools sort`; `gatk MarkDuplicates`; `gatk HaplotypeCaller -L
chr20:10000000-15000000` (default settings, `-Xmx4g`); `SelectVariants` split
into SNPs and indels; `bcftools stats`; MultiQC.

FastQC failed once on the `-o` flag (the installed `fastqc` wants `--outdir`)
and FlowAgent's recovery repaired it. Final VCF:
`results/giab_hg002_chr20/variants/HG002.chr20_10M_15M.vcf.gz`. Sample HG002,
contig chr20, 7,854 records. 2,137,650 alignments, 20,303 duplicates
(`rep1/results/giab_hg002_chr20/qc/HG002.chr20.markdup.flagstat`).

## Repeat 2 (`rep2/`)

Plan: same tools in 11 steps (no FastQC step; an `alignment_qc` step instead).
The alignment step sets `T=${THREADS:-4}` and runs `bwa mem -t $T`; `THREADS`
was not set in the environment, so it ran with 4. No step needed repair. Final
VCF: `results/giab_hg002_chr20/variants/HG002_chr20_10M_15M.vcf.gz`. Sample
HG002, contig chr20, 7,854 records, positions 10,002,077 to 14,998,573.

## Attempt 4 (`rep3/`): the replacement repeat, completed

Plan: same tools in 13 steps. The alignment step ran `bwa mem -t 8` on the
pairs piped to `samtools sort -@ 4`, then aligned the singleton reads
separately and merged the two BAMs.

Three steps failed once and were repaired by FlowAgent's recovery:

1. `fastqc`: the `-o` flag, as in the other attempts.
2. `bwa_mem_align`: bwa died as in attempt 3 (`samtools sort: failed to read
   header`). The recovery said its diagnosis was an inference, lowered bwa to 4
   threads, added `-K 10000000`, wrote SAM to a file instead of a pipe and
   capped `samtools sort` memory. The step then completed in 67 s.
3. `variant_stats`: `bcftools: error while loading shared libraries:
   libcrypto.so.1.0.0`. The recovery ran `conda install 'bcftools>=1.15'
   'htslib>=1.15'` and the step completed. This fault came from the node setup,
   see below.

Final VCF: `results/giab_hg002_chr20/variants/HG002_chr20_10M_15M.vcf.gz`.
Sample HG002, contig chr20, 7,859 records, positions 10,002,077 to 14,998,573.

### Environment during attempt 4

Between attempts 3 and 4 the node's sandbox restarted and `$HOME` was wiped. I
rebuilt the env with `setup_fidelity_env.sh` and then ran the frozen R package
command from `benchmarks/RNA_NODE_PROVISIONING.md`, as required before the
RNA-seq case. Attempts 1 to 3 ran before any R packages were installed. After
the R command, `bcftools` in the env could not load (missing
`libcrypto.so.1.0.0`); I did not notice until attempt 4 hit it. FlowAgent's
repair changed the env: bcftools 1.24, htslib 1.24 and samtools 1.25 to 1.24.
The alignment, duplicate marking and variant calling in attempt 4 had already
run by then. I scored attempt 4 with the repaired bcftools 1.24; attempts 1 and
2 were scored with bcftools 1.25.

## Attempt 3 (`machine_failure_attempt_1/`): excluded as a machine failure

Plan: same tools in 12 steps, with `bwa mem -t 8 ... | samtools sort -@ 4`.
Steps up to FASTQ conversion and FastQC (repaired once, same `-o` flag)
completed. `bwa_mem_align` then failed: bwa read two batches, printed
insert-size estimates and stopped with no error message; `samtools sort`
reported `failed to read header from "-"`. FlowAgent's recovery declined to
patch the command, stating that the command was valid and that changing thread
counts would be a guess, and the workflow stopped. The five later steps did not
run. No VCF exists, so there is no `metrics.json`.

Check after the run, outside FlowAgent, on this attempt's own FASTQ and index
(stderr in `bwa_thread_check/rep3_files_t8.err`, `rep3_files_t4.err`):
`bwa mem -t 8` exit 139 with 0 records; `bwa mem -t 4` exit 0 with 2,137,650
records. The failure is the node's bwa crash at 8 threads. The same command
would be expected to work on an ordinary machine, which this work has not
tested.

## Input integrity

`rep<N>/run/gzip_test.tsv`: all three FASTQ files of each repeat pass `gzip -t`
(R1 129,746,462 bytes, R2 138,850,078 bytes, singletons 600,783 bytes; identical
sizes in all four attempts). For repeat 1 the runner's first test looked only
outside `results/` and found no files, because that plan wrote its FASTQs under
`results/`; I re-ran the test over the whole run directory before deleting
anything and fixed the runner for the later attempts.

## Scores (`rep1/metrics.json`, `rep2/metrics.json`, `rep3/metrics.json`)

Scorer: `benchmarks/score_vcf_fidelity.py`, called by
`benchmarks/score_hg002_clean_replicate.sh`:

    python score_vcf_fidelity.py <candidate.vcf.gz> \
      --truth references/giab_na12878_chr20_truth.vcf.gz \
      --regions references/giab_hg002_chr20_10-15Mb_highconf.bed \
      --fasta <the run's own raw_data/reference/chr20.fa> --chrom chr20

The truth file is the GIAB v4.2.1 HG002 benchmark for chr20 despite its file
name (its sample is `HG002`). Both call sets are restricted to the 621
high-confidence intervals in the window, split to biallelic, left-normalised and
matched on (chrom, pos, ref, alt).

Repeats 1 and 2 give byte-identical `metrics.json`:

| | Candidate | Truth | True positives | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| All | 7,120 | 7,119 | 7,100 | 0.9972 | 0.9973 | 0.9973 |
| SNPs | 6,049 | 6,044 | | 0.9967 | 0.9975 | 0.9971 |
| Indels | 1,071 | 1,075 | | 1.0000 | 0.9963 | 0.9981 |

Candidate SNP Ti/Tv 2.14. These equal the superseded runs' numbers. Identical
scores are expected: the plans used the same reads, reference, aligner, and
HaplotypeCaller defaults, and bwa output does not depend on the thread count.

Repeat 3 (attempt 4) differs slightly:

| | Candidate | Truth | True positives | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| All | 7,122 | 7,119 | 7,100 | 0.9969 | 0.9973 | 0.9971 |
| SNPs | 6,051 | 6,044 | | 0.9964 | 0.9975 | 0.9969 |
| Indels | 1,071 | 1,075 | | 1.0000 | 0.9963 | 0.9981 |

It has the same 7,100 true positives and two more SNP calls that are not in
the truth set. Its alignment differed from repeats 1 and 2 in two ways (the
singleton reads were aligned and merged in, and bwa ran with `-K 10000000`); I
did not test which of these produced the two extra calls.

The driver printed `produced=False` for all completed repeats because each
plan wrote its VCF to a path other than the configured
`results/gatk/variants.vcf.gz`. `outcome.json` records the path that was scored.

## Limits

- Allele-level match only; genotype (het/hom) is not compared, so these numbers
  are higher than a genotype-aware comparison would give.
- The reads are not independent of the truth set: GIAB built the HG002
  benchmark partly from this Illumina dataset.
- 5 Mb of one chromosome, chosen for download size.
- The prompt names the file, region, access method and tools; the model
  contributes the commands.
- Three counted repeats, all completed, plus one excluded attempt. Counting all
  four attempts, three completed. The excluded attempt and the repaired step in
  repeat 3 both come from this sandbox's bwa crash at 8 or more threads.
- Repeat 3 ran in a rebuilt environment that also held the R packages and had a
  broken bcftools until FlowAgent reinstalled it.

## Files and scripts

- `benchmarks/run_clean_replicate_e56d07e.sh`: runner, adapted from
  `run_hg002_cpunode.sh` (destination names, commit check, `gzip -t` over the
  whole run directory, driver summary copied).
- `benchmarks/score_hg002_clean_replicate.sh`, `benchmarks/write_clean_outcome.py`.
- `rep<N>/run/`: `run.log`, `prompt.txt`, `commit.txt`, `gzip_test.tsv`,
  `driver_stdout.txt`, `_driver_summary.json`, `flowagent_output/`.
- `rep<N>/results/`: VCFs and indexes, flagstat, duplicate metrics (all three
  repeats). `machine_failure_attempt_1/` has `run/` and `outcome.json` only.
